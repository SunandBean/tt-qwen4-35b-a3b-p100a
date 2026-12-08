// Program A compute, a15k gate_up (step 7 track K). Per projection column of work item (j, c), for the rows t routed
// to j (bitmask in element 1 of the routing-weight tile):
//   P_h[t] = sum_{kt in half h} XS[t, kt] @ Q_kt   (row kt % 32 = the partial of K-tile kt; h = 0: kt < 32, 1: >= 32)
//   g[t, :] = SEL_t @ (P_0[t] * D_lo) + SEL_t @ (P_1[t] * D_hi)       (row t <- column sum over the 32 K-tiles)
//   g += S_lo @ C_lo + S_hi @ C_hi                                     (S[t, kt] = sum of x over K-tile kt)
// then h = silu(gate) * up * w as in a_compute.cpp. S is computed once: S_h = sum_kt x_kt @ COL_{kt % 32}.
// Prefill (PICKS > 4): column() dequantizes the scale instead, W' = Q * D_row (D row kt broadcast down the tile as
// COL_{kt % 32} @ D, then a dest-reuse multiply by the Q tile), bf16; g = x @ W' + S @ C (rows = tokens).
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/bcast.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/cb_api.h"
#include "api/dataflow/circular_buffer.h"
#include "tools/profiler/kernel_profiler.hpp"
#ifdef K_PROF
#define KZ(n) DeviceZoneScopedN(n)
#else
#define KZ(n)
#endif

namespace {
#ifndef A_CHUNK
#define A_CHUNK 8
#endif
constexpr uint32_t KT = 64, FT = 16, CHUNK = A_CHUNK, T = PICKS;
#ifndef KBK
#define KBK 1
#endif
// K-tiles per scale/offset block (1: a15k, 2: a15k64); NH dest "halves" of 32 blocks; dc tiles: D 0..NH-1, C NH..2NH-1
constexpr uint32_t BK = KBK, NH = KT / BK / 32, NDC = 2 * NH;
constexpr uint32_t cb_x = 0, cb_g = 1, cb_u = 2, cb_w = 3, cb_ctl = 4, cb_ga = 5, cb_ua = 6, cb_s = 7, cb_t = 8;
constexpr uint32_t cb_xs = 12, cb_cst = 13, cb_sx = 14, cb_dcg = 15, cb_dcu = 17, cb_p = 18, cb_q = 19;
constexpr uint32_t cb_h = 16;

inline void WAIT(uint32_t cb, uint32_t n) { CircularBuffer(cb).wait_front(n); }
inline void POP(uint32_t cb, uint32_t n) { CircularBuffer(cb).pop_front(n); }

inline void pack1(uint32_t o) {
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, o, 0);
    tile_regs_release();
    cb_push_back(o, 1);
}

#if PICKS <= 4
// partials of one projection into cb_p tiles [b, b + NH n): tile b + h * n + i = P_h of row toks[i]
void partials(uint32_t w, uint32_t b, const uint32_t* toks, uint32_t n) {
    KZ("P");
    reconfig_data_format(w, cb_xs);
    matmul_init(cb_xs, w, 0);
    const uint32_t hs = (NH * n <= 4) ? NH : 1;            // halves per dest pass (fp32 dest: 4 tiles)
    for (uint32_t h0 = 0; h0 < NH; h0 += hs) {
        tile_regs_acquire();
        for (uint32_t h = h0; h < h0 + hs; h++) {
            for (uint32_t k0 = h * 32 * BK; k0 < (h + 1) * 32 * BK; k0 += CHUNK) {
                WAIT(w, CHUNK);
                for (uint32_t t = 0; t < CHUNK; t++) {
#ifndef K_NOMM
                    for (uint32_t i = 0; i < n; i++) matmul_tiles(cb_xs, w, toks[i] * KT + k0 + t, t, (h - h0) * n + i);
#endif
                }
                POP(w, CHUNK);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t h = h0; h < h0 + hs; h++) {
            for (uint32_t i = 0; i < n; i++) pack_tile<true>((h - h0) * n + i, cb_p, b + h * n + i);
        }
        tile_regs_release();
    }
}

#endif
#if PICKS > 4
constexpr uint32_t cb_wd = 9, cb_dr = 20, cb_drr = 21;
void column(uint32_t w, uint32_t dc, uint32_t o) {
    { KZ("WWAIT"); WAIT(w, KT); WAIT(dc, NDC); }
    {
    KZ("DEQ");
#ifdef K_DEQMM
    static_assert(BK == 1, "K_DEQMM: a15k (block 32) only");
    cb_reserve_back(cb_wd, KT);
    pack_reconfig_data_format(cb_wd);
    for (uint32_t k0 = 0; k0 < KT; k0 += 4) {
        reconfig_data_format(dc, cb_cst);
        matmul_init(cb_cst, dc, 0);
        tile_regs_acquire();
        for (uint32_t t = 0; t < 4; t++) matmul_tiles(cb_cst, dc, (k0 + t) & 31, (k0 + t) >> 5, t);
        reconfig_data_format_srcb(cb_cst, w);
        binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(w);
        for (uint32_t t = 0; t < 4; t++) {
            binary_dest_reuse_tiles<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(w, k0 + t, t);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t t = 0; t < 4; t++) pack_tile<true>(t, cb_wd, k0 + t);
        tile_regs_release();
    }
#else
    // D tiles (Bfp8_b) -> bf16 in cb_dr (2 tiles, always at the CB base); cb_drr aliases it with 32 B pages, so page p
    // starts at row p of faces 0/1 (p < 16) or faces 2/3 (p = 32 + r - 16): a row broadcast of "tile" p is D row r
    cb_reserve_back(cb_dr, 2);                  // fixed size (CB = 2 tiles): always at the base
    pack_reconfig_data_format(cb_dr);
    reconfig_data_format_srca(dc);
    copy_init(dc);
    tile_regs_acquire();
    for (uint32_t h = 0; h < NH; h++) copy_tile(dc, h, h);
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t h = 0; h < NH; h++) pack_tile<true>(h, cb_dr, h);
    tile_regs_release();
    cb_push_back(cb_dr, 2);
    WAIT(cb_dr, 2);
    cb_reserve_back(cb_wd, KT);
    pack_reconfig_data_format(cb_wd);
    reconfig_data_format(w, cb_drr);
    mul_bcast_rows_init_short(w, cb_drr);
    for (uint32_t k0 = 0; k0 < KT; k0 += 4) {
        tile_regs_acquire();
        for (uint32_t t = 0; t < 4; t++) {
            const uint32_t kb = (k0 + t) / BK, r = kb & 31;
            mul_tiles_bcast_rows(w, cb_drr, k0 + t, (kb >> 5) * 64 + (r < 16 ? r : r + 16), t);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t t = 0; t < 4; t++) pack_tile<true>(t, cb_wd, k0 + t);
        tile_regs_release();
    }
    POP(cb_dr, 2);
#endif
    cb_push_back(cb_wd, KT);
    POP(w, KT);
    }
    KZ("DOT");
    WAIT(cb_wd, KT);
    cb_reserve_back(o, 1);
    pack_reconfig_data_format(o);
    reconfig_data_format(cb_wd, cb_x);
    matmul_init(cb_x, cb_wd, 0);
    tile_regs_acquire();
    for (uint32_t kt = 0; kt < KT; kt++) matmul_tiles(cb_x, cb_wd, kt, kt, 0);
    reconfig_data_format(dc, cb_sx);
    matmul_init(cb_sx, dc, 0);
    for (uint32_t h = 0; h < NH; h++) matmul_tiles(cb_sx, dc, h, NH + h, 0);
    pack1(o);
    POP(cb_wd, KT);
    POP(dc, NDC);
}
#endif
#if PICKS <= 4
// one work item: gate / up column outputs into cb_ga / cb_ua
void item(const uint32_t* toks, uint32_t n) {
    cb_reserve_back(cb_p, 4 * T);                // fixed size (CB = 4T tiles): no ring wrap inside a block
    pack_reconfig_data_format(cb_p);
    partials(cb_g, 0, toks, n);
    partials(cb_u, 2 * T, toks, n);
    cb_push_back(cb_p, 4 * T);
    // P * D (gate tiles with the gate dc, up tiles with the up dc)
    {
    KZ("MUL");
    WAIT(cb_p, 4 * T);
    WAIT(cb_dcg, NDC);
    WAIT(cb_dcu, NDC);
    cb_reserve_back(cb_q, 4 * T);
    pack_reconfig_data_format(cb_q);
    reconfig_data_format(cb_p, cb_dcg);
    mul_init(cb_p, cb_dcg, false);
    for (uint32_t pr = 0; pr < 2; pr++) {
        const uint32_t dc = pr ? cb_dcu : cb_dcg, b = pr * 2 * T;
        for (uint32_t a = 0; a < NH * n; a += 4) {
            const uint32_t m = (NH * n - a) < 4 ? (NH * n - a) : 4;
            tile_regs_acquire();
#ifndef K_NOTAIL
            for (uint32_t s = 0; s < m; s++) mul_tiles(cb_p, dc, b + a + s, (a + s) / n, s);
#endif
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t s = 0; s < m; s++) pack_tile<true>(s, cb_q, b + a + s);
            tile_regs_release();
        }
    }
    cb_push_back(cb_q, 4 * T);
    POP(cb_p, 4 * T);
    }
    KZ("FIN");
    // column sums into row t, + S @ C: gate -> dest 0, up -> dest 1
    WAIT(cb_q, 4 * T);
    cb_reserve_back(cb_ga, 1);
    cb_reserve_back(cb_ua, 1);
    pack_reconfig_data_format(cb_ga);
    reconfig_data_format(cb_q, cb_cst);
    matmul_init(cb_cst, cb_q, 0);
    tile_regs_acquire();
    for (uint32_t pr = 0; pr < 2; pr++) {
        for (uint32_t a = 0; a < NH * n; a++) matmul_tiles(cb_cst, cb_q, 32 + toks[a % n], pr * 2 * T + a, pr);
    }
    reconfig_data_format(cb_dcg, cb_sx);
    matmul_init(cb_sx, cb_dcg, 0);
    for (uint32_t h = 0; h < NH; h++) {
        matmul_tiles(cb_sx, cb_dcg, h, NH + h, 0);
        matmul_tiles(cb_sx, cb_dcu, h, NH + h, 1);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_ga);
    pack_tile(1, cb_ua);
    tile_regs_release();
    cb_push_back(cb_ga, 1);
    cb_push_back(cb_ua, 1);
    POP(cb_q, 4 * T);
    POP(cb_dcg, NDC);
    POP(cb_dcu, NDC);
}
#endif
}  // namespace

void kernel_main() {
    const uint32_t core = get_arg_val<uint32_t>(0);
    const uint32_t ncores = get_arg_val<uint32_t>(1);
    compute_kernel_hw_startup(cb_x, cb_g, cb_h);
    WAIT(cb_ctl, 1);
    const uint32_t count = read_tile_value(cb_ctl, 0, 0);
    WAIT(cb_x, KT);
    WAIT(cb_cst, 37);
    // S_h = sum_kt x_kt @ COL_{kb % 32} (kb = kt / BK): rows = tokens, column kb % 32 = sum of x over block kb
    {
    KZ("S");
    cb_reserve_back(cb_sx, 2);
    pack_reconfig_data_format(cb_sx);
    reconfig_data_format(cb_cst, cb_x);
    matmul_init(cb_x, cb_cst, 0);
    tile_regs_acquire();
#ifndef K_NOS
    for (uint32_t kt = 0; kt < KT; kt++) matmul_tiles(cb_x, cb_cst, kt, (kt / BK) & 31, (kt / BK) >> 5);
#endif
    tile_regs_commit();
    tile_regs_wait();
    pack_tile<true>(0, cb_sx, 0);
    pack_tile<true>(1, cb_sx, 1);
    tile_regs_release();
    cb_push_back(cb_sx, 2);
    }
    WAIT(cb_sx, 2);
#if PICKS <= 4
    { KZ("XSW"); WAIT(cb_xs, T * KT); }
#endif
    for (uint32_t i = core; i < count * FT; i += ncores) {
        WAIT(cb_w, 1);
#if PICKS <= 4
        const uint32_t mask = read_tile_value(cb_w, 0, 1);
        uint32_t toks[4], n = 0;
        for (uint32_t t = 0; t < T; t++) {
            if (mask & (1u << t)) toks[n++] = t;
        }
        item(toks, n);
#else
        column(cb_g, cb_dcg, cb_ga);
        column(cb_u, cb_dcu, cb_ua);
#endif
        KZ("SILU");
        // s = silu(gate)
        WAIT(cb_ga, 1);
        cb_reserve_back(cb_s, 1);
        pack_reconfig_data_format(cb_s);
        reconfig_data_format_srca(cb_ga);
        copy_init(cb_ga);
        tile_regs_acquire();
        copy_tile(cb_ga, 0, 0);
        silu_tile_init();
        silu_tile(0);
        pack1(cb_s);
        POP(cb_ga, 1);
        // t = s * up
        WAIT(cb_s, 1);
        WAIT(cb_ua, 1);
        cb_reserve_back(cb_t, 1);
        pack_reconfig_data_format(cb_t);
        reconfig_data_format(cb_s, cb_ua);
        mul_init(cb_s, cb_ua, false);
        tile_regs_acquire();
        mul_tiles(cb_s, cb_ua, 0, 0, 0);
        pack1(cb_t);
        POP(cb_s, 1);
        POP(cb_ua, 1);
        // h = t * w (column 0 of w broadcast over columns)
        WAIT(cb_t, 1);
        cb_reserve_back(cb_h, 1);
        pack_reconfig_data_format(cb_h);
        reconfig_data_format(cb_t, cb_w);
        mul_bcast_cols_init(cb_t, cb_w);
        tile_regs_acquire();
        mul_tiles_bcast_cols(cb_t, cb_w, 0, 0, 0);
        pack1(cb_h);
        POP(cb_t, 1);
        POP(cb_w, 1);
    }
}
