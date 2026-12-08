// Program A compute: per work item, gate = x @ G[:, c], up = x @ U[:, c] (80 tile matmuls each, bf16 x BFP4 into
// fp32 dest), h = silu(gate) * up * w (w: routing weight per row, column-broadcast) -> one bf16 tile of H.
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

namespace {
#ifndef A_CHUNK
#define A_CHUNK 8
#endif
constexpr uint32_t KT = 64, FT = 16, CHUNK = A_CHUNK;   // Qwen3.6: H = 2048, F = 512
constexpr uint32_t cb_x = 0, cb_g = 1, cb_u = 2, cb_w = 3, cb_ctl = 4, cb_ga = 5, cb_ua = 6, cb_s = 7, cb_t = 8;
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

void dot(uint32_t w, uint32_t o) {             // o <- x @ (80 weight tiles streamed through cb w)
    cb_reserve_back(o, 1);
    pack_reconfig_data_format(o);
    reconfig_data_format(w, cb_x);
    matmul_init(cb_x, w, 0);
    tile_regs_acquire();
    for (uint32_t k0 = 0; k0 < KT; k0 += CHUNK) {
        WAIT(w, CHUNK);
        for (uint32_t t = 0; t < CHUNK; t++) {
            matmul_tiles(cb_x, w, k0 + t, t, 0);
#ifdef DBG_MM2
            matmul_tiles(cb_x, w, k0 + t, t, 0);   // timing experiment only: 2x the FPU matmul work
#endif
        }
        POP(w, CHUNK);
    }
    pack1(o);
}

// ---- step 7 track K timing proxies (wrong results; timing only) ----
#ifdef DBG_DEQ
// general design (any T): dequantize each weight tile in L1 (q * D_row + C_row, two eltwise ops, bf16 pack), then
// the matmul over the dequantized tiles
constexpr uint32_t cb_wd = 9;
void deq(uint32_t w) {
    cb_reserve_back(cb_wd, KT);
    pack_reconfig_data_format(cb_wd);
    for (uint32_t k0 = 0; k0 < KT; k0 += CHUNK) {
        WAIT(w, CHUNK);
        for (uint32_t t0 = 0; t0 < CHUNK; t0 += 4) {
            reconfig_data_format(w, w);
            mul_bcast_rows_init(w, w);
            tile_regs_acquire();
            for (uint32_t t = 0; t < 4; t++) mul_tiles_bcast_rows(w, w, t0 + t, 0, t);
            add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(w);
            for (uint32_t t = 0; t < 4; t++) add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(w, t0 + t, t);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t t = 0; t < 4; t++) pack_tile<true>(t, cb_wd, k0 + t0 + t);
            tile_regs_release();
        }
        POP(w, CHUNK);
    }
    cb_push_back(cb_wd, KT);
}
void dot_wd(uint32_t o) {
    cb_reserve_back(o, 1);
    pack_reconfig_data_format(o);
    reconfig_data_format(cb_wd, cb_x);
    matmul_init(cb_x, cb_wd, 0);
    WAIT(cb_wd, KT);
    tile_regs_acquire();
    for (uint32_t k = 0; k < KT; k++) matmul_tiles(cb_x, cb_wd, k, k, 0);
    POP(cb_wd, KT);
    pack1(o);
}
#endif
#ifdef DBG_STAIR
// T=1 staircase design: x_kt in row kt % 32 of its own tile, so K-tiles kt < 32 / >= 32 accumulate into two dest
// tiles whose row r = that K-tile's partial; then (P * D) -> pack -> ones @ (.) and S @ C (2 + 2 matmuls)
constexpr uint32_t cb_p = 10, cb_q = 11;
void dot_stair(uint32_t w, uint32_t o) {
    cb_reserve_back(cb_p, 2);
    pack_reconfig_data_format(cb_p);
    reconfig_data_format(w, cb_x);
    matmul_init(cb_x, w, 0);
    tile_regs_acquire();
    for (uint32_t k0 = 0; k0 < KT; k0 += CHUNK) {
        WAIT(w, CHUNK);
        for (uint32_t t = 0; t < CHUNK; t++) matmul_tiles(cb_x, w, k0 + t, t, (k0 + t) >= 32 ? 1 : 0);
        POP(w, CHUNK);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile<true>(0, cb_p, 0);
    pack_tile<true>(1, cb_p, 1);
    tile_regs_release();
    cb_push_back(cb_p, 2);
    WAIT(cb_p, 2);
    cb_reserve_back(cb_q, 2);
    pack_reconfig_data_format(cb_q);
    reconfig_data_format(cb_p, cb_p);
    mul_init(cb_p, cb_p, false);
    tile_regs_acquire();
    mul_tiles(cb_p, cb_p, 0, 0, 0);
    mul_tiles(cb_p, cb_p, 1, 1, 1);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile<true>(0, cb_q, 0);
    pack_tile<true>(1, cb_q, 1);
    tile_regs_release();
    cb_push_back(cb_q, 2);
    POP(cb_p, 2);
    WAIT(cb_q, 2);
    cb_reserve_back(o, 1);
    pack_reconfig_data_format(o);
    reconfig_data_format(cb_q, cb_x);
    matmul_init(cb_x, cb_q, 0);
    tile_regs_acquire();
    for (uint32_t r = 0; r < 4; r++) matmul_tiles(cb_x, cb_q, r, r & 1, 0);
    POP(cb_q, 2);
    pack1(o);
}
#endif
#ifdef DBG_STAIR4
// T<=4 staircase, one staircase per token: every weight tile multiplied by 4 token tiles, K-tiles kt < 32 / >= 32 in
// two passes of 4 dest tiles; then 8 x (P * D) and 8 + 2 matmuls (row-t selector @ (P * D), S @ C)
constexpr uint32_t cb_p = 10, cb_q = 11;
void dot_stair4(uint32_t w, uint32_t o) {
    cb_reserve_back(cb_p, 8);
    pack_reconfig_data_format(cb_p);
    for (uint32_t hh = 0; hh < 2; hh++) {
        reconfig_data_format(w, cb_x);
        matmul_init(cb_x, w, 0);
        tile_regs_acquire();
        for (uint32_t k0 = 0; k0 < KT / 2; k0 += CHUNK) {
            WAIT(w, CHUNK);
            for (uint32_t t = 0; t < CHUNK; t++)
                for (uint32_t tok = 0; tok < 4; tok++) matmul_tiles(cb_x, w, (k0 + t + 16 * tok) % KT, t, tok);
            POP(w, CHUNK);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t tok = 0; tok < 4; tok++) pack_tile<true>(tok, cb_p, hh * 4 + tok);
        tile_regs_release();
    }
    cb_push_back(cb_p, 8);
    WAIT(cb_p, 8);
    cb_reserve_back(cb_q, 8);
    pack_reconfig_data_format(cb_q);
    reconfig_data_format(cb_p, cb_p);
    mul_init(cb_p, cb_p, false);
    for (uint32_t hh = 0; hh < 2; hh++) {
        tile_regs_acquire();
        for (uint32_t i = 0; i < 4; i++) mul_tiles(cb_p, cb_p, hh * 4 + i, hh * 4 + i, i);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < 4; i++) pack_tile<true>(i, cb_q, hh * 4 + i);
        tile_regs_release();
    }
    cb_push_back(cb_q, 8);
    POP(cb_p, 8);
    WAIT(cb_q, 8);
    cb_reserve_back(o, 1);
    pack_reconfig_data_format(o);
    reconfig_data_format(cb_q, cb_x);
    matmul_init(cb_x, cb_q, 0);
    tile_regs_acquire();
    for (uint32_t r = 0; r < 10; r++) matmul_tiles(cb_x, cb_q, r, r & 7, 0);
    POP(cb_q, 8);
    pack1(o);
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
    for (uint32_t i = core; i < count * FT; i += ncores) {
#if defined(DBG_DEQ)
        deq(cb_g);
        dot_wd(cb_ga);
        deq(cb_u);
        dot_wd(cb_ua);
#elif defined(DBG_STAIR4)
        dot_stair4(cb_g, cb_ga);
        dot_stair4(cb_u, cb_ua);
#elif defined(DBG_STAIR)
        dot_stair(cb_g, cb_ga);
        dot_stair(cb_u, cb_ua);
#else
        dot(cb_g, cb_ga);
        dot(cb_u, cb_ua);
#endif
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
        WAIT(cb_w, 1);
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
