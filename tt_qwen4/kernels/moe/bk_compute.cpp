// Program B compute, a15k down (step 7 track K), NQ = 1. Per active entry j and routed row t = toks[i]:
//   V = sum_kt HS[i, kt] @ Q_kt + HC[i] @ ONES   (rows kt: partial of K-tile kt; rows 16 + kt: sum of h over K-tile kt)
// then, for all (j, i) at the end: y = sum SEL_t @ (V * DC_j)   (DC rows 0-15 = D, rows 16-31 = C).
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/cb_api.h"
#include "api/dataflow/circular_buffer.h"

namespace {
#ifndef KBK
#define KBK 1
#endif
// K-tiles per scale/offset block (1: a15k, 2: a15k64). DC rows 0..NB-1 = D, NB..2NB-1 = C (NB = FT / BK blocks);
// staircase: H (j, kt) row -> row kt / BK of tile kt (partials), row NB + kt / BK of HC tile kt % BK (block sums)
constexpr uint32_t BK = KBK;
constexpr uint32_t FT = 16, HT = FT + BK, T = PICKS, CTL_ROWS = 258, ONES = 36;
constexpr uint32_t GBJ = T == 1 ? 8 : (T == 2 ? 4 : 2), CAP = GBJ * HT * T;   // reader batches (bk_reader.cpp)
constexpr uint32_t cb_d = 1, cb_ctl = 4, cb_hs = 12, cb_cst = 13, cb_dc = 15, cb_p = 18, cb_q = 19, cb_y = 16;
inline void WAIT(uint32_t cb, uint32_t n) { CircularBuffer(cb).wait_front(n); }
inline void POP(uint32_t cb, uint32_t n) { CircularBuffer(cb).pop_front(n); }
}  // namespace

void kernel_main() {
    compute_kernel_hw_startup(cb_hs, cb_d, cb_y);
    WAIT(cb_ctl, 1);
    const uint32_t count = read_tile_value(cb_ctl, 0, 0);
    const uint32_t rows = read_tile_value(cb_ctl, 0, 1);
    WAIT(cb_cst, 37);
    uint8_t tokq[40], jq[40];                    // token and entry of each V tile (small: TRISC stacks are tiny)
    uint32_t nq = 0;
    pack_reconfig_data_format(cb_p);
    reconfig_data_format(cb_d, cb_hs);
    matmul_init(cb_hs, cb_d, 0);
    // entries in groups of <= GJ whose routed rows fit the 4 fp32 dest tiles together: one dest pass per group
    uint8_t ntok[40];
    uint8_t toks[40][4];
    for (uint32_t j = 0; j < count; j++) {
        uint32_t n = 0;
        for (uint32_t r = 0; r < rows; r++) {
            for (uint32_t p = 0; p < 10; p++) {
                if (read_tile_value(cb_ctl, 0, CTL_ROWS + r * 20 + 2 * p) == j) toks[j][n++] = r;
            }
        }
        ntok[j] = n;
    }
    for (uint32_t j0 = 0; j0 < count; j0 += GBJ) {
        const uint32_t g = (count - j0) < GBJ ? (count - j0) : GBJ;
        WAIT(cb_hs, CAP);
        WAIT(cb_d, GBJ * FT);
        for (uint32_t gi = 0; gi < g; gi++) {
            const uint32_t j = j0 + gi, n = ntok[j];
            cb_reserve_back(cb_p, n);
            tile_regs_acquire();
#ifndef K_NOMM
            for (uint32_t kt = 0; kt < FT; kt++) {
                for (uint32_t i = 0; i < n; i++) matmul_tiles(cb_hs, cb_d, gi * HT * T + i * HT + kt, gi * FT + kt, i);
            }
#endif
            reconfig_data_format_srca(cb_d, cb_cst);
            for (uint32_t i = 0; i < n; i++) {
                for (uint32_t b = 0; b < BK; b++) matmul_tiles(cb_hs, cb_cst, gi * HT * T + i * HT + FT + b, ONES, i);
            }
            reconfig_data_format_srca(cb_cst, cb_d);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < n; i++) pack_tile<true>(i, cb_p, i);
            tile_regs_release();
            cb_push_back(cb_p, n);
            for (uint32_t i = 0; i < n; i++) { tokq[nq] = toks[j][i]; jq[nq++] = j; }
        }
        POP(cb_hs, CAP);
        POP(cb_d, GBJ * FT);
    }
    // V * DC for all tiles
    WAIT(cb_p, nq);
    WAIT(cb_dc, count);
    cb_reserve_back(cb_q, nq);
    pack_reconfig_data_format(cb_q);
    reconfig_data_format(cb_p, cb_dc);
    mul_init(cb_p, cb_dc, false);
    for (uint32_t a = 0; a < nq; a += 4) {
        const uint32_t m = (nq - a) < 4 ? (nq - a) : 4;
        tile_regs_acquire();
#ifndef K_NOTAIL
        for (uint32_t s = 0; s < m; s++) mul_tiles(cb_p, cb_dc, a + s, jq[a + s], s);
#endif
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t s = 0; s < m; s++) pack_tile<true>(s, cb_q, a + s);
        tile_regs_release();
    }
    cb_push_back(cb_q, nq);
    POP(cb_p, nq);
    WAIT(cb_q, nq);
    cb_reserve_back(cb_y, 1);
    pack_reconfig_data_format(cb_y);
    reconfig_data_format(cb_q, cb_cst);
    matmul_init(cb_cst, cb_q, 0);
    tile_regs_acquire();
    for (uint32_t a = 0; a < nq; a++) matmul_tiles(cb_cst, cb_q, 32 + tokq[a], a, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_y);
    tile_regs_release();
    cb_push_back(cb_y, 1);
    POP(cb_q, nq);
    POP(cb_dc, count);
}
