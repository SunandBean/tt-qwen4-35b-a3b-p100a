// Program B compute, a15k down for prefill (T > 4, step 7 track K). Per routed entry j (H rows = tokens, routing weight
// already applied by program A):
//   W'[kk, q] = Q[kk, q] * D_row(kk, q)       (COL_kk @ DC_q broadcasts D row kk down the tile; dest-reuse multiply)
//   S_h      = sum_kk H_kk @ COL_{NB + kk / BK}  (column NB + kb = sum of H over block kb; C rows NB.. of DC)
//   y_q     += sum_kk H_kk @ W'[kk, q] + S_h @ DC_q     (S_h only meets the C rows 16-31 of DC_q)
// y accumulates over entries in L1 (packer L1 accumulation, fp32).
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/pack.h"
#include "api/compute/bcast.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/cb_api.h"
#include "api/dataflow/circular_buffer.h"
#include "tools/profiler/kernel_profiler.hpp"
#ifdef K_PROF
#define KZ(n) DeviceZoneScopedN(n)
#else
#define KZ(n)
#endif

namespace {
constexpr uint32_t FT = 16;
#ifndef KBK
#define KBK 1
#endif
constexpr uint32_t BK = KBK, NB = FT / BK, CTL_SLOTS = 2;
#ifndef KPK
#define KPK 0                    // 1: down dc packed 2 experts per tile (a15k64: rows 16 (e % 2) .. +15 of page e / 2)
#endif
inline uint32_t row_page(uint32_t r) { return r < 16 ? r : r + 16; }   // 32 B page of row r (faces 0/1 or 2/3)   // K-tiles per block (1: a15k, 2: a15k64); DC rows 0..NB-1 = D, NB.. = C
constexpr uint32_t cb_hh = 0, cb_d = 1, cb_ctl = 4, cb_wd = 9, cb_cst = 13, cb_sh = 14, cb_dc = 15, cb_y = 16, cb_dr = 20, cb_drr = 21;
inline void WAIT(uint32_t cb, uint32_t n) { CircularBuffer(cb).wait_front(n); }
inline void POP(uint32_t cb, uint32_t n) { CircularBuffer(cb).pop_front(n); }
}  // namespace

void kernel_main() {
    constexpr uint32_t NQ = get_compile_time_arg_val(0);
    constexpr uint32_t NW = FT * NQ;
    compute_kernel_hw_startup(cb_hh, cb_d, cb_y);
    WAIT(cb_ctl, 1);
    const uint32_t count = read_tile_value(cb_ctl, 0, 0);
    WAIT(cb_cst, 32);
    cb_reserve_back(cb_y, NQ);
    if (count == 0) {
        pack_reconfig_data_format(cb_y);
        tile_regs_acquire();
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t q = 0; q < NQ; q++) pack_tile<true>(q, cb_y, q);
        tile_regs_release();
    }
    for (uint32_t j = 0; j < count; j++) {
        { KZ("BWAIT"); WAIT(cb_hh, FT); WAIT(cb_d, NW); WAIT(cb_dc, NQ); }
        const uint32_t ro = KPK ? (read_tile_value(cb_ctl, 0, CTL_SLOTS + j) & 1) * 16 : 0;   // this expert's dc rows
        // W' = Q * D_row
        {
        KZ("BDEQ");
#ifdef K_DEQMM
        cb_reserve_back(cb_wd, NW);
        pack_reconfig_data_format(cb_wd);
        for (uint32_t a = 0; a < NW; a += 4) {
            reconfig_data_format(cb_dc, cb_cst);
            matmul_init(cb_cst, cb_dc, 0);
            tile_regs_acquire();
            static_assert(BK == 1, "K_DEQMM: a15k (block 32) only");
            for (uint32_t s = 0; s < 4; s++) matmul_tiles(cb_cst, cb_dc, (a + s) / NQ, (a + s) % NQ, s);
            reconfig_data_format_srcb(cb_cst, cb_d);
            binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_d);
            for (uint32_t s = 0; s < 4; s++) {
                binary_dest_reuse_tiles<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_d, a + s, s);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t s = 0; s < 4; s++) pack_tile<true>(s, cb_wd, a + s);
            tile_regs_release();
        }
#else
        // DC tiles (Bfp8_b) -> bf16 in cb_dr (NQ tiles at the CB base); through cb_drr (32 B pages) page q * 64 + kk is a
        // tile whose rows 0 of faces 0/1 are D row kk of DC_q: a row-broadcast multiply dequantizes Q
        cb_reserve_back(cb_dr, NQ);
        pack_reconfig_data_format(cb_dr);
        reconfig_data_format_srca(cb_dc);
        copy_init(cb_dc);
        tile_regs_acquire();
        for (uint32_t q = 0; q < NQ; q++) copy_tile(cb_dc, q, q);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t q = 0; q < NQ; q++) pack_tile<true>(q, cb_dr, q);
        tile_regs_release();
        cb_push_back(cb_dr, NQ);
        WAIT(cb_dr, NQ);
        cb_reserve_back(cb_wd, NW);
        pack_reconfig_data_format(cb_wd);
        reconfig_data_format(cb_d, cb_drr);
        mul_bcast_rows_init_short(cb_d, cb_drr);
        for (uint32_t a = 0; a < NW; a += 4) {
            tile_regs_acquire();
            for (uint32_t s = 0; s < 4; s++) mul_tiles_bcast_rows(cb_d, cb_drr, a + s, ((a + s) % NQ) * 64 + row_page(ro + (a + s) / NQ / BK), s);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t s = 0; s < 4; s++) pack_tile<true>(s, cb_wd, a + s);
            tile_regs_release();
        }
        POP(cb_dr, NQ);
#endif
        cb_push_back(cb_wd, NW);
        POP(cb_d, NW);
        }
        KZ("BREST");
        // S_h
        cb_reserve_back(cb_sh, 1);
        pack_reconfig_data_format(cb_sh);
        reconfig_data_format(cb_cst, cb_hh);
        matmul_init(cb_hh, cb_cst, 0);
        tile_regs_acquire();
        for (uint32_t kk = 0; kk < FT; kk++) matmul_tiles(cb_hh, cb_cst, kk, ro + NB + kk / BK, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_sh);
        tile_regs_release();
        cb_push_back(cb_sh, 1);
        // y += H @ W' + S_h @ DC
        WAIT(cb_wd, NW);
        WAIT(cb_sh, 1);
        pack_reconfig_data_format(cb_y);
        reconfig_data_format(cb_wd, cb_hh);
        matmul_init(cb_hh, cb_wd, 0);
        tile_regs_acquire();
        for (uint32_t kk = 0; kk < FT; kk++) {
            for (uint32_t q = 0; q < NQ; q++) matmul_tiles(cb_hh, cb_wd, kk, kk * NQ + q, q);
        }
        reconfig_data_format(cb_dc, cb_sh);
        matmul_init(cb_sh, cb_dc, 0);
        for (uint32_t q = 0; q < NQ; q++) matmul_tiles(cb_sh, cb_dc, 0, q, q);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_l1_acc(j > 0 ? 1 : 0);
        for (uint32_t q = 0; q < NQ; q++) pack_tile<true>(q, cb_y, q);
        pack_reconfig_l1_acc(0);
        tile_regs_release();
        POP(cb_hh, FT);
        POP(cb_wd, NW);
        POP(cb_sh, 1);
        POP(cb_dc, NQ);
    }
    cb_push_back(cb_y, NQ);
}
