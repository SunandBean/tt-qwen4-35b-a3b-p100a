// HC read P1 compute, core (b, ks, gc):
//   per group of NN down column tiles: P[:, n0 + q] = sum_k R_b[:, k] @ dnw_b[k, n0 + q] over the K slice
//     (R fp32 -> srcA as TF32, dnw = norm weight * down, bf16; fp32 dest accumulation; NN <= 4 dest tiles) -> cb 16
//   gc == 0: elementwise sum of R_b^2 over the slice, exact fp32 (cb 2 unpacked straight to dest, SFPU) -> cb 17
// The per-row 1/rms of branch b is applied in P2 (a row scale commutes with the matmul).
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"
#include "common.hpp"

constexpr uint32_t cb_R = 0, cb_dn = 1, cb_Rg = 2, cb_P = 16, cb_G = 17;

#ifdef SKIP_MATH
constexpr bool MATH_ON = false;
#else
constexpr bool MATH_ON = true;
#endif

void kernel_main() {
    const uint32_t gc = core_index() % NGC;
    compute_kernel_hw_startup(cb_R, cb_dn, cb_P);
    CircularBuffer(cb_R).wait_front(KT);
    for (uint32_t g = 0; g < GPC; g++) {
        cb_reserve_back(cb_P, NN);
        pack_reconfig_data_format(cb_P);
        reconfig_data_format(cb_dn, cb_R);
        matmul_init(cb_R, cb_dn, 0);
        tile_regs_acquire();
        for (uint32_t k = 0; k < KT; k += CH) {
            CircularBuffer(cb_dn).wait_front(CH * NN);
            for (uint32_t t = 0; t < CH && MATH_ON; t++) {
                for (uint32_t q = 0; q < NN; q++) {
                    matmul_tiles(cb_R, cb_dn, k + t, t * NN + q, q);
                }
            }
            CircularBuffer(cb_dn).pop_front(CH * NN);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t q = 0; q < NN; q++) {
            pack_tile(q, cb_P, q);
        }
        tile_regs_release();
        cb_push_back(cb_P, NN);
    }
    CircularBuffer(cb_R).pop_front(KT);
    if (gc == 0) {
        CircularBuffer(cb_Rg).wait_front(KT);
        cb_reserve_back(cb_G, 1);
        pack_reconfig_data_format(cb_G);
        reconfig_data_format_srca(cb_Rg);
        tile_regs_acquire();
        for (uint32_t t = 0; t < KT && MATH_ON; t++) {
            const uint32_t d = t == 0 ? 0 : 1;
            copy_init(cb_Rg);
            copy_tile(cb_Rg, t, d);
            mul_binary_tile_init();
            mul_binary_tile(d, d, d);
            if (d) {
                add_binary_tile_init();
                add_binary_tile(0, 1, 0);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_G, 0);
        tile_regs_release();
        cb_push_back(cb_G, 1);
        CircularBuffer(cb_Rg).pop_front(KT);
    }
}
