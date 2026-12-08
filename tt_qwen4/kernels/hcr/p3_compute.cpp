// HC read P3 compute, core for H column tile c:
//   g_b = sigmoid(lo @ up_b[:, c])                      (bf16 x BFP8 into fp32 dest)
//   x   = sum_b g_b * (R_b * w_b * inv_b)              (R, w, inv, the running sum unpacked straight to fp32 dest;
//                                                        products and sums on the SFPU)
// Define: LRT.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"
#include "common.hpp"

constexpr uint32_t cb_lo = 0, cb_up = 1, cb_R = 2, cb_w = 3, cb_inv = 4, cb_x = 5, cb_out = 16;

inline void copy_in(uint32_t cb, uint32_t i, uint32_t d) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, i, d);
}

#ifdef SKIP_MATH
constexpr bool MATH_ON = false;
#else
constexpr bool MATH_ON = true;
#endif

void kernel_main() {
    compute_kernel_hw_startup(cb_lo, cb_up, cb_out);
    CircularBuffer(cb_R).wait_front(4);
    CircularBuffer(cb_w).wait_front(4);
    CircularBuffer(cb_inv).wait_front(4);
    CircularBuffer(cb_lo).wait_front(LRT);
    CircularBuffer(cb_up).wait_front(4 * LRT);
    for (uint32_t b = 0; b < 4; b++) {
        const uint32_t o = b == 3 ? cb_out : cb_x;
        cb_reserve_back(o, 1);
        pack_reconfig_data_format(o);
        reconfig_data_format(cb_up, cb_lo);
        matmul_init(cb_lo, cb_up, 0);
        tile_regs_acquire();
        for (uint32_t kt = 0; kt < LRT && MATH_ON; kt++) {
            matmul_tiles(cb_lo, cb_up, kt, b * LRT + kt, 0);
        }
        if constexpr (MATH_ON) {
        sigmoid_tile_init();
        sigmoid_tile(0);
        copy_in(cb_R, b, 1);
        copy_in(cb_w, b, 2);
        mul_binary_tile_init();
        mul_binary_tile(1, 2, 1);
        copy_in(cb_inv, b, 2);
        mul_binary_tile_init();
        mul_binary_tile(1, 2, 1);
        mul_binary_tile(0, 1, 0);
        }
        if (b) {
            CircularBuffer(cb_x).wait_front(1);
            if constexpr (MATH_ON) {
            copy_in(cb_x, 0, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, o, 0);
        tile_regs_release();
        if (b) {
            CircularBuffer(cb_x).pop_front(1);
        }
        cb_push_back(o, 1);
    }
}
