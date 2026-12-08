// HC read P2 compute, core for down column tile n:
//   inv_b = rsqrt(rowsum(sum_ks Gp_b,ks) / H + eps)   (sum over K slices and row sum in one accumulating matmul with a
//                                                      ones tile: every column holds the row's sum of squares)
//   d     = sum_b inv_b * sum_ks Pp_b,ks,n           (fp32 on the SFPU, partials unpacked straight to dest)
//   n < LRT: lo = silu(d) -> cb 16 (bf16); the inject column tile: cc = d -> cb 17 (fp32)
//   core 0 also packs inv_b (4 tiles) -> cb 18 for P3.
// Compile-time: INVH_BITS (fp32 bits of 1/H), EPS_BITS. Core n: is_cc = n >= LRT, write_inv = n == 0.
// Defines: GX, KS, LRT.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"
#include "common.hpp"

constexpr uint32_t cb_G = 0, cb_one = 1, cb_P = 2, cb_inv = 4;
constexpr uint32_t cb_lo = 16, cb_cc = 17, cb_invo = 18;

#ifdef SKIP_MATH
constexpr bool MATH_ON = false;
#else
constexpr bool MATH_ON = true;
#endif

void kernel_main() {
    constexpr uint32_t INVH_BITS = get_compile_time_arg_val(0);
    constexpr uint32_t EPS_BITS = get_compile_time_arg_val(1);
    const uint32_t n = core_index();
    const bool is_cc = n >= LRT;
    const bool write_inv = n == 0;
    compute_kernel_hw_startup(cb_G, cb_one, cb_inv);
    CircularBuffer(cb_G).wait_front(4 * KS);
    CircularBuffer(cb_one).wait_front(1);
    cb_reserve_back(cb_inv, 4);
    if (write_inv) {
        cb_reserve_back(cb_invo, 4);
    }
    reconfig_data_format(cb_one, cb_G);
    for (uint32_t b = 0; b < 4; b++) {
        pack_reconfig_data_format(cb_inv);
        matmul_init(cb_G, cb_one, 0);
        tile_regs_acquire();
        if constexpr (MATH_ON) {
            for (uint32_t ks = 0; ks < KS; ks++) {
                matmul_tiles(cb_G, cb_one, b * KS + ks, 0, 0);
            }
            binop_with_scalar_tile_init();
            mul_unary_tile(0, INVH_BITS);
            add_unary_tile(0, EPS_BITS);
            rsqrt_tile_init();
            rsqrt_tile(0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_inv, b);
        if (write_inv) {
            pack_reconfig_data_format(cb_invo);
            pack_tile(0, cb_invo, b);
        }
        tile_regs_release();
    }
    cb_push_back(cb_inv, 4);
    if (write_inv) {
        cb_push_back(cb_invo, 4);
    }
    CircularBuffer(cb_G).pop_front(4 * KS);
    // d = sum_b inv_b * sum_ks P
    CircularBuffer(cb_inv).wait_front(4);
    CircularBuffer(cb_P).wait_front(4 * KS);
    const uint32_t o = is_cc ? cb_cc : cb_lo;
    cb_reserve_back(o, 1);
    pack_reconfig_data_format(o);
    reconfig_data_format_srca(cb_P);
    tile_regs_acquire();
    for (uint32_t b = 0; b < 4 && MATH_ON; b++) {
        const uint32_t acc = b == 0 ? 0 : 2;          // branch b's scaled sum lands in dst 0 (b = 0) or dst 2
        copy_init(cb_P);
        copy_tile(cb_P, b * KS, acc);
        for (uint32_t ks = 1; ks < KS; ks++) {
            copy_init(cb_P);
            copy_tile(cb_P, b * KS + ks, 1);
            add_binary_tile_init();
            add_binary_tile(acc, 1, acc);
        }
        copy_init(cb_inv);
        copy_tile(cb_inv, b, 1);
        mul_binary_tile_init();
        mul_binary_tile(acc, 1, acc);
        if (b) {
            add_binary_tile_init();
            add_binary_tile(0, 2, 0);
        }
    }
    if (!is_cc && MATH_ON) {
        silu_tile_init();
        silu_tile(0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, o, 0);
    tile_regs_release();
    cb_push_back(o, 1);
    CircularBuffer(cb_P).pop_front(4 * KS);
    CircularBuffer(cb_inv).pop_front(4);
}
