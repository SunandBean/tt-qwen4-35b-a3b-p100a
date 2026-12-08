// HC read P3 reader, core for H column tile c: lo (LRT tiles bf16) -> cb_lo, up_b[kt, c] (up [1,4,LRT*32,NT*32] BFP8:
// page (b*LRT + kt)*NT + c) -> cb_up, then per branch R_b tile c (page b*NT + c), the norm weight tile (wfull, rows
// repeated, same paging) and inv_b (page b) -> cb_R / cb_w / cb_inv.
// c = core index. Common args: lo_addr, up_addr, r_addr, w_addr, inv_addr. Defines: GX, NT, LRT.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#include "common.hpp"

constexpr uint32_t cb_lo = 0, cb_up = 1, cb_R = 2, cb_w = 3, cb_inv = 4;


void kernel_main() {
    constexpr auto l_a = TensorAccessorArgs<0>();
    constexpr auto u_a = TensorAccessorArgs<l_a.next_compile_time_args_offset()>();
    constexpr auto r_a = TensorAccessorArgs<u_a.next_compile_time_args_offset()>();
    constexpr auto w_a = TensorAccessorArgs<r_a.next_compile_time_args_offset()>();
    constexpr auto i_a = TensorAccessorArgs<w_a.next_compile_time_args_offset()>();
    const uint32_t c = core_index();
    const uint32_t tl = get_tile_size(cb_lo), tu = get_tile_size(cb_up), tr = get_tile_size(cb_R);
    const auto l_acc = TensorAccessor(l_a, get_common_arg_val<uint32_t>(0), tl);
    const auto u_acc = TensorAccessor(u_a, get_common_arg_val<uint32_t>(1), tu);
    const auto r_acc = TensorAccessor(r_a, get_common_arg_val<uint32_t>(2), tr);
    const auto w_acc = TensorAccessor(w_a, get_common_arg_val<uint32_t>(3), tr);
    const auto i_acc = TensorAccessor(i_a, get_common_arg_val<uint32_t>(4), tr);
    Noc noc;
    CircularBuffer lcb(cb_lo), ucb(cb_up), rcb(cb_R), wcb(cb_w), icb(cb_inv);
    // R / w / inv first (they do not depend on the previous program's lo... but they do on inv; all are ready
    // when this program starts), then up weights, then lo
    rcb.reserve_back(4);
    wcb.reserve_back(4);
    icb.reserve_back(4);
    for (uint32_t b = 0; b < 4; b++) {
        RD(r_acc, rcb, tr, {.page_id = b * NT + c}, {.offset_bytes = b * tr});
        RD(w_acc, wcb, tr, {.page_id = b * NT + c}, {.offset_bytes = b * tr});
        RD(i_acc, icb, tr, {.page_id = b}, {.offset_bytes = b * tr});
    }
    lcb.reserve_back(LRT);
    for (uint32_t t = 0; t < LRT; t++) {
        RD(l_acc, lcb, tl, {.page_id = t}, {.offset_bytes = t * tl});
    }
    ucb.reserve_back(4 * LRT);
    for (uint32_t t = 0; t < 4 * LRT; t++) {
        RD(u_acc, ucb, tu, {.page_id = t * NT + c}, {.offset_bytes = t * tu});
    }
    noc.async_read_barrier();
    rcb.push_back(4);
    wcb.push_back(4);
    icb.push_back(4);
    lcb.push_back(LRT);
    ucb.push_back(4 * LRT);
}
