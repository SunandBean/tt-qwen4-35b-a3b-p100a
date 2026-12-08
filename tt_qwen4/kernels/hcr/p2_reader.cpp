// HC read P2 reader, core for down column tile n: all G partials (Gp [1,4*KS,32,32] fp32, page b*KS+ks) -> cb_G,
// the ones tile (bf16) -> cb_one, the P partials of column n (Pp [1,4*KS,32,DN*32] fp32, page (b*KS+ks)*DN + n) -> cb_P.
// n = core index. Common args: g_addr, one_addr, p_addr. Defines: GX, KS, DN.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#include "common.hpp"

constexpr uint32_t cb_G = 0, cb_one = 1, cb_P = 2;


void kernel_main() {
    constexpr auto g_a = TensorAccessorArgs<0>();
    constexpr auto o_a = TensorAccessorArgs<g_a.next_compile_time_args_offset()>();
    constexpr auto p_a = TensorAccessorArgs<o_a.next_compile_time_args_offset()>();
    const uint32_t n = core_index();
    const auto g_acc = TensorAccessor(g_a, get_common_arg_val<uint32_t>(0), get_tile_size(cb_G));
    const auto o_acc = TensorAccessor(o_a, get_common_arg_val<uint32_t>(1), get_tile_size(cb_one));
    const auto p_acc = TensorAccessor(p_a, get_common_arg_val<uint32_t>(2), get_tile_size(cb_P));
    Noc noc;
    CircularBuffer gcb(cb_G), ocb(cb_one), pcb(cb_P);
    const uint32_t tg = get_tile_size(cb_G), tp = get_tile_size(cb_P);
    gcb.reserve_back(4 * KS);
    ocb.reserve_back(1);
    pcb.reserve_back(4 * KS);
    for (uint32_t t = 0; t < 4 * KS; t++) {
        RD(g_acc, gcb, tg, {.page_id = t}, {.offset_bytes = t * tg});
    }
    RD(o_acc, ocb, get_tile_size(cb_one), {.page_id = 0}, {.offset_bytes = 0});
    for (uint32_t t = 0; t < 4 * KS; t++) {
        RD(p_acc, pcb, tp, {.page_id = t * DN + n}, {.offset_bytes = t * tp});
    }
    noc.async_read_barrier();
    gcb.push_back(4 * KS);
    ocb.push_back(1);
    pcb.push_back(4 * KS);
}
