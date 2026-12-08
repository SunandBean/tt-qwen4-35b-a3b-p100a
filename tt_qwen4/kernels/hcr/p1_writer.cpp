// HC read P1 writer, core (b, ks, gc): per group NN tiles (cb 16) -> Pp pages (b*KS + ks)*DN + n0 + q;
// gc == 0: the sum-of-squares tile (cb 17) -> Gp page b*KS + ks. Common args: p_addr, g_addr. Defines as the reader.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#include "common.hpp"

void kernel_main() {
    constexpr auto p_a = TensorAccessorArgs<0>();
    constexpr auto g_a = TensorAccessorArgs<p_a.next_compile_time_args_offset()>();
    const uint32_t i = core_index();
    const uint32_t b = i / (KS * NGC), ks = (i / NGC) % KS, gc = i % NGC;
    const uint32_t tb = get_tile_size(16);
    const auto p_acc = TensorAccessor(p_a, get_common_arg_val<uint32_t>(0), tb);
    const auto g_acc = TensorAccessor(g_a, get_common_arg_val<uint32_t>(1), tb);
    Noc noc;
    CircularBuffer pcb(16), gcb(17);
    for (uint32_t g = 0; g < GPC; g++) {
        const uint32_t n0 = (gc * GPC + g) * NN;
        pcb.wait_front(NN);
        auto src = use<CircularBuffer::AddrSelector::READ_PTR>(pcb);
        for (uint32_t q = 0; q < NN; q++) {
            noc.async_write(src, p_acc, tb, {.offset_bytes = q * tb}, {.page_id = (b * KS + ks) * DN + n0 + q});
        }
        noc.async_write_barrier();
        pcb.pop_front(NN);
    }
    if (gc == 0) {
        gcb.wait_front(1);
        auto src = use<CircularBuffer::AddrSelector::READ_PTR>(gcb);
        noc.async_write(src, g_acc, tb, {.offset_bytes = 0}, {.page_id = b * KS + ks});
        noc.async_write_barrier();
        gcb.pop_front(1);
    }
}
