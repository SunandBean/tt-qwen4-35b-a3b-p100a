// HC read P3 writer, core c: x tile c (cb 16) -> page c of x [1,1,32,NT*32]. Common args: x_addr. Define: GX.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#include "common.hpp"

void kernel_main() {
    constexpr auto x_a = TensorAccessorArgs<0>();
    const uint32_t tb = get_tile_size(16);
    const auto x_acc = TensorAccessor(x_a, get_common_arg_val<uint32_t>(0), tb);
    Noc noc;
    CircularBuffer ocb(16);
    ocb.wait_front(1);
    auto src = use<CircularBuffer::AddrSelector::READ_PTR>(ocb);
    noc.async_write(src, x_acc, tb, {.offset_bytes = 0}, {.page_id = core_index()});
    noc.async_write_barrier();
    ocb.pop_front(1);
}
