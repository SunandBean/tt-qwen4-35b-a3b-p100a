// S2 hyper-connection write writer: out_b tile c -> page b*NT + c of [1,4,32,NT*32] (NT: define).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

inline uint32_t core_index() { return get_absolute_logical_y() * GX + get_absolute_logical_x(); }

constexpr uint32_t cb_out = 16;

void kernel_main() {
    constexpr auto o_a = TensorAccessorArgs<0>();
    const uint32_t c = core_index();
    const uint32_t o_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t tb = get_tile_size(cb_out);
    const auto o_acc = TensorAccessor(o_a, o_addr, tb);
    Noc noc;
    CircularBuffer ocb(cb_out);
    for (uint32_t b = 0; b < 4; b++) {
        ocb.wait_front(1);
        auto src = use<CircularBuffer::AddrSelector::READ_PTR>(ocb);
        noc.async_write(src, o_acc, tb, {.offset_bytes = 0}, {.page_id = b * NT + c});
        noc.async_write_barrier();
        ocb.pop_front(1);
    }
}
