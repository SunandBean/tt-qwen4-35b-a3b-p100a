// HC read P2 writer, core n: n < LRT -> lo tile n (cb 16, bf16); else the inject logits cc (cb 17, page 0);
// core 0 also inv [1,4,32,32] (cb 18, 4 tiles). Common args: lo_addr, cc_addr, inv_addr. Defines: GX, LRT.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#include "common.hpp"

template <typename Acc>
inline void drain(Noc& noc, const Acc& acc, uint32_t cb_id, uint32_t page0, uint32_t n) {
    const uint32_t tb = get_tile_size(cb_id);
    CircularBuffer cb(cb_id);
    cb.wait_front(n);
    auto src = use<CircularBuffer::AddrSelector::READ_PTR>(cb);
    for (uint32_t t = 0; t < n; t++) {
        noc.async_write(src, acc, tb, {.offset_bytes = t * tb}, {.page_id = page0 + t});
    }
    noc.async_write_barrier();
    cb.pop_front(n);
}

void kernel_main() {
    constexpr auto l_a = TensorAccessorArgs<0>();
    constexpr auto c_a = TensorAccessorArgs<l_a.next_compile_time_args_offset()>();
    constexpr auto i_a = TensorAccessorArgs<c_a.next_compile_time_args_offset()>();
    const uint32_t n = core_index();
    const auto l_acc = TensorAccessor(l_a, get_common_arg_val<uint32_t>(0), get_tile_size(16));
    const auto c_acc = TensorAccessor(c_a, get_common_arg_val<uint32_t>(1), get_tile_size(17));
    const auto i_acc = TensorAccessor(i_a, get_common_arg_val<uint32_t>(2), get_tile_size(18));
    Noc noc;
    if (n == 0) {
        drain(noc, i_acc, 18, 0, 4);
    }
    if (n < LRT) {
        drain(noc, l_acc, 16, n, 1);
    } else {
        drain(noc, c_acc, 17, 0, 1);
    }
}
