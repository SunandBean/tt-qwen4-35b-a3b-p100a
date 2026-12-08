// HC read P1 reader, core i = (b, ks, gc): branch b, K slice ks (k-tiles k0 = ks*KT .. k0+KT-1), down column groups
// gc*GPC .. gc*GPC+GPC-1 (NN tiles each).
//   R_b tiles k0..k0+KT-1 (page b*NT + k) -> cb 0, kept resident for all groups; core gc == 0 also copies them
//   L1 -> L1 into cb 2 (sum of squares on the SFPU needs its own unpack-to-dest CB);
//   per group, per chunk of CH k-tiles: dnw_b[k, n0..n0+NN-1] (page (b*NT + k)*DN + n) -> cb 1.
// Common args: r_addr, dn_addr. Defines: GX, NT, DN, KT, CH, KS, NN, NGC, GPC.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#include "common.hpp"

void kernel_main() {
    constexpr auto r_a = TensorAccessorArgs<0>();
    constexpr auto d_a = TensorAccessorArgs<r_a.next_compile_time_args_offset()>();
    const uint32_t i = core_index();
    const uint32_t b = i / (KS * NGC), ks = (i / NGC) % KS, gc = i % NGC;
    const uint32_t k0 = ks * KT;
    constexpr uint32_t cb_R = 0, cb_dn = 1, cb_Rg = 2;
    const uint32_t tr = get_tile_size(cb_R), td = get_tile_size(cb_dn);
    const auto r_acc = TensorAccessor(r_a, get_common_arg_val<uint32_t>(0), tr);
    const auto d_acc = TensorAccessor(d_a, get_common_arg_val<uint32_t>(1), td);
    Noc noc;
    CircularBuffer rcb(cb_R), dcb(cb_dn), gcb(cb_Rg);
    rcb.reserve_back(KT);
    for (uint32_t t = 0; t < KT; t++) {
        RD(r_acc, rcb, tr, {.page_id = b * NT + k0 + t}, {.offset_bytes = t * tr});
    }
    noc.async_read_barrier();
    if (gc == 0) {
        gcb.reserve_back(KT);
#ifndef SKIP_READ
        noc_async_read(get_noc_addr(my_x[noc_index], my_y[noc_index], rcb.get_write_ptr()), gcb.get_write_ptr(),
                       KT * tr);
        noc_async_read_barrier();
#endif
        gcb.push_back(KT);
    }
    rcb.push_back(KT);
    for (uint32_t g = 0; g < GPC; g++) {
        const uint32_t n0 = (gc * GPC + g) * NN;
        for (uint32_t k = 0; k < KT; k += CH) {
            dcb.reserve_back(CH * NN);
            for (uint32_t t = 0; t < CH; t++) {
                const uint32_t base = (b * NT + k0 + k + t) * DN + n0;
                for (uint32_t q = 0; q < NN; q++) {
                    RD(d_acc, dcb, td, {.page_id = base + q}, {.offset_bytes = (t * NN + q) * td});
                }
            }
            noc.async_read_barrier();
            dcb.push_back(CH * NN);
        }
    }
}
