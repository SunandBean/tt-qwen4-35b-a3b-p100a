// Program B reader, a15k down for prefill (T > 4, step 7 track K): as b_reader.cpp, NQ output tiles per core, plus per
// entry the NQ scale/offset tiles (dc tensor [1, 257, 32, 2048]: rows 0-15 D, 16-31 C) and the 32 COL tiles once.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#include "picks.hpp"

constexpr uint32_t CTL_WORDS = 1024, CTL_SLOTS = 2, FT = 16, NT = 64, NCOL = 32, TB16 = 2048;
constexpr uint32_t cb_hh = 0, cb_d = 1, cb_ctl = 4, cb_cst = 13, cb_dc = 15;
#ifndef KPK
#define KPK 0                    // 1: down dc packed 2 experts per tile (a15k64: rows 16 (e % 2) .. +15 of page e / 2)
#endif


void kernel_main() {
    constexpr uint32_t NQ = get_compile_time_arg_val(0);
    constexpr auto h_a = TensorAccessorArgs<1>();
    constexpr auto d_a = TensorAccessorArgs<h_a.next_compile_time_args_offset()>();
    constexpr auto c_a = TensorAccessorArgs<d_a.next_compile_time_args_offset()>();
    constexpr auto dc_a = TensorAccessorArgs<c_a.next_compile_time_args_offset()>();
    constexpr auto k_a = TensorAccessorArgs<dc_a.next_compile_time_args_offset()>();
    const uint32_t nt0 = get_arg_val<uint32_t>(0);
    const uint32_t tb_h = get_tile_size(cb_hh), tb_d = get_tile_size(cb_d), tb_dc = get_tile_size(cb_dc);
    const auto h_acc = TensorAccessor(h_a, get_arg_val<uint32_t>(1), tb_h);
    const auto d_acc = TensorAccessor(d_a, get_arg_val<uint32_t>(2), tb_d);
    const uint32_t c_addr = get_arg_val<uint32_t>(3);
    const auto dc_acc = TensorAccessor(dc_a, get_arg_val<uint32_t>(4), tb_dc);
    const auto k_acc = TensorAccessor(k_a, get_arg_val<uint32_t>(5), TB16);
    Noc noc;
    CircularBuffer ccb(cb_ctl), scb(cb_cst);
    ccb.reserve_back(1);
    {
        const auto p_acc = TensorAccessor(c_a, c_addr, 128);
        for (uint32_t r = 0; r < PICKS; r++) {
            noc.async_read(p_acc, ccb, 128, {.page_id = r}, {.offset_bytes = CTL_WORDS * 4 + r * 128});
        }
        noc.async_read_barrier();
        build_ctl(reinterpret_cast<volatile uint32_t*>(ccb.get_write_ptr()),
                  reinterpret_cast<volatile uint32_t*>(ccb.get_write_ptr() + CTL_WORDS * 4), PICKS);
    }
    volatile uint32_t* ctl = reinterpret_cast<volatile uint32_t*>(ccb.get_write_ptr());
    ccb.push_back(1);
    const uint32_t count = ctl[0];
    scb.reserve_back(NCOL);
    for (uint32_t i = 0; i < NCOL; i++) noc.async_read(k_acc, scb, TB16, {.page_id = i}, {.offset_bytes = i * TB16});
    noc.async_read_barrier();
    scb.push_back(NCOL);
    CircularBuffer hcb(cb_hh), dcb(cb_d), dccb(cb_dc);
    for (uint32_t j = 0; j < count; j++) {
        const uint32_t e = ctl[CTL_SLOTS + j], base = e * (FT * NT);
        hcb.reserve_back(FT);
        dcb.reserve_back(FT * NQ);
        dccb.reserve_back(NQ);
        for (uint32_t kk = 0; kk < FT; kk++) {
            noc.async_read(h_acc, hcb, tb_h, {.page_id = j * FT + kk}, {.offset_bytes = kk * tb_h});
            for (uint32_t q = 0; q < NQ; q++) {
                noc.async_read(d_acc, dcb, tb_d, {.page_id = base + kk * NT + nt0 + q}, {.offset_bytes = (kk * NQ + q) * tb_d});
            }
        }
        for (uint32_t q = 0; q < NQ; q++) {
            noc.async_read(dc_acc, dccb, tb_dc, {.page_id = (KPK ? e / 2 : e) * NT + nt0 + q}, {.offset_bytes = q * tb_dc});
        }
        noc.async_read_barrier();
        hcb.push_back(FT);
        dcb.push_back(FT * NQ);
        dccb.push_back(NQ);
    }
}
