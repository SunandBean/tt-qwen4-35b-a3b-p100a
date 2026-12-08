// Program A reader, a15k gate_up (step 7 track K). Weights: q in -7..7 as Bfp4_b tiles (same layout as a_reader.cpp),
// dc [1, 257, 128, 1024] Bfp8_b: rows 0-63 D[kt, n] (scale per 32 along K), rows 64-127 C[kt, n] (offset).
// Builds once: x (64 tiles), constants (32 COL_c tiles: ones in column c; 4 SEL_t: ones in row t), the staircase
// tiles XS[t, kt] (x row t of K-tile kt in row kt % 32, zeros elsewhere) for every row t < T.
// Per work item (j, c): routing-weight tile (element 1 = bitmask of the rows routed to j), 64 gate tiles, 4 gate dc
// tiles (D lo, D hi, C lo, C hi); up tiles + up dc tiles by the writer (DUALNOC) or here.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#include "picks.hpp"
#include "tools/profiler/kernel_profiler.hpp"
#ifdef K_PROF
#define KZ(n) DeviceZoneScopedN(n)
#else
#define KZ(n)
#endif
#include <cstdint>
constexpr uint32_t CTL_WORDS = 1024, CTL_SLOTS = 2, CTL_ROWS = 258;
#ifndef KBK
#define KBK 1                    // K-tiles per scale/offset block: 1 = a15k (32), 2 = a15k64
#endif
constexpr uint32_t BK = KBK, NH = 64 / BK / 32, NDC = 2 * NH;   // dc tiles per column: D tiles 0..NH-1, C tiles NH..
constexpr uint32_t KT = 64, FT = 16, GU_NT = 32, DC_T = NDC * GU_NT;   // dc tiles per expert
#ifndef A_CHUNK
#define A_CHUNK 8
#endif
constexpr uint32_t CHUNK = A_CHUNK;
#ifndef PICKS
#error "a15k kernels need picks mode (T <= 4)"
#endif
constexpr uint32_t T = PICKS;
constexpr uint32_t cb_x = 0, cb_g = 1, cb_u = 2, cb_w = 3, cb_ctl = 4;
constexpr uint32_t cb_xs = 12, cb_cst = 13, cb_dcg = 15, cb_dcu = 17;
constexpr uint32_t TB16 = 2048, NCST = 37;

inline void zero_tiles(uint32_t addr, uint32_t ntiles) {      // 2 KB from MEM_ZEROS, then 2 KB local copies
    if (ntiles == 0) return;
    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t b = 0; b < TB16; b += MEM_ZEROS_SIZE) noc_async_read(z, addr + b, MEM_ZEROS_SIZE);
    noc_async_read_barrier();
    const uint64_t src = get_noc_addr(addr);
    for (uint32_t t = 1; t < ntiles; t++) noc_async_read(src, addr + t * TB16, TB16);
    noc_async_read_barrier();
}
// byte offset of (row, col) in a bf16 32x32 tile (faces of 16x16)
inline uint32_t off16(uint32_t r, uint32_t c) {
    return ((r >> 4) * 2 + (c >> 4)) * 512 + ((r & 15) * 16 + (c & 15)) * 2;
}
inline void noc_row(uint32_t src_tile, uint32_t sr, uint32_t dst_tile, uint32_t dr) {   // async, local NoC
    noc_async_read(get_noc_addr(src_tile + off16(sr, 0)), dst_tile + off16(dr, 0), 32);
    noc_async_read(get_noc_addr(src_tile + off16(sr, 16)), dst_tile + off16(dr, 16), 32);
}
inline void copy_row(uint32_t src_tile, uint32_t sr, uint32_t dst_tile, uint32_t dr) {   // 32 bf16 values
    for (uint32_t f = 0; f < 2; f++) {
        volatile uint32_t* s = reinterpret_cast<volatile uint32_t*>(src_tile + off16(sr, 16 * f));
        volatile uint32_t* d = reinterpret_cast<volatile uint32_t*>(dst_tile + off16(dr, 16 * f));
        for (uint32_t w = 0; w < 8; w++) d[w] = s[w];
    }
}

void kernel_main() {
    constexpr auto x_a = TensorAccessorArgs<0>();
    constexpr auto gu_a = TensorAccessorArgs<x_a.next_compile_time_args_offset()>();
    constexpr auto c_a = TensorAccessorArgs<gu_a.next_compile_time_args_offset()>();
    constexpr auto dc_a = TensorAccessorArgs<c_a.next_compile_time_args_offset()>();
    constexpr auto k_a = TensorAccessorArgs<dc_a.next_compile_time_args_offset()>();
    const uint32_t core = get_arg_val<uint32_t>(0);
    const uint32_t ncores = get_arg_val<uint32_t>(1);
    const uint32_t x_addr = get_arg_val<uint32_t>(2);
    const uint32_t gu_addr = get_arg_val<uint32_t>(3);
    const uint32_t c_addr = get_arg_val<uint32_t>(4);
    const uint32_t dc_addr = get_arg_val<uint32_t>(5);
    const uint32_t k_addr = get_arg_val<uint32_t>(6);
    const uint32_t tb_x = get_tile_size(cb_x);
    const uint32_t tb_g = get_tile_size(cb_g);
    const uint32_t tb_dc = get_tile_size(cb_dcg);
    const auto x_acc = TensorAccessor(x_a, x_addr, tb_x);
    const auto gu_acc = TensorAccessor(gu_a, gu_addr, tb_g);
    const auto dc_acc = TensorAccessor(dc_a, dc_addr, tb_dc);
    const auto k_acc = TensorAccessor(k_a, k_addr, TB16);
    Noc noc;

    CircularBuffer ccb(cb_ctl);
    ccb.reserve_back(1);
    {
        const auto p_acc = TensorAccessor(c_a, c_addr, 128);
        for (uint32_t r = 0; r < T; r++) {
            noc.async_read(p_acc, ccb, 128, {.page_id = r}, {.offset_bytes = CTL_WORDS * 4 + r * 128});
        }
        noc.async_read_barrier();
        build_ctl(reinterpret_cast<volatile uint32_t*>(ccb.get_write_ptr()),
                  reinterpret_cast<volatile uint32_t*>(ccb.get_write_ptr() + CTL_WORDS * 4), T);
    }
    volatile uint32_t* ctl = reinterpret_cast<volatile uint32_t*>(ccb.get_write_ptr());
    ccb.push_back(1);
    const uint32_t count = ctl[0];
    const uint32_t rows = ctl[1];

    CircularBuffer xcb(cb_x), scb(cb_cst), xscb(cb_xs);
    xcb.reserve_back(KT);
    const uint32_t xb = xcb.get_write_ptr();
    for (uint32_t t = 0; t < KT; t++) {
        noc.async_read(x_acc, xcb, tb_x, {.page_id = t}, {.offset_bytes = t * tb_x});
    }
    // constants, built locally (a DRAM copy read by all 64 cores at once cost ~15 us): 32 COL_c (ones in column c),
    // 4 SEL_t (ones in row t), ONES
    scb.reserve_back(NCST);
    {
        KZ("CST");
        const uint32_t cst = scb.get_write_ptr();
        zero_tiles(cst, NCST - 1);
        for (uint32_t c = 0; c < 32; c++) {
            for (uint32_t r = 0; r < 32; r++) *reinterpret_cast<volatile uint16_t*>(cst + c * TB16 + off16(r, c)) = 0x3F80;
        }
        for (uint32_t t = 0; t < 4; t++) {
            volatile uint32_t* p = reinterpret_cast<volatile uint32_t*>(cst + (32 + t) * TB16 + off16(t, 0));
            for (uint32_t w = 0; w < 8; w++) p[w] = p[w + 128] = 0x3F803F80u;     // faces 0 and 1 (+512 B)
        }
        volatile uint32_t* o = reinterpret_cast<volatile uint32_t*>(cst + 36 * TB16);
        for (uint32_t w = 0; w < 512; w++) o[w] = 0x3F803F80u;
    }
    scb.push_back(NCST);
    xcb.push_back(KT);
    // staircase tiles
#if PICKS <= 4      // staircase x (decode); prefill (T > 4) dequantizes the weights instead (ak_compute.cpp)
    {
    KZ("XS");
    xscb.reserve_back(T * KT);
    const uint32_t xs = xscb.get_write_ptr();
#ifndef K_NOSTAIR
    zero_tiles(xs, T * KT);
    for (uint32_t t = 0; t < T; t++) {
        for (uint32_t kt = 0; kt < KT; kt++) noc_row(xb + kt * TB16, t, xs + (t * KT + kt) * TB16, (kt / BK) & 31);
    }
    noc_async_read_barrier();
#endif
    xscb.push_back(T * KT);
    }

#endif
    CircularBuffer gcb(cb_g), ucb(cb_u), wcb(cb_w), dgcb(cb_dcg), ducb(cb_dcu);
    for (uint32_t i = core; i < count * FT; i += ncores) {
        KZ("RITEM");
        const uint32_t j = i / FT, c = i % FT;
        const uint32_t e = ctl[CTL_SLOTS + j];
        // routing-weight column tile (fp32): element (r, 0) = weight of row r for entry j; element 1 = row bitmask
        wcb.reserve_back(1);
        volatile uint32_t* w = reinterpret_cast<volatile uint32_t*>(wcb.get_write_ptr());
        for (uint32_t q = 0; q < 1024; q++) w[q] = 0;
        uint32_t mask = 0;
        for (uint32_t r = 0; r < rows; r++) {
            for (uint32_t p = 0; p < 10; p++) {
                if (ctl[CTL_ROWS + r * 20 + 2 * p] == j) {
                    w[(r < 16) ? r * 16 : 512 + (r - 16) * 16] = ctl[CTL_ROWS + r * 20 + 2 * p + 1];
                    mask |= 1u << r;
                }
            }
        }
        w[1] = mask;
        wcb.push_back(1);
#ifdef DUALNOC
        for (uint32_t half = 0; half < 1; half++) {
#else
        for (uint32_t half = 0; half < 2; half++) {
#endif
            CircularBuffer& cb = half ? ucb : gcb;
            CircularBuffer& dcb = half ? ducb : dgcb;
            const uint32_t col = c + half * FT;
            const uint32_t base = e * (KT * GU_NT);
            // the whole column (64 tiles) and its 4 dc tiles in one batch: one DRAM round trip per projection;
            // the CB holds two columns, so the next item's batch is in flight while compute finishes this one
            cb.reserve_back(KT);
            dcb.reserve_back(NDC);
            for (uint32_t k = 0; k < KT; k++) {
                noc.async_read(gu_acc, cb, tb_g, {.page_id = base + k * GU_NT + col}, {.offset_bytes = k * tb_g});
            }
            for (uint32_t rt = 0; rt < NDC; rt++) {
                noc.async_read(dc_acc, dcb, tb_dc, {.page_id = e * DC_T + rt * GU_NT + col}, {.offset_bytes = rt * tb_dc});
            }
            noc.async_read_barrier();
            cb.push_back(KT);
            dcb.push_back(NDC);
        }
    }
}
