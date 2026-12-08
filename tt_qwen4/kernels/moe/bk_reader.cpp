// Program B reader, a15k down (step 7 track K), NQ = 1: this core owns output column tile nt of y [32, 2048].
// dc [1, 257, 32, 2048] Bfp8_b: rows 0-15 D[kt, n], rows 16-31 C[kt, n] (16 K-tiles of F = 512).
// Per active entry j (rows routed to j: toks): for each routed row i, 17 tiles: HS[i, kt] (row toks[i] of H (j, kt) in
// row kt, zeros elsewhere) and HC[i] (row toks[i] of H (j, kt) in row 16 + kt, for kt < 16: HC @ ONES puts the K-tile
// sums in rows 16-31, where the dc tile holds C); the 16 weight tiles; the dc tile. H tiles are only a scratch copy.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#include "picks.hpp"
#include <cstdint>
constexpr uint32_t CTL_WORDS = 1024, CTL_SLOTS = 2, CTL_ROWS = 258, FT = 16, NT = 64;
#ifndef PICKS
#error "a15k kernels need picks mode (T <= 4)"
#endif
constexpr uint32_t T = PICKS;
constexpr uint32_t cb_hh = 0, cb_d = 1, cb_ctl = 4, cb_hs = 12, cb_cst = 13, cb_dc = 15;
#ifndef KBK
#define KBK 1
#endif
// K-tiles per scale/offset block (1: a15k, 2: a15k64). DC rows 0..NB-1 = D, NB..2NB-1 = C (NB = FT / BK blocks);
// staircase: H (j, kt) row -> row kt / BK of tile kt (partials), row NB + kt / BK of HC tile kt % BK (block sums)
constexpr uint32_t BK = KBK;
#ifndef KPK
#define KPK 0                    // 1: down dc packed 2 experts per tile (a15k64: rows 16 (e % 2) .. +15 of page e / 2)
#endif
static_assert(!KPK || BK == 2, "packed down dc: a15k64 only");
constexpr uint32_t TB16 = 2048, NCST = 37, HT = FT + BK, NB = FT / BK;
constexpr uint32_t GBJ = T == 1 ? 8 : (T == 2 ? 4 : 2);       // entries per batch (one barrier per batch)
constexpr uint32_t CAP = GBJ * HT * T;                         // staircase tiles per batch; CB = 2 * CAP (kmoe.py)

inline void zero_tiles(uint32_t addr, uint32_t ntiles) {      // 2 KB from MEM_ZEROS, then 2 KB local copies
    if (ntiles == 0) return;
    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t b = 0; b < TB16; b += MEM_ZEROS_SIZE) noc_async_read(z, addr + b, MEM_ZEROS_SIZE);
    noc_async_read_barrier();
    const uint64_t src = get_noc_addr(addr);
    for (uint32_t t = 1; t < ntiles; t++) noc_async_read(src, addr + t * TB16, TB16);
    noc_async_read_barrier();
}
inline uint32_t off16(uint32_t r, uint32_t c) {
    return ((r >> 4) * 2 + (c >> 4)) * 512 + ((r & 15) * 16 + (c & 15)) * 2;
}
inline void noc_row(uint32_t src_tile, uint32_t sr, uint32_t dst_tile, uint32_t dr) {   // async, local NoC
    noc_async_read(get_noc_addr(src_tile + off16(sr, 0)), dst_tile + off16(dr, 0), 32);
    noc_async_read(get_noc_addr(src_tile + off16(sr, 16)), dst_tile + off16(dr, 16), 32);
}
inline void copy_row(uint32_t src_tile, uint32_t sr, uint32_t dst_tile, uint32_t dr) {
    for (uint32_t f = 0; f < 2; f++) {
        volatile uint32_t* s = reinterpret_cast<volatile uint32_t*>(src_tile + off16(sr, 16 * f));
        volatile uint32_t* d = reinterpret_cast<volatile uint32_t*>(dst_tile + off16(dr, 16 * f));
        for (uint32_t w = 0; w < 8; w++) d[w] = s[w];
    }
}

void kernel_main() {
    constexpr auto h_a = TensorAccessorArgs<0>();
    constexpr auto d_a = TensorAccessorArgs<h_a.next_compile_time_args_offset()>();
    constexpr auto c_a = TensorAccessorArgs<d_a.next_compile_time_args_offset()>();
    constexpr auto dc_a = TensorAccessorArgs<c_a.next_compile_time_args_offset()>();
    constexpr auto k_a = TensorAccessorArgs<dc_a.next_compile_time_args_offset()>();
    const uint32_t nt = get_arg_val<uint32_t>(0);
    const uint32_t h_addr = get_arg_val<uint32_t>(1);
    const uint32_t d_addr = get_arg_val<uint32_t>(2);
    const uint32_t c_addr = get_arg_val<uint32_t>(3);
    const uint32_t dc_addr = get_arg_val<uint32_t>(4);
    const uint32_t k_addr = get_arg_val<uint32_t>(5);
    const uint32_t tb_h = get_tile_size(cb_hh);
    const uint32_t tb_d = get_tile_size(cb_d);
    const uint32_t tb_dc = get_tile_size(cb_dc);
    const auto h_acc = TensorAccessor(h_a, h_addr, tb_h);
    const auto d_acc = TensorAccessor(d_a, d_addr, tb_d);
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
    CircularBuffer scb(cb_cst);
    scb.reserve_back(NCST);
    for (uint32_t i = 32; i < NCST; i++) noc.async_read(k_acc, scb, TB16, {.page_id = i}, {.offset_bytes = i * TB16});   // SEL, ONES only
    noc.async_read_barrier();
    scb.push_back(NCST);

    CircularBuffer hscb(cb_hs), dcb(cb_d), dccb(cb_dc);
    // the staircase CB is zeroed once: every entry slot keeps its nonzero rows at the same positions, so later
    // batches only overwrite them (unused token slots are never read)
    hscb.reserve_back(2 * CAP);
    zero_tiles(hscb.get_write_ptr(), 2 * CAP);
    for (uint32_t j0 = 0; j0 < count; j0 += GBJ) {
        const uint32_t g = (count - j0) < GBJ ? (count - j0) : GBJ;
        hscb.reserve_back(CAP);
        dcb.reserve_back(GBJ * FT);
        dccb.reserve_back(g);
        const uint32_t hs = hscb.get_write_ptr();
        uint32_t odd = 0;
        for (uint32_t gi = 0; gi < g; gi++) {
            const uint32_t j = j0 + gi, e = ctl[CTL_SLOTS + j];
            uint32_t n = 0;
            for (uint32_t r = 0; r < rows; r++) {
                for (uint32_t p = 0; p < 10; p++) {
                    if (ctl[CTL_ROWS + r * 20 + 2 * p] != j) continue;
                    // row r of H (j, kt) -> row kt of staircase tile kt, row 16 + kt of the HC tile (remote L1 reads)
                    const uint32_t tb = hs + (gi * HT * T + n * HT) * TB16;
                    for (uint32_t kt = 0; kt < FT; kt++) {
                        for (uint32_t f = 0; f < 2; f++) {
                            const uint64_t src = h_acc.get_noc_addr(j * FT + kt, off16(r, 16 * f));
                            noc_async_read(src, tb + kt * TB16 + off16(kt / BK, 16 * f), 32);
                            noc_async_read(src, tb + (FT + kt % BK) * TB16 + off16(NB + kt / BK, 16 * f), 32);
                        }
                    }
                    n++;
                }
            }
            for (uint32_t kt = 0; kt < FT; kt++) {
                noc.async_read(d_acc, dcb, tb_d, {.page_id = e * (FT * NT) + kt * NT + nt},
                               {.offset_bytes = (gi * FT + kt) * tb_d});
            }
#if KPK
            {   // packed pair: this expert's half (faces 2 (e % 2), +1 of the Bfp8_b tile: 64 exponent bytes, then 4 x 256
                // mantissa bytes) into faces 0/1, faces 2/3 zero: the compute sees the unpacked layout (rows 0-15)
                const uint64_t src = dc_acc.get_noc_addr((e / 2) * NT + nt, 0), z = get_noc_addr(MEM_ZEROS_BASE);
                const uint32_t dst = dccb.get_write_ptr() + gi * tb_dc, h = e & 1;
                noc_async_read(src, dst, 64);                          // all exponents (DRAM reads: 64 B aligned)
                noc_async_read(src + 64 + h * 512, dst + 64, 512);
                noc_async_read(z, dst + 64 + 512, 512);
                odd |= h << gi;
            }
#else
            noc.async_read(dc_acc, dccb, tb_dc, {.page_id = e * NT + nt}, {.offset_bytes = gi * tb_dc});
#endif
        }
        noc.async_read_barrier();
#if KPK
        for (uint32_t gi = 0; gi < g; gi++) {          // exponents of faces 2h, 2h + 1 -> faces 0, 1; faces 2, 3 zero
            volatile uint32_t* x = reinterpret_cast<volatile uint32_t*>(dccb.get_write_ptr() + gi * tb_dc);
            for (uint32_t w = 0; w < 8; w++) {
                if (odd & (1u << gi)) x[w] = x[w + 8];
                x[w + 8] = 0;
            }
        }
#endif
        hscb.push_back(CAP);
        dcb.push_back(GBJ * FT);
        dccb.push_back(g);
    }
}
