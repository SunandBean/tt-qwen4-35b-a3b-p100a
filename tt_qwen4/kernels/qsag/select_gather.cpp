// QSA select + gather (data movement only, track L round 2). Same packing as gather.cpp, but the block selection is
// done here from the block scores instead of a precomputed mask: exact top-K by a radix select on the fp32 bit
// patterns (scores are >= 0, so unsigned order = value order), ties at the K-th value taken in index order = the
// reference's stable descending sort. Rows with cb <= K take every complete block.
// Work item (r, h): row r, KV head h. sc: row-major fp32 [1,1,32,nb] block scores (row r = query row r); qcols:
// row-major fp32 [1,1,32,32] (col 0 vis, col 2 cb). Block list = the top-K blocks b < cb (index order), then the tail
// block cb if vis > 4*cb; copied to user NKV*r + h of dst, as in gather.cpp.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t RCH = 8192;                             // bytes per score read

static inline uint32_t key_of(uint32_t u) { return (u & 0x80000000u) ? 0u : u; }   // -0 / negatives -> 0

void kernel_main() {
    constexpr uint32_t WT = get_compile_time_arg_val(0);
    constexpr uint32_t ST = get_compile_time_arg_val(1);
    constexpr uint32_t SGT = get_compile_time_arg_val(2);
    constexpr uint32_t CAP = get_compile_time_arg_val(3);
    constexpr uint32_t NKV = get_compile_time_arg_val(4);
    constexpr auto m_a = TensorAccessorArgs<5>();
    constexpr auto q_a = TensorAccessorArgs<m_a.next_compile_time_args_offset()>();
    constexpr auto s_a = TensorAccessorArgs<q_a.next_compile_time_args_offset()>();
    constexpr auto d_a = TensorAccessorArgs<s_a.next_compile_time_args_offset()>();
    const uint32_t m_addr = get_arg_val<uint32_t>(0), nb = get_arg_val<uint32_t>(1);
    const uint32_t q_addr = get_arg_val<uint32_t>(2);
    const uint32_t s_addr = get_arg_val<uint32_t>(3), d_addr = get_arg_val<uint32_t>(4);
    const uint32_t K = get_arg_val<uint32_t>(5);
    const uint32_t n_items = get_arg_val<uint32_t>(6);
    const uint32_t TB = 2048;
    const auto ma = TensorAccessor(m_a, m_addr, nb * 4);
    const auto qa = TensorAccessor(q_a, q_addr, 128);
    const auto sa = TensorAccessor(s_a, s_addr, TB);
    const auto da = TensorAccessor(d_a, d_addr, TB);
    CircularBuffer cb(0);
    cb.reserve_back(1);
    const uint32_t base = cb.get_write_ptr();
    const uint32_t q_l1 = base;                                    // 128 B
    const uint32_t h_l1 = base + 128;                              // 4096 x 4 B histogram
    const uint32_t i_l1 = h_l1 + 4096 * 4;                         // CAP x 4 B block list
    const uint32_t t_l1 = i_l1 + ((CAP * 4 + 127) / 128) * 128;    // 2 x WT tiles
    const uint32_t r_l1 = t_l1 + 2 * WT * TB;                      // nb x 4 B scores
    const uint32_t c_l1 = r_l1 + nb * 4;                           // nb x 2 B candidates
    volatile uint32_t* idx = reinterpret_cast<volatile uint32_t*>(i_l1);
    volatile uint32_t* hist = reinterpret_cast<volatile uint32_t*>(h_l1);
    volatile uint32_t* row = reinterpret_cast<volatile uint32_t*>(r_l1);
    volatile uint16_t* cand = reinterpret_cast<volatile uint16_t*>(c_l1);
    {
        volatile uint32_t* z = reinterpret_cast<volatile uint32_t*>(t_l1);
        for (uint32_t i = 0; i < 2 * WT * TB / 4; i++) z[i] = 0;
    }
    for (uint32_t it = 0; it < n_items; it++) {
        const uint32_t r = get_arg_val<uint32_t>(7 + 2 * it), h = get_arg_val<uint32_t>(8 + 2 * it);
        noc_async_read(qa.get_noc_addr(r), q_l1, 128);
        noc_async_read_barrier();
        volatile float* qc = reinterpret_cast<volatile float*>(q_l1);
        const uint32_t vis = static_cast<uint32_t>(qc[0]), cbk = static_cast<uint32_t>(qc[2]);
        const uint32_t lim = cbk < nb ? cbk : nb;
        uint32_t n = 0;
        if (lim <= K) {
            for (uint32_t b = 0; b < lim; b++) idx[n++] = b;
        } else {
            const uint32_t bytes = ((lim * 4 + 63) / 64) * 64;
            for (uint32_t o = 0; o < bytes; o += RCH)
                noc_async_read(ma.get_noc_addr(r, o), r_l1 + o, (bytes - o) < RCH ? (bytes - o) : RCH);
            noc_async_read_barrier();
            // round 1: bits 31..20 over all blocks
            uint32_t need = K;
            for (uint32_t d = 0; d < 4096; d++) hist[d] = 0;
            for (uint32_t b = 0; b < lim; b++) hist[key_of(row[b]) >> 20]++;
            uint32_t acc = 0, d1 = 4095;
            for (;; d1--) { if (acc + hist[d1] >= need || d1 == 0) break; acc += hist[d1]; }
            need -= acc;
            uint32_t nc = 0;
            for (uint32_t b = 0; b < lim; b++) if ((key_of(row[b]) >> 20) == d1) cand[nc++] = b;
            // round 2: bits 19..8 over the candidates
            for (uint32_t d = 0; d < 4096; d++) hist[d] = 0;
            for (uint32_t i = 0; i < nc; i++) hist[(key_of(row[cand[i]]) >> 8) & 0xFFF]++;
            acc = 0;
            uint32_t d2 = 4095;
            for (;; d2--) { if (acc + hist[d2] >= need || d2 == 0) break; acc += hist[d2]; }
            need -= acc;
            uint32_t nc2 = 0;
            for (uint32_t i = 0; i < nc; i++)
                if (((key_of(row[cand[i]]) >> 8) & 0xFFF) == d2) cand[nc2++] = cand[i];
            // round 3: bits 7..0
            for (uint32_t d = 0; d < 256; d++) hist[d] = 0;
            for (uint32_t i = 0; i < nc2; i++) hist[key_of(row[cand[i]]) & 0xFF]++;
            acc = 0;
            uint32_t d3 = 255;
            for (;; d3--) { if (acc + hist[d3] >= need || d3 == 0) break; acc += hist[d3]; }
            need -= acc;                                   // equal-to-v blocks to take, lowest index first
            const uint32_t v = (d1 << 20) | (d2 << 8) | d3;
            for (uint32_t b = 0; b < lim && n < CAP - 1; b++) {
                const uint32_t u = key_of(row[b]);
                if (u > v) idx[n++] = b;
                else if (u == v && need > 0) { idx[n++] = b; need--; }
            }
        }
        if (vis > 4 * cbk) idx[n++] = cbk;
        const uint32_t u = NKV * r + h;
        uint32_t buf = 0;
        for (uint32_t j0 = 0; j0 < n; j0 += 8) {
            const uint32_t tb_l1 = t_l1 + buf * WT * TB;
            noc_async_write_barrier();
            for (uint32_t s = 0; s < 8; s++) {
                const uint32_t rd = 4 * s;
                const uint32_t doff = (rd / 16) * 1024 + (rd % 16) * 32;
                if (j0 + s < n) {
                    const uint32_t b = idx[j0 + s];
                    const uint32_t rs = 4 * (b % 8);
                    const uint32_t soff = (rs / 16) * 1024 + (rs % 16) * 32;
                    const uint32_t sp = (h * ST + b / 8) * WT;
                    for (uint32_t c = 0; c < WT; c++) {
                        const uint32_t l1 = tb_l1 + c * TB + doff;
                        noc_async_read(sa.get_noc_addr(sp + c, soff), l1, 128);
                        noc_async_read(sa.get_noc_addr(sp + c, soff + 512), l1 + 512, 128);
                    }
                } else {
                    for (uint32_t c = 0; c < WT; c++) {
                        volatile uint32_t* z0 = reinterpret_cast<volatile uint32_t*>(tb_l1 + c * TB + doff);
                        for (uint32_t i = 0; i < 32; i++) { z0[i] = 0; z0[128 + i] = 0; }
                    }
                }
            }
            noc_async_read_barrier();
            const uint32_t dp = (u * SGT + j0 / 8) * WT;
            for (uint32_t c = 0; c < WT; c++) noc_async_write(tb_l1 + c * TB, da.get_noc_addr(dp + c), TB);
            buf ^= 1;
        }
        noc_async_write_barrier();
    }
}
