// QSA gather (data movement only, track L). Packs the keys (or values) one QSA row attends to into a small paged
// cache, so the attention past the QSA budget reads ~2k keys per row instead of the whole cache.
// Work item (r, h): row r of the pass, KV head h. Reads row r of the block selection mask sel (row-major bf16
// [1,1,32,nb], 1 = selected complete block) and row r of qcols (row-major fp32 [1,1,32,32]: col 0 = visible
// positions vis, col 2 = complete blocks cb). Block list = the selected blocks b < cb in index order (at most CAP-1),
// then the tail block cb if vis > 4*cb. Copies block j's 4 rows of every column tile of head h of src (bf16 TILE
// [NKV,1,S,W]) to rows 4j..4j+3 of user u = NKV*r + h of dst (bf16 TILE [NU,1,SG,W]). A 4-row block never crosses a
// 16-row face: per (block, column tile) two 128-byte reads (left / right face). Rows of the last written tile row
// past the list are zero. The attention reads rows < n = 4*nsel + vis - 4*cb (cur_pos), so nothing else is touched.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t CH = 2048;                              // mask elements per scan chunk (4 KB)

void kernel_main() {
    constexpr uint32_t WT = get_compile_time_arg_val(0);   // column tiles per row (W / 32)
    constexpr uint32_t ST = get_compile_time_arg_val(1);   // tile rows per head in src (S / 32)
    constexpr uint32_t SGT = get_compile_time_arg_val(2);  // tile rows per user in dst (SG / 32)
    constexpr uint32_t CAP = get_compile_time_arg_val(3);  // blocks per user in dst (SG / 4), tail included
    constexpr uint32_t NKV = get_compile_time_arg_val(4);
    constexpr auto m_a = TensorAccessorArgs<5>();
    constexpr auto q_a = TensorAccessorArgs<m_a.next_compile_time_args_offset()>();
    constexpr auto s_a = TensorAccessorArgs<q_a.next_compile_time_args_offset()>();
    constexpr auto d_a = TensorAccessorArgs<s_a.next_compile_time_args_offset()>();
    const uint32_t m_addr = get_arg_val<uint32_t>(0), nb = get_arg_val<uint32_t>(1);
    const uint32_t q_addr = get_arg_val<uint32_t>(2);
    const uint32_t s_addr = get_arg_val<uint32_t>(3), d_addr = get_arg_val<uint32_t>(4);
    const uint32_t n_items = get_arg_val<uint32_t>(5);
    const uint32_t TB = 2048;                              // bf16 tile
    const auto ma = TensorAccessor(m_a, m_addr, nb * 2);
    const auto qa = TensorAccessor(q_a, q_addr, 128);
    const auto sa = TensorAccessor(s_a, s_addr, TB);
    const auto da = TensorAccessor(d_a, d_addr, TB);
    CircularBuffer cb(0);
    cb.reserve_back(1);
    const uint32_t base = cb.get_write_ptr();
    const uint32_t q_l1 = base;                            // 128 B
    const uint32_t m_l1 = base + 128;                      // CH * 2 B
    const uint32_t i_l1 = m_l1 + CH * 2;                   // CAP * 4 B
    const uint32_t t_l1 = i_l1 + ((CAP * 4 + 127) / 128) * 128;  // 2 x WT tiles
    volatile uint32_t* idx = reinterpret_cast<volatile uint32_t*>(i_l1);
    {   // the tile buffers start zeroed (rows past the list in the last tile row)
        volatile uint32_t* z = reinterpret_cast<volatile uint32_t*>(t_l1);
        for (uint32_t i = 0; i < 2 * WT * TB / 4; i++) z[i] = 0;
    }
    for (uint32_t it = 0; it < n_items; it++) {
        const uint32_t r = get_arg_val<uint32_t>(6 + 2 * it), h = get_arg_val<uint32_t>(7 + 2 * it);
        noc_async_read(qa.get_noc_addr(r), q_l1, 128);
        noc_async_read_barrier();
        volatile float* qc = reinterpret_cast<volatile float*>(q_l1);
        const uint32_t vis = static_cast<uint32_t>(qc[0]), cbk = static_cast<uint32_t>(qc[2]);
        // block list
        uint32_t n = 0;
        const uint32_t lim = cbk < nb ? cbk : nb;
        for (uint32_t c0 = 0; c0 < lim && n < CAP - 1; c0 += CH) {
            const uint32_t len = (lim - c0) < CH ? (lim - c0) : CH;
            noc_async_read(ma.get_noc_addr(r, c0 * 2), m_l1, ((len * 2 + 63) / 64) * 64);
            noc_async_read_barrier();
            volatile uint32_t* w = reinterpret_cast<volatile uint32_t*>(m_l1);
            for (uint32_t k = 0; k < (len + 1) / 2 && n < CAP - 1; k++) {
                const uint32_t v = w[k];
                if (v == 0) continue;
                const uint32_t b = c0 + 2 * k;
                if ((v & 0xFFFF) && b < lim) idx[n++] = b;
                if ((v >> 16) && b + 1 < lim && n < CAP - 1) idx[n++] = b + 1;
            }
        }
        if (vis > 4 * cbk) idx[n++] = cbk;
        // copy, one destination tile row (8 blocks, WT tiles) at a time, two buffers
        const uint32_t u = NKV * r + h;
        uint32_t buf = 0;
        for (uint32_t j0 = 0; j0 < n; j0 += 8) {
            const uint32_t tb_l1 = t_l1 + buf * WT * TB;
            noc_async_write_barrier();                     // this buffer's previous writes are out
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
