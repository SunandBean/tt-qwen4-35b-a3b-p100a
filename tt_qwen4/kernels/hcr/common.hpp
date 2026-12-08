// HC read: shared helpers for the three programs (cores in row-major order on a GX-wide logical grid, all
// per-call values as common runtime args; each core derives its role from its own coordinates).
#pragma once
#include <cstdint>

#ifdef SKIP_READ
#define RD(...) (void)0
#else
#define RD(...) noc.async_read(__VA_ARGS__)
#endif

inline uint32_t core_index() { return get_absolute_logical_y() * GX + get_absolute_logical_x(); }
