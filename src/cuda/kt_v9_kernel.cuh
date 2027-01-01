// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cuda_runtime.h>
#include "kt_v7r_host.h"

// A thread owns one wheel offset across up to 64 consecutive tiles.
// A block queue compacts the live bits before the line sieve.
namespace v9 {
using Count = unsigned long long;
constexpr unsigned block = 256;
constexpr unsigned queue_size = 1024;
struct Tables {
    KtV7rTables primes;
    uint32_t step[KT_V7R_LINE_COUNT];
    uint32_t h[28], k;
};
struct Counters {
    Count pass_l2, pass_ext, pass_line, fallback;
    unsigned pass_fermat;
};
__constant__ Tables tab;
__constant__ uint16_t residues[KT_V7R_NRES];

__device__ __forceinline__ void warp_add(Count *dst, unsigned value) {
    unsigned sum = __reduce_add_sync(0xffffffffu, value);
    if ((threadIdx.x & 31) == 0) atomicAdd(dst, Count(sum));
}

__device__ __forceinline__ void line_test(uint64_t off, unsigned index, unsigned tile,
                                         const uint64_t *line, Counters *stats,
                                         uint64_t *pending, unsigned capacity) {
    for (int i = 0; i < KT_V7R_LINE_COUNT; ++i) {
        uint32_t q = tab.primes.line_q[i];
        // M may be 47#. Add tile * (M mod q) to off to avoid overflowing u64.
        uint64_t delta = off + tile * tab.step[i];
        uint32_t r = residues[KT_V7R_MAX_CHEAP + i]
                   + kt_mod_u64_bar(delta, q, tab.primes.line_m[i]);
        if (r >= q) r -= q;
        if ((line[i * KT_V7R_LINE_KILL_WORDS + (r >> 6)] >> (r & 63)) & 1) return;
    }
    Count slot = atomicAdd(&stats->pass_line, 1ULL);
    if (slot < capacity) pending[slot] = (uint64_t(index) << 6) | tile;
}

template<bool Trace>
__global__ void sieve(const uint64_t *__restrict__ offsets, unsigned n, unsigned nt,
                      const uint64_t *__restrict__ kill, const uint64_t *__restrict__ line,
                      Counters *stats, uint64_t *pending, unsigned capacity, uint8_t *trace) {
    __shared__ uint64_t shared_off[block];
    __shared__ unsigned queue[queue_size], used;
    unsigned lane = threadIdx.x, first = blockIdx.x * blockDim.x, index = first + lane;
    if (!lane) used = 0;
    uint64_t off = index < n ? offsets[index] : 0;
    shared_off[lane] = off;
    __syncthreads();

    uint64_t live = index < n ? (~uint64_t(0) >> (64 - nt)) : 0;
    uint64_t l2 = live;
    #pragma unroll
    for (int i = 0; i < KT_V7R_MAX_CHEAP; ++i) {
        if (i < tab.primes.n_cheap) {
            uint32_t q = tab.primes.cheap_q[i];
            uint32_t r = residues[i] + kt_mod_u64_bar(off, q, tab.primes.cheap_m[i]);
            if (r >= q) r -= q;
            live &= ~kill[i * 97 + r];
            if (i + 1 == tab.primes.n_cheap_lt64) l2 = live;
        }
    }
    if constexpr (Trace) {
        if (index < n) {
            for (unsigned t = 0; t < nt; ++t)
                trace[size_t(t) * n + index] = !((l2 >> t) & 1) ? 0 : !((live >> t) & 1) ? 1 : 2;
        }
    }
    unsigned count = __popcll(live);
    warp_add(&stats->pass_l2, __popcll(l2));
    warp_add(&stats->pass_ext, count);
    unsigned slot = count ? atomicAdd(&used, count) : 0;
    unsigned fallback = 0;
    while (live) {
        unsigned t = __ffsll(live) - 1;
        live &= live - 1;
        if (slot < queue_size) queue[slot] = (lane << 6) | t;
        else {
            // Queue exhaustion changes scheduling only. Never drop a candidate.
            line_test(off, index, t, line, stats, pending, capacity);
            ++fallback;
        }
        ++slot;
    }
    warp_add(&stats->fallback, fallback);
    __syncthreads();
    for (unsigned j = lane; j < min(used, queue_size); j += blockDim.x) {
        unsigned packed = queue[j], owner = packed >> 6;
        line_test(shared_off[owner], first + owner, packed & 63, line, stats, pending, capacity);
    }
}

// Host checks the compact line survivor count before launch. The output
// cannot be larger. A separate launch avoids divergent multi-limb work.
__global__ void fermat(kt_uint128 base, uint64_t M, const uint64_t *offsets, unsigned n,
                       const uint64_t *pending, unsigned count, Counters *stats,
                       uint64_t *survivors, uint8_t *trace) {
    unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= count) return;
    uint64_t key = pending[j];
    unsigned index = key >> 6, t = key & 63;
    kt_uint128 candidate = base + kt_uint128(t) * M + offsets[index];
    if (trace) trace[size_t(t) * n + index] = 3;
    for (unsigned i = 0; i < tab.k; ++i)
        if (!kt_fermat2_mont(candidate + tab.h[i])) return;
    survivors[atomicAdd(&stats->pass_fermat, 1u)] = key;
}
} // namespace v9
