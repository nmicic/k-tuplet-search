// SPDX-License-Identifier: Apache-2.0
/* kt_v7r_host.h -- host-side tables for the v7r filter and the tile sieve.
 * Plain C++ (no CUDA headers), so the CPU tests build with g++ alone. */
#ifndef KT_V7R_HOST_H
#define KT_V7R_HOST_H

#include <stdint.h>
#include <stddef.h>
#include "kt_v7r_math.h"

#ifndef KT_V7R_MAX_CHEAP
#define KT_V7R_MAX_CHEAP 16          /* enough for any wheel >= 31# or 47# minus 3 primes */
#endif
#define KT_V7R_LINE_COUNT 125        /* 101..863, same primes and table layout as v8 */
#define KT_V7R_LINE_KILL_WORDS 14
#define KT_V7R_NRES (KT_V7R_MAX_CHEAP + KT_V7R_LINE_COUNT)
#define KT_TS_MAX_SIEVE 160          /* tile sieve: every prime <= 863 that is not in the wheel */

static inline int kt_is_prime_small(uint32_t q) {
    if (q < 2) return 0;
    for (uint32_t d = 2; d * d <= q; d++) if (q % d == 0) return 0;
    return 1;
}

static inline uint64_t kt_bar_m64(uint32_t q) { return (uint64_t)(((kt_uint128)1 << 64) / q); }
static inline uint32_t kt_bar_m32(uint32_t q) { return (uint32_t)((((uint64_t)1) << 32) / q); }

/* a^-1 mod q for gcd(a, q) = 1 (extended Euclid). */
static inline uint32_t kt_inv_mod(uint32_t a, uint32_t q) {
    int64_t t = 0, nt = 1, r = q, nr = a % q;
    while (nr) { int64_t qq = r / nr, tmp;
        tmp = t - qq * nt; t = nt; nt = tmp;
        tmp = r - qq * nr; r = nr; nr = tmp; }
    return (uint32_t)(t < 0 ? t + q : t);
}

/* ---------------- v7r tables (steps 1-4) ---------------- */
typedef struct {
    int      n_cheap;                       /* primes < 100 that do not divide the wheel modulus */
    int      n_cheap_lt64;                  /* how many of them are < 64 (the old "L2" counter) */
    uint32_t cheap_q [KT_V7R_MAX_CHEAP];
    uint64_t cheap_m [KT_V7R_MAX_CHEAP];    /* floor(2^64 / q) */
    uint64_t cheap_lo[KT_V7R_MAX_CHEAP];    /* forbidden residues of n mod q, bits 0..63 */
    uint64_t cheap_hi[KT_V7R_MAX_CHEAP];    /* bits 64..127 */
    uint32_t line_q[KT_V7R_LINE_COUNT];
    uint64_t line_m[KT_V7R_LINE_COUNT];
} KtV7rTables;

/* Step 1: the cheap list depends on the wheel. A prime q is in the wheel iff
 * q divides the wheel modulus, so plain wheels drop the primes they already
 * guarantee (41, 43, 47 at 47#) and quotient wheels (47#/31) get the dropped
 * prime back as a cheap check instead of leaving it unchecked.
 * Returns 0, or -1 if the list would exceed KT_V7R_MAX_CHEAP. */
static inline int kt_v7r_build_tables(const int *H, int k, uint64_t wheel_modulus, KtV7rTables *T) {
    T->n_cheap = 0; T->n_cheap_lt64 = 0;
    for (uint32_t q = 2; q < 100; q++) {
        if (!kt_is_prime_small(q) || wheel_modulus % q == 0) continue;
        if (T->n_cheap == KT_V7R_MAX_CHEAP) return -1;
        int i = T->n_cheap++;
        T->cheap_q[i] = q; T->cheap_m[i] = kt_bar_m64(q);
        T->cheap_lo[i] = T->cheap_hi[i] = 0;
        for (int j = 0; j < k; j++) {
            uint32_t f = (q - (uint32_t)H[j] % q) % q;          /* n == f (mod q) kills member j */
            if (f < 64) T->cheap_lo[i] |= 1ull << f; else T->cheap_hi[i] |= 1ull << (f - 64);
        }
        if (q < 64) T->n_cheap_lt64 = i + 1;
    }
    int n = 0;
    for (uint32_t q = 101; q <= 863; q++)
        if (kt_is_prime_small(q)) { T->line_q[n] = q; T->line_m[n] = kt_bar_m64(q); n++; }
    return n == KT_V7R_LINE_COUNT ? 0 : -2;
}

/* Step 3: residues of each tile base, computed once per launch on the host
 * (a few thousand 128-bit mods) instead of 13 u128 mods per block per tile.
 * out[t*KT_V7R_NRES + i] = (cursor + t*M) mod cheap_q[i]   (i < n_cheap)
 * out[t*KT_V7R_NRES + KT_V7R_MAX_CHEAP + j] = (cursor + t*M) mod line_q[j] */
static inline void kt_v7r_tile_residues(kt_uint128 cursor, uint64_t M, unsigned n_tiles,
                                        const KtV7rTables *T, uint16_t *out) {
    for (unsigned t = 0; t < n_tiles; t++) {
        kt_uint128 b = cursor + (kt_uint128)t * M;
        uint16_t *o = out + (size_t)t * KT_V7R_NRES;
        for (int i = 0; i < KT_V7R_MAX_CHEAP; i++)
            o[i] = i < T->n_cheap ? (uint16_t)(b % T->cheap_q[i]) : 0;
        for (int j = 0; j < KT_V7R_LINE_COUNT; j++)
            o[KT_V7R_MAX_CHEAP + j] = (uint16_t)(b % T->line_q[j]);
    }
}

/* The v8 line-kill table layout: bit r of prime j set iff n == r (mod q_j) kills a member. */
static inline void kt_v7r_line_kill(const int *H, int k, const KtV7rTables *T, uint64_t *out /* 125*14 */) {
    for (int j = 0; j < KT_V7R_LINE_COUNT; j++) {
        uint64_t *w = out + (size_t)j * KT_V7R_LINE_KILL_WORDS;
        for (int x = 0; x < KT_V7R_LINE_KILL_WORDS; x++) w[x] = 0;
        uint32_t q = T->line_q[j];
        for (int i = 0; i < k; i++) { uint32_t f = (q - (uint32_t)H[i] % q) % q; w[f >> 6] |= 1ull << (f & 63); }
    }
}

/* ---------------- tile-sieve tables ---------------- */
typedef struct {
    int      n;                              /* sieve primes: all primes <= 863 not dividing M */
    uint32_t q[KT_TS_MAX_SIEVE];
    uint64_t m64[KT_TS_MAX_SIEVE];
    uint32_t m32[KT_TS_MAX_SIEVE];
    uint32_t mq_inv[KT_TS_MAX_SIEVE];        /* (M mod q)^-1 mod q */
} KtTsTables;

static inline int kt_ts_build_tables(uint64_t M, uint32_t max_q, KtTsTables *S) {
    S->n = 0;
    for (uint32_t q = 2; q <= max_q; q++) {
        if (!kt_is_prime_small(q) || M % q == 0) continue;
        if (S->n == KT_TS_MAX_SIEVE) return -1;
        int i = S->n++;
        S->q[i] = q; S->m64[i] = kt_bar_m64(q); S->m32[i] = kt_bar_m32(q);
        S->mq_inv[i] = kt_inv_mod((uint32_t)(M % q), q);
    }
    return 0;
}

/* Residues of the segment's first tile base: seg_res[j] = seg_base mod q_j. */
static inline void kt_ts_seg_residues(kt_uint128 seg_base, const KtTsTables *S, uint16_t *seg_res) {
    for (int j = 0; j < S->n; j++) seg_res[j] = (uint16_t)(seg_base % S->q[j]);
}

#endif /* KT_V7R_HOST_H */
