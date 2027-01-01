// SPDX-License-Identifier: Apache-2.0
/* kt_v7r_math.h -- residue helpers for the k-tuplet candidate filter.
 *
 * Host and CUDA builds share the integer arithmetic below.
 *
 * Contents
 *   kt_mod_u64_bar   x mod q for 64-bit x without a 64-bit division (Barrett)
 *   kt_mod_u32_bar   x mod q for 32-bit x without a division
 *   kt_bit128        test bit r (< 128) of a two-word mask
 *   kt_large_prime_kills  one shared 128-bit mask replaces per-prime tables for q > diameter
 *   kt_strike_prime  mark, in a T-bit segment of tiles, every tile killed by prime q
 *   kt_mont_*        two-limb Montgomery arithmetic and a base-2 Fermat test
 */
#ifndef KT_V7R_MATH_H
#define KT_V7R_MATH_H

#include <stdint.h>

#if defined(__CUDACC__)
  #define KT_HD __host__ __device__ __forceinline__
#else
  #define KT_HD static inline
#endif

typedef unsigned __int128 kt_uint128;   /* host and device (CUDA >= 11.5) */

KT_HD uint64_t kt_mulhi64(uint64_t a, uint64_t b) {
#if defined(__CUDA_ARCH__)
    return __umul64hi(a, b);
#else
    return (uint64_t)(((kt_uint128)a * b) >> 64);
#endif
}

KT_HD uint32_t kt_mulhi32(uint32_t a, uint32_t b) {
#if defined(__CUDA_ARCH__)
    return __umulhi(a, b);
#else
    return (uint32_t)(((uint64_t)a * b) >> 32);
#endif
}

/* x mod q for any 64-bit x and 2 <= q < 2^32, with m = floor(2^64 / q).
 * qhat = floor(x*m / 2^64) is floor(x/q) or one less, so r is in [0, 2q)
 * and one conditional subtract finishes. Replaces `x % q` (a ~52-instruction
 * subroutine call on sm_120) with ~17 instructions and no subroutine. */
KT_HD uint32_t kt_mod_u64_bar(uint64_t x, uint32_t q, uint64_t m) {
    uint64_t r = x - kt_mulhi64(x, m) * (uint64_t)q;
    return (uint32_t)(r >= q ? r - q : r);
}

/* x mod q for 32-bit x and 2 <= q < 2^32, with m = floor(2^32 / q). */
KT_HD uint32_t kt_mod_u32_bar(uint32_t x, uint32_t q, uint32_t m) {
    uint32_t r = x - kt_mulhi32(x, m) * q;
    return r >= q ? r - q : r;
}

/* Bit r (r < 128) of the 128-bit mask (lo, hi). */
KT_HD int kt_bit128(uint32_t r, uint64_t lo, uint64_t hi) {
    return (int)(((r < 64 ? lo : hi) >> (r & 63)) & 1u);
}

/* For a prime q larger than the pattern diameter D (D < 128), some member
 * n + h (h in H, 0 in H) is divisible by q  iff  r == 0  or  q - r is an
 * offset of the pattern, where r = n mod q. (hlo, hhi) has bit h set for
 * every h in H. One mask serves every prime q > D, so a line sieve can go
 * past 863 without per-prime kill tables. */
KT_HD int kt_large_prime_kills(uint32_t r, uint32_t q, uint64_t hlo, uint64_t hhi, uint32_t D) {
    if (r == 0) return 1;
    uint32_t d = q - r;
    return d <= D && kt_bit128(d, hlo, hhi);
}

/* Sieve over tiles. Candidates of one wheel offset in a segment are
 * n_j = n_0 + j*M, j = 0..T-1 (M = wheel modulus). With r0 = n_0 mod q,
 * mq = M mod q (non-zero: q must not divide M) and mq_inv = mq^-1 mod q, the
 * member n_j + h is divisible by q iff j == (f_h - r0) * mq_inv (mod q),
 * f_h = (-h) mod q. So each member strikes j0, j0+q, j0+2q, ... < T.
 * Bit j of the segment lives in bm[(j >> 5) * stride], bit (j & 31).
 * Requires q < 2^16 (so the product below stays under 2^32). */
KT_HD void kt_strike_prime(uint32_t *bm, uint32_t stride, uint32_t T,
                           uint32_t q, uint32_t m32, uint32_t r0, uint32_t mq_inv,
                           const uint8_t *H, int k) {
    for (int i = 0; i < k; i++) {
        uint32_t hq = kt_mod_u32_bar(H[i], q, m32);
        uint32_t f  = hq ? q - hq : 0u;
        uint32_t d  = f >= r0 ? f - r0 : f + q - r0;
        uint32_t j  = kt_mod_u32_bar(d * mq_inv, q, m32);
        for (; j < T; j += q) bm[(j >> 5) * stride] |= 1u << (j & 31);
    }
}

/* ---------------- Two-limb Montgomery arithmetic (odd n < 2^127) ----------------
 * Replaces the bit-serial kt_u128_mulmod (about 40 instructions per bit of
 * the multiplier, ~3e5 instructions per Fermat test at 93 bits) with word-level
 * multiplication (~1e4 instructions per test, estimate). */
typedef struct { uint64_t n0, n1, ninv; } kt_mont_ctx;   /* ninv = -n^-1 mod 2^64 */

KT_HD uint64_t kt_inv64(uint64_t a) {           /* a odd: a^-1 mod 2^64 by Newton */
    uint64_t x = a;                              /* correct to 3 bits */
    for (int i = 0; i < 5; i++) x *= 2 - a * x;  /* 6, 12, 24, 48, 96 bits */
    return x;
}

KT_HD kt_mont_ctx kt_mont_init(kt_uint128 n) {
    kt_mont_ctx c; c.n0 = (uint64_t)n; c.n1 = (uint64_t)(n >> 64);
    c.ninv = (uint64_t)0 - kt_inv64(c.n0);
    return c;
}

/* a*b*2^-128 mod n for a, b < n (CIOS, two 64-bit limbs). */
KT_HD kt_uint128 kt_mont_mul(kt_uint128 a, kt_uint128 b, const kt_mont_ctx *c) {
    uint64_t a0 = (uint64_t)a, a1 = (uint64_t)(a >> 64);
    uint64_t bw[2] = { (uint64_t)b, (uint64_t)(b >> 64) };
    uint64_t t0 = 0, t1 = 0, t2 = 0;
    for (int i = 0; i < 2; i++) {
        kt_uint128 s = (kt_uint128)a0 * bw[i] + t0;
        t0 = (uint64_t)s;
        s = (kt_uint128)a1 * bw[i] + t1 + (uint64_t)(s >> 64);
        t1 = (uint64_t)s;
        kt_uint128 s2 = (kt_uint128)t2 + (uint64_t)(s >> 64);
        t2 = (uint64_t)s2;
        uint64_t t3 = (uint64_t)(s2 >> 64);
        uint64_t m = t0 * c->ninv;
        s = (kt_uint128)m * c->n0 + t0;                       /* low word becomes 0 */
        s = (kt_uint128)m * c->n1 + t1 + (uint64_t)(s >> 64);
        t0 = (uint64_t)s;
        s2 = (kt_uint128)t2 + (uint64_t)(s >> 64);
        t1 = (uint64_t)s2;
        t2 = t3 + (uint64_t)(s2 >> 64);
    }
    kt_uint128 r = ((kt_uint128)t1 << 64) | t0;
    kt_uint128 n = ((kt_uint128)c->n1 << 64) | c->n0;
    if (t2 || r >= n) r -= n;
    return r;
}

/* 2^(n-1) == 1 (mod n)? n odd, 3 < n < 2^127. Works in Montgomery form:
 * acc starts at R mod n (= Montgomery 1); doubling a Montgomery value is a
 * plain modular doubling, so base 2 costs no multiplications. */
KT_HD int kt_fermat2_mont(kt_uint128 n) {
    if ((n & 1) == 0) return 0;
    kt_mont_ctx c = kt_mont_init(n);
    kt_uint128 one = 1;                           /* R mod n by 128 doublings of 1 */
    for (int i = 0; i < 128; i++) { one <<= 1; if (one >= n) one -= n; }
    kt_uint128 e = n - 1, acc = one;              /* Montgomery(1) */
    int top = 127;
    while (top > 0 && !((e >> top) & 1)) top--;
    for (int b = top; b >= 0; b--) {              /* left to right over every bit of e */
        acc = kt_mont_mul(acc, acc, &c);          /* Montgomery square */
        if ((e >> b) & 1) { acc <<= 1; if (acc >= n) acc -= n; }   /* times 2 */
    }
    return acc == one;                            /* Montgomery(2^(n-1)) == Montgomery(1) */
}

#endif /* KT_V7R_MATH_H */
