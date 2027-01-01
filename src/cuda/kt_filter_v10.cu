/* Copyright (c) 2026 Nenad Mićić <nenad@micic.be>
 * SPDX-License-Identifier: Apache-2.0 */
/*
 * kt_filter_v10.cu - prime k-tuplet search engine, generation 10 (GPU).
 *
 * Finds prime k-tuplets n + h_0, ..., n + h_{k-1} (one admissible pattern
 * from src/common/ktuplet_pattern.c) whose base n lies in a given range.
 *
 *   Build:  make -C src/cuda kt_filter_v10 NVCC=nvcc NVCC_ARCH=sm_120
 *   Test:   src/cuda/kt_filter_v10 --test
 *   Sweep:  kt_filter_v10 --pattern KT18_P0 --bits 94 --prefix 0b1000 --sequential \
 *               --checkpoint w.ckpt -o hits.txt
 *   Hunt:   kt_filter_v10 --pattern KT18_P0 --bits-min 94 --bits-max 96 --hunt --time 3600 -o hits.txt
 *
 * The engine is the lattice sieve of the Cunningham chain engine
 * cc_cuda_v40.cu (same author, cunningham-chain-search), with the chain
 * replaced by a tuplet pattern. src/cuda/V10.md describes the design, the
 * tests and the measurements. In short:
 *
 * Tuplets. For a prime q, q divides the member n + h_i exactly when
 * n = -h_i (mod q): at most k forbidden residues per prime. The sieve asks
 * every member to be free of every prime factor q <= S (the sieve limit).
 * Every member is larger than S, so a prime k-tuplet is never removed.
 *
 * Lattice. M = 2*3*5*...*P (P <= 97, chosen from the range size). The base
 * is written n = P0 + a + Q*M with 0 <= a < M, where a has an allowed
 * residue modulo every lattice prime, P0 = floor(lo/M)*M, and Q >= 0 is the
 * position on the "line" a. The residues of a are mixed-radix digits, one
 * per lattice prime; one digit (the one with the most residues) is the
 * "inner" digit. A "group" is the set of lines that share all other digits.
 * A work unit is (group g, segment s): all lines of g, Q in segment s.
 * A sweep numbers groups in mixed radix; a hunt draws each digit at random,
 * so it needs no group numbers and accepts any number of groups. Lines are
 * enumerated on the fly: no wheel table is built, stored or uploaded.
 *
 * Sieve. For a sieve prime q (P < q <= S) and line a, n is bad (q divides a
 * member) exactly when (Qb + Q + a*M^-1) mod q falls in a set G_q of at most
 * k residues. Each line is sieved over a bit array of Q positions: small
 * primes are applied by stamping precomputed periodic masks, the remaining
 * primes only where something is still alive.
 *
 * GPU. Batches of units go to the GPU. In the sieve kernel a lane sieves
 * 256 positions of one line at a time and the lanes of a warp are
 * independent, so a warp step covers 8192 positions of one or several
 * lines and short lines cost nothing extra. Primes up to about 230 are
 * applied as periodic masks with 128-bit entries, larger ones on the list
 * of positions that are still alive; all tables of the inner loop sit in
 * the 99 KB of shared memory of an SM. Survivors get a base-2 Fermat test
 * on the first member, the ones that pass on the other k-1 members; the
 * few bases whose members all pass return to the host, which runs
 * verify_tuplet_gmp() (GMP probable-prime tests on every member) and
 * reports the tuplets as "HIT pattern=<name> base=<decimal>". A prime
 * always passes the Fermat test, so the GPU screen never drops a tuplet.
 *
 * Modes. --sequential sweeps every unit of the range in order, with
 * checkpoints, and is complete: every tuplet of the pattern whose base lies
 * in the range is reported exactly once. The run ends with one EXHAUSTED
 * line (range, lattice, sieve limit and the counts of the whole sweep,
 * earlier runs of a resumed sweep included) only when every unit was swept
 * and every write succeeded. Lanes (--prefix-lanes N --prefix-lane-id I)
 * split the units, not the range: every lane keeps the lattice of the whole
 * range and prints the same lo and hi, and the range is settled when all N
 * lanes are. --hunt samples random units from one or more bit bands until
 * --time runs out or it is stopped.
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <gmp.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <signal.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/random.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <string>
#include <vector>

extern "C" {
#include "ktuplet_pattern.h"
}
#include "kt_verify.h"

/* The engine is C with C11 atomics; these names map it onto C++. */
typedef std::atomic<bool> atomic_bool;
typedef std::atomic<int> atomic_int;
using std::atomic_fetch_add;
using std::atomic_fetch_sub;
using std::atomic_load;
using std::atomic_load_explicit;
using std::atomic_store;
using std::atomic_store_explicit;
using std::memory_order_relaxed;
#define restrict __restrict__

typedef uint8_t u8;
typedef uint32_t u32;
typedef uint64_t u64;
typedef unsigned __int128 u128;

#define V10_NAME            "kt_filter_v10"
#define V10_VERSION         "10.1"
#define CKPT_MAGIC          V10_NAME " checkpoint 2"   /* check line, output hash, counts */

#define LATTICE_PRIME_CAP   97u         /* 97# < 2^121, 101# > 2^127           */
#define MAX_LAT             25          /* number of primes <= 97              */
#define SIEVE_LIMIT_MIN     128u
#define SIEVE_LIMIT_MAX     20000u
#define SIEVE_LIMIT_DEF     4000u    /* --test only; runs choose by size and depth */
#define STAMP_LIMIT_DEF     400u     /* an upper bound: shared memory decides */
#define HOT_LIMIT_DEF       800u
#define STAMP_FLOOR_DEF     150u
#define MIN_LINE_BITS_SWEEP 10       /* lines of 1024 positions or more: four entries of a lane */
#define MIN_LINE_BITS_HUNT  14
#define STALL_TIMEOUT_DEF   600.0    /* seconds without a finished batch before the run fails */
#define SEG_WORDS_DEF       2048u
#define SEG_WORDS_MAX       2048u
#define NQ_BITS_MAX         62          /* positions per line < 2^62           */
#define BITS_MIN            20
#define BITS_MAX            256

/* ======================================================================
 * Utilities
 * ====================================================================== */

/* Ends the process at once: the console buffers, then _exit(). exit() would
 * destroy the work queue while analysis threads wait on it, which can block
 * for ever, and any thread may get here. Nothing on disk needs tidying: the
 * checkpoint and the output are consistent at every moment, so a stop here
 * is a crash that --resume recovers from. */
__attribute__((noreturn))
static void end_now(int status)
{
    alarm(20);                      /* a console that blocks must not keep the process */
    fflush(stdout);
    fflush(stderr);
    _exit(status);
}

/* Wrong arguments, or input the program refuses: exit status 2. */
__attribute__((noreturn, format(printf, 1, 2)))
static void die(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "error: ");
    vfprintf(stderr, fmt, ap);
    fprintf(stderr, "\n");
    va_end(ap);
    end_now(2);
}

/* A failure while running (GPU error, internal check, no memory): exit
 * status 4. A sweep stays as its last checkpoint left it. */
__attribute__((noreturn, format(printf, 1, 2)))
static void fail(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "\nerror: ");
    vfprintf(stderr, fmt, ap);
    fprintf(stderr, "\n");
    va_end(ap);
    end_now(4);
}

/* Allocation result that converts to any object pointer, as void * does in C. */
struct vptr {
    void *p;
    vptr(void *q) : p(q) {}
    template <class T>
    operator T *() const { return static_cast<T *>(p); }
};

static vptr xmalloc(size_t n)
{
    void *p = malloc(n ? n : 1);
    if (!p) fail("out of memory (%zu bytes)", n);
    return p;
}

static vptr xcalloc(size_t n, size_t sz)
{
    void *p = calloc(n ? n : 1, sz ? sz : 1);
    if (!p) fail("out of memory (%zu x %zu bytes)", n, sz);
    return p;
}

/* 64-byte aligned allocation (whole cache lines; friendly to wide vectors). */
static vptr xmalloc64(size_t n)
{
    size_t rounded = (n + 63) & ~(size_t)63;
    void *p = aligned_alloc(64, rounded ? rounded : 64);
    if (!p) fail("out of memory (%zu bytes)", n);
    return p;
}

/* printf into a new string. */
static char *xsprintf(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    const int n = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (n < 0) die("bad format");
    char *b = xmalloc((size_t)n + 1);
    va_start(ap, fmt);
    vsnprintf(b, (size_t)n + 1, fmt, ap);
    va_end(ap);
    return b;
}

static double now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void sleep_sec(double s)
{
    struct timespec ts;
    ts.tv_sec = (time_t)s;
    ts.tv_nsec = (long)((s - (double)ts.tv_sec) * 1e9);
    nanosleep(&ts, NULL);
}

/* --- mpz <-> unsigned __int128 (needs 64-bit limbs; checked in main) --- */

static u128 mpz_get_u128(const mpz_t z)
{
    size_t n = mpz_size(z);
    u128 lo = n > 0 ? (u128)mpz_getlimbn(z, 0) : 0;
    u128 hi = n > 1 ? (u128)mpz_getlimbn(z, 1) : 0;
    return lo | (hi << 64);
}

static void mpz_set_u128(mpz_t z, u128 v)
{
    mpz_set_ui(z, (unsigned long)(u64)(v >> 64));
    mpz_mul_2exp(z, z, 64);
    mpz_add_ui(z, z, (unsigned long)(u64)v);
}

static double mpz_log2(const mpz_t z)
{
    long e;
    double m = mpz_get_d_2exp(&e, z);
    return (double)e + log2(m);
}

static double u128_log2(u128 v)
{
    return log2((double)(u64)(v >> 64) * 18446744073709551616.0 + (double)(u64)v);
}

/* --- small modular arithmetic --- */

/* a mod q for a < 2^32, with fm = floor((2^64-1)/q) + 1 (Lemire et al.). */
static inline u32 fastmod_u32(u32 a, u64 fm, u32 q)
{
    u64 low = fm * a;
    return (u32)(((u128)low * q) >> 64);
}

static u32 invmod_u32(u32 a, u32 q)
{
    int64_t t = 0, nt = 1, r = q, nr = a % q;
    while (nr) {
        int64_t k = r / nr, tmp;
        tmp = t - k * nt; t = nt; nt = tmp;
        tmp = r - k * nr; r = nr; nr = tmp;
    }
    if (r != 1) fail("internal: %u has no inverse mod %u", a, q);
    return (u32)(t < 0 ? t + q : t);
}

static inline u32 mod_u128(u128 v, u32 q) { return (u32)(v % q); }

/* --- primes up to SIEVE_LIMIT_MAX --- */

static u32 *g_primes;
static u32 g_nprimes;

static void init_primes(void)
{
    const u32 lim = SIEVE_LIMIT_MAX + 1000;
    u8 *comp = xcalloc(lim + 1, 1);
    g_primes = xmalloc(sizeof(u32) * (lim / 2 + 16));
    g_nprimes = 0;
    for (u32 i = 2; i <= lim; i++) {
        if (comp[i]) continue;
        g_primes[g_nprimes++] = i;
        for (u64 j = (u64)i * i; j <= lim; j += i) comp[j] = 1;
    }
    free(comp);
}

/* --- random numbers: xoshiro256** seeded by splitmix64 --- */

static u64 splitmix64(u64 *x)
{
    u64 z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline u64 rotl64(u64 x, int k) { return (x << k) | (x >> (64 - k)); }

static u64 rng_next(u64 s[4])
{
    u64 r = rotl64(s[1] * 5, 7) * 9, t = s[1] << 17;
    s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
    s[2] ^= t; s[3] = rotl64(s[3], 45);
    return r;
}

static u64 rng_below(u64 s[4], u64 n) { return (u64)(((u128)rng_next(s) * n) >> 64); }
static double rng_unit(u64 s[4]) { return (double)(rng_next(s) >> 11) * 0x1.0p-53; }

/* ======================================================================
 * Tuplets
 * ====================================================================== */

/* Residues x mod q for which q divides a member x + h_i of the tuplet.
 * Sets forbidden[x] and returns how many there are. The pattern offsets are
 * even, so q = 2 excludes exactly the even bases. */
static u32 forbidden_residues(u32 q, const KTupletPattern *pat, u8 *forbidden)
{
    memset(forbidden, 0, q);
    u32 n = 0;
    for (int i = 0; i < pat->k; i++) {
        const u32 f = (q - (u32)pat->offsets[i] % q) % q;
        if (!forbidden[f]) {
            forbidden[f] = 1;
            n++;
        }
    }
    return n;
}

/* The pattern named `name`; dies when it is unknown or cannot be searched. */
static const KTupletPattern *pattern_or_die(const char *name)
{
    const KTupletPattern *pat = kt_pattern_by_name(name);
    if (!pat) die("unknown pattern '%s' (names are like KT18_P0; see src/common/ktuplet_pattern.c)", name);
    if (pat->k < 1 || pat->k > KT_MAX_K || pat->offsets[0] != 0) die("pattern %s is malformed", name);
    for (int i = 1; i < pat->k; i++)
        if (pat->offsets[i] <= pat->offsets[i - 1] || (pat->offsets[i] & 1) || pat->offsets[i] > 127)
            die("pattern %s is malformed (offsets must be even, increasing and at most 127)", name);
    int bad = 0;
    if (!kt_pattern_is_admissible(pat, (int)LATTICE_PRIME_CAP + 200, &bad))
        die("pattern %s is not admissible modulo %d", name, bad);
    return pat;
}

/* ======================================================================
 * Engine: lattice and sieve tables (read-only once built)
 * ====================================================================== */

typedef struct {
    const KTupletPattern *tup;  /* the tuplet pattern                     */
    int depth;              /* members kept free of small primes: tup->k  */
    u32 sieve_limit;
    u32 stamp_limit;

    /* lattice M = 2*3*...*lat_max */
    u32 lat_max;
    int nlat;
    u32 lat_p[MAX_LAT];
    u32 lat_cnt[MAX_LAT];
    u32 lat_res[MAX_LAT][LATTICE_PRIME_CAP];
    u128 M;
    mpz_t Mz;

    /* digits. The inner digit spans the lines of a group. Digits with more
     * than one residue ("variable") number the groups in mixed radix.
     * Digits with a single residue are folded into Dconst. D values are
     * residue * CRT basis element, reduced mod M. */
    int inner;
    u32 n_inner;
    u128 einner;            /* CRT basis element of the inner prime, mod M */
    u128 Dinner[LATTICE_PRIME_CAP];
    int nvar;
    int var_lat[MAX_LAT];
    u32 var_cnt[MAX_LAT];
    u32 var_row[MAX_LAT];
    u128 Dvar[MAX_LAT][LATTICE_PRIME_CAP];
    u128 Dconst;
    u64 ngroups;            /* groups, or 0 if more than 2^62: then only a
                             * hunt can run, drawing digits at random     */
    double lgroups;         /* log2 of the number of groups              */

    /* sieve primes lat_max < q <= sieve_limit; the first nstamp are stamped */
    u32 nsp;
    u32 nstamp;
    u32 *q;
    u64 *fm;
    u32 *inv64;             /* 64^-1 mod q (stamped primes)              */
    size_t *pat_off;        /* start of each prime's pattern in pat[]    */
    u64 *pat;               /* stamped: q keep-words; listed: bad bits   */
    /* d = (D mod q) * M^-1 mod q for every D value, per sieve prime */
    u32 *d_const;           /* [nsp]                                     */
    u32 *d_var;             /* [sum of var_cnt][nsp]                     */
    u32 *d_inner;           /* [n_inner][nsp]                            */
} engine_t;

static engine_t g_eng;

static inline u32 d_value(u128 D, u32 q, u32 minv)
{
    return (u32)((u64)mod_u128(D, q) * minv % q);
}

static void engine_free(engine_t *E)
{
    mpz_clear(E->Mz);
    free(E->q); free(E->fm); free(E->inv64); free(E->pat_off); free(E->pat);
    free(E->d_const); free(E->d_var); free(E->d_inner);
    memset(E, 0, sizeof *E);
}

static void engine_init(engine_t *E, const KTupletPattern *pat, u32 lat_max,
                        u32 sieve_limit, u32 stamp_limit)
{
    memset(E, 0, sizeof *E);
    mpz_init(E->Mz);
    E->tup = pat;
    E->depth = pat->k;
    E->lat_max = lat_max;
    E->sieve_limit = sieve_limit;
    E->stamp_limit = stamp_limit;

    u8 *forb = xmalloc(sieve_limit + 1);
    u8 *bad = xmalloc(sieve_limit + 1);

    /* 1. Lattice primes and their allowed residues. */
    E->M = 1;
    for (u32 i = 0; i < g_nprimes && g_primes[i] <= lat_max; i++) {
        u32 p = g_primes[i];
        int j = E->nlat++;
        E->lat_p[j] = p;
        forbidden_residues(p, E->tup, forb);
        u32 c = 0;
        for (u32 x = 0; x < p; x++)
            if (!forb[x]) E->lat_res[j][c++] = x;
        if (!c) die("pattern %s is not admissible modulo %u", pat->name, p);
        E->lat_cnt[j] = c;
        E->M *= p;
    }
    mpz_set_u128(E->Mz, E->M);

    /* 2. CRT digits: D[j][k] = res[j][k] * e_j mod M, with e_j = 1 mod p_j
     *    and 0 mod the other lattice primes. */
    static u128 D[MAX_LAT][LATTICE_PRIME_CAP];
    u128 Ebasis[MAX_LAT];
    mpz_t Mj, inv, ej, t, pz;
    mpz_inits(Mj, inv, ej, t, pz, NULL);
    for (int j = 0; j < E->nlat; j++) {
        mpz_set_ui(pz, E->lat_p[j]);
        mpz_divexact_ui(Mj, E->Mz, E->lat_p[j]);
        if (!mpz_invert(inv, Mj, pz)) mpz_set_ui(inv, 0);     /* p_j = M: e = 1 */
        if (E->nlat == 1) mpz_set_ui(ej, 1);
        else {
            mpz_mul(ej, Mj, inv);
            mpz_mod(ej, ej, E->Mz);
        }
        for (u32 k = 0; k < E->lat_cnt[j]; k++) {
            mpz_mul_ui(t, ej, E->lat_res[j][k]);
            mpz_mod(t, t, E->Mz);
            D[j][k] = mpz_get_u128(t);
        }
        Ebasis[j] = mpz_get_u128(ej);
    }
    mpz_clears(Mj, inv, ej, t, pz, NULL);

    /* 3. Digit roles. */
    int inner = 0;
    for (int j = 1; j < E->nlat; j++)
        if (E->lat_cnt[j] >= E->lat_cnt[inner]) inner = j;
    E->inner = inner;
    E->einner = Ebasis[inner];
    E->n_inner = E->lat_cnt[inner];
    for (u32 k = 0; k < E->n_inner; k++) E->Dinner[k] = D[inner][k];
    E->Dconst = 0;
    E->ngroups = 1;
    u32 var_rows = 0;
    for (int j = 0; j < E->nlat; j++) {
        if (j == inner) continue;
        if (E->lat_cnt[j] == 1) {
            E->Dconst += D[j][0];
            if (E->Dconst >= E->M) E->Dconst -= E->M;
            continue;
        }
        int v = E->nvar++;
        E->var_lat[v] = j;
        E->var_cnt[v] = E->lat_cnt[j];
        E->var_row[v] = var_rows;
        var_rows += E->lat_cnt[j];
        for (u32 k = 0; k < E->lat_cnt[j]; k++) E->Dvar[v][k] = D[j][k];
        E->lgroups += log2((double)E->lat_cnt[j]);
        if (E->ngroups && E->ngroups <= (UINT64_C(1) << 62) / E->lat_cnt[j])
            E->ngroups *= E->lat_cnt[j];
        else
            E->ngroups = 0;                     /* too many to number */
    }

    /* 4. Sieve primes. */
    u32 first = 0;
    while (first < g_nprimes && g_primes[first] <= lat_max) first++;
    u32 last = first;
    while (last < g_nprimes && g_primes[last] <= sieve_limit) last++;
    E->nsp = last - first;
    E->q = xmalloc(sizeof(u32) * E->nsp);
    E->fm = xmalloc(sizeof(u64) * E->nsp);
    E->inv64 = xcalloc(E->nsp, sizeof(u32));
    E->pat_off = xmalloc(sizeof(size_t) * (E->nsp + 1));
    E->nstamp = 0;
    size_t words = 0;
    for (u32 i = 0; i < E->nsp; i++) {
        u32 q = g_primes[first + i];
        E->q[i] = q;
        E->fm[i] = UINT64_MAX / q + 1;
        E->pat_off[i] = words;
        if (q <= stamp_limit) {
            E->nstamp = i + 1;
            words += q;                         /* q words: period of 64q bits */
        } else {
            words += ((q - 1) >> 6) + 2;        /* q + 64 bits and a guard word */
        }
    }
    E->pat_off[E->nsp] = words;
    E->pat = xmalloc64(sizeof(u64) * words);
    E->d_const = xmalloc(sizeof(u32) * E->nsp);
    E->d_var = xmalloc(sizeof(u32) * (size_t)(var_rows ? var_rows : 1) * E->nsp);
    E->d_inner = xmalloc(sizeof(u32) * (size_t)E->n_inner * E->nsp);

    for (u32 i = 0; i < E->nsp; i++) {
        u32 q = E->q[i];
        u32 minv = invmod_u32(mod_u128(E->M, q), q);
        forbidden_residues(q, E->tup, forb);
        /* bad[y] = 1: Q-offset residues y with (y * M) mod q forbidden,
         * i.e. y = f * M^-1 for a forbidden residue f. */
        memset(bad, 0, q);
        for (u32 f = 0; f < q; f++)
            if (forb[f]) bad[(u64)f * minv % q] = 1;
        u64 *pat = E->pat + E->pat_off[i];
        if (i < E->nstamp) {
            /* Keep-mask of the periodic pattern: word k holds positions
             * 64k .. 64k+63, bit b clear when (64k + b) mod q is bad. */
            E->inv64[i] = invmod_u32(64 % q, q);
            for (u32 k = 0; k < q; k++) pat[k] = ~UINT64_C(0);
            for (u32 y = 0; y < q; y++) {
                if (!bad[y]) continue;
                for (u64 pos = y; pos < (u64)64 * q; pos += q)
                    pat[pos >> 6] &= ~(UINT64_C(1) << (pos & 63));
            }
        } else {
            /* Bad-bit map over q + 64 positions, read as 64-bit windows. */
            u32 nw = ((q - 1) >> 6) + 2;
            memset(pat, 0, sizeof(u64) * nw);
            for (u32 y = 0; y < q; y++) {
                if (!bad[y]) continue;
                for (u64 pos = y; pos < (u64)64 * nw; pos += q)
                    pat[pos >> 6] |= UINT64_C(1) << (pos & 63);
            }
        }
        E->d_const[i] = d_value(E->Dconst, q, minv);
        for (u32 k = 0; k < E->n_inner; k++)
            E->d_inner[(size_t)k * E->nsp + i] = d_value(E->Dinner[k], q, minv);
        for (int v = 0; v < E->nvar; v++)
            for (u32 k = 0; k < E->var_cnt[v]; k++)
                E->d_var[(size_t)(E->var_row[v] + k) * E->nsp + i] =
                    d_value(E->Dvar[v][k], q, minv);
    }
    free(forb);
    free(bad);
}

/* The digits of group number g: mixed radix, first variable digit lowest. */
static void group_digits(const engine_t *E, u64 g, u32 *dig)
{
    for (int v = 0; v < E->nvar; v++) {
        dig[v] = (u32)(g % E->var_cnt[v]);
        g /= E->var_cnt[v];
    }
}

/* The digits of a group drawn uniformly at random. A hunt draws groups this
 * way, so it needs no group numbers and works with any number of groups. */
static void random_digits(const engine_t *E, u64 rng[4], u32 *dig)
{
    for (int v = 0; v < E->nvar; v++) dig[v] = (u32)rng_below(rng, E->var_cnt[v]);
}

/* Start of line k of the group with digits dig. */
static u128 engine_line(const engine_t *E, const u32 *dig, u32 k)
{
    u128 a = E->Dconst;
    for (int v = 0; v < E->nvar; v++) {
        a += E->Dvar[v][dig[v]];
        if (a >= E->M) a -= E->M;
    }
    a += E->Dinner[k];
    if (a >= E->M) a -= E->M;
    return a;
}

/* ======================================================================
 * Ranges
 * ====================================================================== */

typedef struct {
    int bits;
    mpz_t lo, hi;           /* inclusive                                  */
    mpz_t P0;               /* floor(lo / M) * M                          */
    u128 rem;               /* lo - P0                (< M)               */
    u128 hrem;              /* hi mod M               (< M)               */
    u64 nq;                 /* positions of a full line: Hb - Qb + 1      */
    u64 segq;               /* positions per segment (multiple of 64)     */
    u64 nseg;
    u64 nunits;             /* ngroups * nseg, or 0 if >= 2^62 (hunt only) */
    u32 *qb_mod;            /* floor(lo / M) mod q, per sieve prime       */
    u32 *segq_mod;          /* segq mod q, per sieve prime                */
    double pick;            /* hunt: cumulative probability               */
} range_t;

static void range_free(range_t *R)
{
    mpz_clears(R->lo, R->hi, R->P0, NULL);
    free(R->qb_mod);
    free(R->segq_mod);
}

/* Prepares a range for the current engine. Returns NULL or an error text. */
static const char *range_init(range_t *R, const engine_t *E, int bits,
                              const mpz_t lo, const mpz_t hi, u32 seg_words)
{
    static char err[256];
    memset(R, 0, sizeof *R);
    mpz_inits(R->lo, R->hi, R->P0, NULL);
    mpz_set(R->lo, lo);
    mpz_set(R->hi, hi);
    R->bits = bits;
    if (mpz_cmp_ui(lo, E->sieve_limit) <= 0) {
        snprintf(err, sizeof err, "range start must exceed the sieve limit %u", E->sieve_limit);
        return err;
    }
    mpz_t Qb, Hb, t;
    mpz_inits(Qb, Hb, t, NULL);
    mpz_fdiv_qr(Qb, t, lo, E->Mz);
    R->rem = mpz_get_u128(t);
    mpz_fdiv_qr(Hb, t, hi, E->Mz);
    R->hrem = mpz_get_u128(t);
    mpz_sub(t, Hb, Qb);
    mpz_add_ui(t, t, 1);
    if (mpz_sizeinbase(t, 2) > NQ_BITS_MAX) {
        mpz_clears(Qb, Hb, t, NULL);
        snprintf(err, sizeof err, "range too large for the lattice (more than 2^%d positions per line); "
                 "narrow it with --prefix", NQ_BITS_MAX);
        return err;
    }
    R->nq = mpz_get_ui(t);
    mpz_mul(R->P0, Qb, E->Mz);

    u64 segmax = (u64)64 * seg_words;
    u64 nseg = (R->nq + segmax - 1) / segmax;
    u64 segq = (R->nq + nseg - 1) / nseg;
    segq = (segq + 63) & ~(u64)63;
    R->segq = segq;
    R->nseg = (R->nq + segq - 1) / segq;
    u128 units = (u128)E->ngroups * R->nseg;
    R->nunits = units < ((u128)1 << 62) ? (u64)units : 0;     /* 0: too many to number */
    R->qb_mod = xmalloc(sizeof(u32) * (E->nsp ? E->nsp : 1));
    R->segq_mod = xmalloc(sizeof(u32) * (E->nsp ? E->nsp : 1));
    for (u32 i = 0; i < E->nsp; i++) {
        R->qb_mod[i] = (u32)mpz_fdiv_ui(Qb, E->q[i]);
        R->segq_mod[i] = (u32)(segq % E->q[i]);
    }
    mpz_clears(Qb, Hb, t, NULL);
    return NULL;
}

/* Range of a band and an optional prefix "0b1...", as in the v34 engine:
 * [prefix * 2^(bits-pb), (prefix+1) * 2^(bits-pb) - 1] within the band. */
static const char *band_bounds(int bits, const char *prefix, mpz_t lo, mpz_t hi, int *pbits)
{
    static char err[256];
    mpz_t bmin, bmax;
    mpz_inits(bmin, bmax, NULL);
    mpz_setbit(bmin, (mp_bitcnt_t)(bits - 1));
    mpz_set_ui(bmax, 0);
    mpz_setbit(bmax, (mp_bitcnt_t)bits);
    mpz_sub_ui(bmax, bmax, 1);
    *pbits = 0;
    if (!prefix) {
        mpz_set(lo, bmin);
        mpz_set(hi, bmax);
    } else {
        if (strncmp(prefix, "0b", 2) != 0 || prefix[2] != '1') {
            mpz_clears(bmin, bmax, NULL);
            snprintf(err, sizeof err, "--prefix must look like 0b1... (binary, leading 1)");
            return err;
        }
        mpz_t v;
        mpz_init(v);
        int n = 0;
        for (const char *c = prefix + 2; *c; c++) {
            if (*c != '0' && *c != '1') {
                mpz_clears(v, bmin, bmax, NULL);
                snprintf(err, sizeof err, "--prefix has a non-binary digit");
                return err;
            }
            mpz_mul_2exp(v, v, 1);
            if (*c == '1') mpz_add_ui(v, v, 1);
            n++;
        }
        if (n > bits) {
            mpz_clears(v, bmin, bmax, NULL);
            snprintf(err, sizeof err, "--prefix has %d bits, more than --bits %d", n, bits);
            return err;
        }
        mpz_mul_2exp(lo, v, (mp_bitcnt_t)(bits - n));
        mpz_add_ui(v, v, 1);
        mpz_mul_2exp(hi, v, (mp_bitcnt_t)(bits - n));
        mpz_sub_ui(hi, hi, 1);
        if (mpz_cmp(lo, bmin) < 0) mpz_set(lo, bmin);
        if (mpz_cmp(hi, bmax) > 0) mpz_set(hi, bmax);
        mpz_clear(v);
        *pbits = n;
    }
    mpz_clears(bmin, bmax, NULL);
    return NULL;
}

/*
 * Chooses the lattice M = P#. P is valid when the largest range has at most
 * 2^62 positions per line and, for a sweep, the work units (groups times
 * segments) can be numbered in 62 bits; a hunt numbers nothing. Among valid
 * P <= cap the largest one whose lines keep at least 2^min_line_bits
 * positions in the smallest range is taken; if none keeps that, the smallest
 * valid P (the longest lines). Returns 0 when no P is valid.
 *
 * A larger P removes more positions (only the admissible residues of P stay)
 * but makes the lines shorter. A lane sieves 256 positions at a time, and a
 * unit has a fixed setup (the offset of every sieve prime); measured on an
 * RTX 5090, lines of about 1250 positions still gained from the larger
 * lattice and lines of about 600 lost (default 2^10 for sweeps).
 */
static u32 choose_lattice(const mpz_t span_min, const mpz_t span_max, u32 cap, double min_line_bits,
                          const KTupletPattern *pat, u32 seg_words, bool sweep)
{
    u32 best = 0, smallest_valid = 0;
    double lmin = mpz_log2(span_min);
    double llines = 0, linner = 0;      /* log2 of all lines, and of the largest digit */
    u8 forb[LATTICE_PRIME_CAP + 1];
    mpz_t M, nq;
    mpz_inits(M, nq, NULL);
    mpz_set_ui(M, 1);
    for (u32 i = 0; i < g_nprimes && g_primes[i] <= cap; i++) {
        u32 p = g_primes[i];
        mpz_mul_ui(M, M, p);
        double lc = log2((double)(p - forbidden_residues(p, pat, forb)));
        llines += lc;
        if (lc > linner) linner = lc;
        mpz_fdiv_q(nq, span_max, M);
        mpz_add_ui(nq, nq, 2);
        if (mpz_sizeinbase(nq, 2) > NQ_BITS_MAX) continue;
        double lgroups = llines - linner;
        double lseg = mpz_log2(nq) - log2(64.0 * seg_words);
        if (lseg < 0) lseg = 0;
        if (sweep && lgroups + lseg > 61) continue;    /* a sweep numbers its units */
        if (!smallest_valid) smallest_valid = p;
        if (lmin - mpz_log2(M) >= min_line_bits) best = p;
    }
    mpz_clears(M, nq, NULL);
    return best ? best : smallest_valid;
}

/* ======================================================================
 * Run configuration and shared state
 * ====================================================================== */

typedef struct {
    const char *pattern;            /* --pattern name                       */
    const KTupletPattern *pat;
    int bits, bits_min, bits_max;
    const char *prefix;
    const char *lo_str, *hi_str;    /* --lo/--hi: bases lo <= n < hi         */
    u32 lanes, lane;                /* sweep: this run takes lane `lane` of `lanes` */
    int threads;
    bool sequential;
    const char *checkpoint;
    bool resume;
    double ckpt_interval;
    const char *output;
    bool quiet;
    double report;
    bool sieve_only;
    u32 sieve_limit, stamp_limit, seg_words, lattice_cap;
    int fmt128, fmt64;              /* stamped primes with 128/64-bit pattern entries; -1: planned */
    u32 hot_limit;                  /* listed primes up to here keep their tables in shared memory */
    u32 stamp_floor;                /* when memory is short, hot primes yield before stamps below this */
    u32 batch_units;                /* at most this many units per batch (0: no limit); for tests */
    double stall_timeout;           /* seconds without progress before the run fails (0: never) */
    int fault_kind;                 /* --test-fault: 1 die, 2 stall, after fault_after batches */
    u32 fault_after;
    double min_line_bits;
    double time_limit;
    u64 seed;
    bool seed_set;
    bool uniform_bands;
} config_t;

static config_t C;
static range_t *g_ranges;
static int g_nranges;

static atomic_bool g_stop;
static volatile sig_atomic_t g_signal;
static std::atomic<u64> g_next_unit;
/* A sweep runs the units [g_first_unit, g_total_units): all units of the
 * range, or the share of one lane. g_resume_from is where this run starts. */
static u64 g_first_unit, g_total_units, g_resume_from;

/* Whole-sweep counts. An entry holds the counts of all units of this sweep
 * below unit `end`, earlier runs included; the GPU driver adds one when a
 * batch is finished. A checkpoint records the entry of its next_unit, so a
 * sweep that was stopped and resumed still ends with the counts of the whole
 * sweep. */
typedef struct {
    u64 end;
    u128 pos;                   /* a lane of a 95-bit band has more than 2^64 positions */
    u64 surv, prp, cand, hits;
} tally_t;
static std::deque<tally_t> g_tally;         /* by increasing end */
static std::mutex g_tally_m;
static tally_t g_tally_base;                /* a resume: the checkpoint's counts */

static void tally_reset(const tally_t &t)
{
    std::lock_guard<std::mutex> l(g_tally_m);
    g_tally.clear();
    g_tally.push_back(t);
}

/* The units up to `end` are finished: adds the counts of the last batch. */
static void tally_add(u64 end, u64 pos, u64 surv, u64 prp, u64 cand, u64 hits)
{
    std::lock_guard<std::mutex> l(g_tally_m);
    tally_t t = g_tally.back();
    t.end = end;
    t.pos += pos;
    t.surv += surv;
    t.prp += prp;
    t.cand += cand;
    t.hits += hits;
    g_tally.push_back(t);
}

/* The counts at the last batch end that is not above lw (lw is one). */
static tally_t tally_at(u64 lw)
{
    std::lock_guard<std::mutex> l(g_tally_m);
    while (g_tally.size() > 1 && g_tally[1].end <= lw) g_tally.pop_front();
    return g_tally.front();
}
static atomic_int g_running;
/* Counts finished batches and analysed candidate blocks: the monitor ends
 * the run when it stands still for --stall-timeout seconds. */
static std::atomic<u64> g_progress;

static pthread_mutex_t g_out_lock = PTHREAD_MUTEX_INITIALIZER;
static FILE *g_out;
static u64 g_found_total;
static atomic_bool g_io_failed;         /* an output or checkpoint write failed */
static char *g_out_path;                /* absolute path of a regular -o file   */
static char *g_head;                    /* output header up to " started="      */
static bool g_out_regular;              /* the output is a regular file         */
static u64 g_out_size, g_out_hash;      /* bytes in it, and their FNV-1a hash   */
static u64 g_saved;                     /* find records written to it           */

/* Sweep finds wait here until every unit before theirs is finished: the file
 * gets them in unit order, so a checkpoint can record how much of the file
 * belongs to the finished units. */
typedef struct { u64 unit, seq; char *line; } pending_t;
static pending_t *g_pend;
static size_t g_npend, g_cap_pend;
static u64 g_pend_seq;

/* --test collects reports in memory instead of printing them. */
static bool g_collect;
static std::vector<std::string> g_finds;    /* tuplet bases, decimal */

/* ======================================================================
 * Workers
 * ====================================================================== */

typedef struct {
    int id;
    pthread_t thread;
    u64 *alive;             /* bit per Q position of the current segment */
    u32 *list;              /* indices of non-zero alive words           */
    u32 *cpref;             /* group offsets  a_prefix * M^-1 mod q      */
    u32 *qs;                /* segment offsets (Qb + s*segq) mod q       */
    u32 *c0, *c1;           /* unit offsets, and the same minus 1        */
    bool have_group;
    u64 group;
    u128 a_prefix;
    const range_t *qs_range;
    u64 qs_seg;
    bool have_qs;
    u64 rng[4];
    mpz_t p, r, t;
    u64 units, survivors, prps, cands;                      /* own counters   */
    u128 qpoints;                                           /* positions: exact, read after the run */
    std::atomic<u64> pub_units, pub_survivors, pub_prps, pub_cands;
    std::atomic<double> pub_qpoints;                        /* for rates while it runs */
    std::atomic<u64> inflight;   /* sweep: lowest unit this thread may not have finished */
    u64 unit;               /* sweep: the unit whose candidates it analyses */
} worker_t;

static worker_t *g_workers;
static int g_nworkers;

static void worker_init(worker_t *w, int id)
{
    memset(w, 0, sizeof *w);
    w->id = id;
    u32 n = g_eng.nsp ? g_eng.nsp : 1;
    w->alive = xmalloc64(sizeof(u64) * C.seg_words);
    w->list = xmalloc64(sizeof(u32) * C.seg_words);
    w->cpref = xmalloc64(sizeof(u32) * n);
    w->qs = xmalloc64(sizeof(u32) * n);
    w->c0 = xmalloc64(sizeof(u32) * n);
    w->c1 = xmalloc64(sizeof(u32) * n);
    mpz_inits(w->p, w->r, w->t, NULL);
    u64 x = C.seed + 0x632be59bd9b4e019ULL * (u64)(id + 1);
    for (int i = 0; i < 4; i++) w->rng[i] = splitmix64(&x);
    atomic_store(&w->inflight, UINT64_MAX);
}

static void worker_free(worker_t *w)
{
    free(w->alive); free(w->list); free(w->cpref); free(w->qs); free(w->c0); free(w->c1);
    mpz_clears(w->p, w->r, w->t, NULL);
}

static void worker_publish(worker_t *w)
{
    atomic_store_explicit(&w->pub_units, w->units, memory_order_relaxed);
    w->pub_qpoints.store((double)w->qpoints, std::memory_order_relaxed);
    atomic_store_explicit(&w->pub_survivors, w->survivors, memory_order_relaxed);
    atomic_store_explicit(&w->pub_prps, w->prps, memory_order_relaxed);
    atomic_store_explicit(&w->pub_cands, w->cands, memory_order_relaxed);
}

/* --- output file --- */

#define FNV_INIT 0xcbf29ce484222325ULL

/* FNV-1a, 64 bits: it detects a changed or damaged part of a file. */
static u64 fnv1a(u64 h, const void *data, size_t n)
{
    const unsigned char *b = (const unsigned char *)data;
    for (size_t i = 0; i < n; i++) {
        h ^= b[i];
        h *= 0x100000001b3ULL;
    }
    return h;
}

/* Records the first failed output or checkpoint write, prints msg and stops
 * the search. */
static void io_stop(const char *msg)
{
    if (!atomic_exchange(&g_io_failed, true)) fprintf(stderr, "\nERROR: %s\n", msg);
    atomic_store(&g_stop, true);
}

static void io_fail(const char *what, const char *path)
{
    const int e = errno;
    char *m = xsprintf("%s %s: %s; stopping, the checkpoint is not advanced", what, path, strerror(e));
    io_stop(m);
    free(m);
}

/* As io_fail(), for a failure that errno does not describe. */
static void io_fail_text(const char *msg)
{
    char *m = xsprintf("%s; stopping, the checkpoint is not advanced", msg);
    io_stop(m);
    free(m);
}

/* The output helpers run under g_out_lock (or before the workers start).
 * out_puts keeps the size and the hash of the file up to date. */
static void out_puts(const char *str)
{
    if (atomic_load(&g_io_failed)) return;
    const size_t n = strlen(str);
    if (fputs(str, g_out) == EOF) {
        io_fail("cannot write", C.output);
        return;
    }
    g_out_size += n;
    g_out_hash = fnv1a(g_out_hash, str, n);
}

static void out_flush(void)
{
    if (!atomic_load(&g_io_failed) && fflush(g_out) != 0) io_fail("cannot write", C.output);
}

/* Flushes the output to the disk. Every error counts for a regular file;
 * devices and pipes that cannot sync pass. */
static bool out_sync(void)
{
    out_flush();
    if (!atomic_load(&g_io_failed) && fsync(fileno(g_out)) != 0
        && (g_out_regular || (errno != EINVAL && errno != ENOTSUP && errno != EROFS)))
        io_fail("cannot sync", C.output);
    return !atomic_load(&g_io_failed);
}

/* This run's positions, exactly. Only when the workers have stopped. */
static u128 run_positions(void)
{
    u128 n = 0;
    for (int i = 0; i < g_nworkers; i++) n += g_workers[i].qpoints;
    return n;
}

/* v in decimal; buf holds 40 bytes. */
static const char *u128_dec(u128 v, char *buf)
{
    char *p = buf + 39;
    *p = 0;
    do {
        *--p = (char)('0' + (int)(v % 10));
        v /= 10;
    } while (v);
    return p;
}

/* Sweep order: by unit, and inside a unit by base (the lines differ only in
 * the decimal base, so shorter is smaller). The file of a sweep is then the
 * same bytes however the units were batched or the run was interrupted. */
static int pending_cmp(const void *x, const void *y)
{
    const pending_t *a = (const pending_t *)x, *b = (const pending_t *)y;
    if (a->unit != b->unit) return a->unit < b->unit ? -1 : 1;
    const size_t la = strlen(a->line), lb = strlen(b->line);
    if (la != lb) return la < lb ? -1 : 1;
    const int c = strcmp(a->line, b->line);
    if (c) return c;
    return a->seq < b->seq ? -1 : a->seq > b->seq;
}

/* Writes the waiting finds of every unit below lw, in unit order. */
static void commit_finds(u64 lw)
{
    pthread_mutex_lock(&g_out_lock);
    size_t k = 0;
    for (size_t i = 0; i < g_npend; i++)
        if (g_pend[i].unit < lw) {
            const pending_t t = g_pend[k];
            g_pend[k++] = g_pend[i];
            g_pend[i] = t;
        }
    if (k) {
        qsort(g_pend, k, sizeof *g_pend, pending_cmp);
        for (size_t i = 0; i < k; i++) {
            out_puts(g_pend[i].line);
            g_saved += !atomic_load(&g_io_failed);
            free(g_pend[i].line);
        }
        memmove(g_pend, g_pend + k, (g_npend - k) * sizeof *g_pend);
        g_npend -= k;
        out_flush();
    }
    pthread_mutex_unlock(&g_out_lock);
}

/* Drops the finds of unfinished units: a resumed sweep does them again. */
static void drop_pending(void)
{
    for (size_t i = 0; i < g_npend; i++) free(g_pend[i].line);
    free(g_pend);
    g_pend = NULL;
    g_npend = g_cap_pend = 0;
}

/* --- reporting --- */

/* Reports the tuplet whose base is w->p. A sweep's file line waits in the
 * pending list until every earlier unit is finished. */
static void report_hit(worker_t *w)
{
    char *dec = mpz_get_str(NULL, 10, w->p);
    pthread_mutex_lock(&g_out_lock);
    g_found_total++;
    if (g_collect) {
        g_finds.push_back(dec);
    } else {
        if (g_out) {
            char *line = xsprintf("HIT pattern=%s base=%s\n", g_eng.tup->name, dec);
            if (C.sequential) {             /* commit_finds() writes it */
                if (g_npend == g_cap_pend) {
                    g_cap_pend = g_cap_pend ? 2 * g_cap_pend : 256;
                    g_pend = (pending_t *)realloc(g_pend, sizeof(pending_t) * g_cap_pend);
                    if (!g_pend) fail("out of memory");
                }
                pending_t *e = &g_pend[g_npend++];
                e->unit = w->unit;
                e->seq = g_pend_seq++;
                e->line = line;
            } else {
                out_puts(line);
                out_flush();
                g_saved += !atomic_load(&g_io_failed);
                free(line);
            }
        }
        /* stdout may be the only record of the finds (a log, a pipe to a
         * coordinator): a failed write ends the run without a certificate. */
        if (printf("HIT pattern=%s base=%s\n", g_eng.tup->name, dec) < 0 || fflush(stdout) != 0)
            io_fail_text("cannot write a find to stdout");
    }
    pthread_mutex_unlock(&g_out_lock);
    free(dec);
}

/*
 * The exact check of a candidate base (in w->p) that the GPU passed on:
 * GMP probable-prime tests on every member. Every base belongs to exactly
 * one line and one position, so a sweep sees and reports each tuplet once.
 */
static bool analyze_candidate(worker_t *w, const range_t *R)
{
    if (mpz_cmp(w->p, R->lo) < 0 || mpz_cmp(w->p, R->hi) > 0)
        fail("internal error: a candidate lies outside its range");
    if (!verify_tuplet_gmp(w->p, g_eng.tup, w->t)) return false;
    report_hit(w);
    return true;
}

/* --- sieve of one line over one segment --- */

static inline void and_run(u64 *restrict dst, const u64 *restrict src, u32 n)
{
    for (u32 i = 0; i < n; i++) dst[i] &= src[i];
}

static inline void copy_run(u64 *restrict dst, const u64 *restrict src, u32 n)
{
    for (u32 i = 0; i < n; i++) dst[i] = src[i];
}

/*
 * Sieves positions [lo_i, hi_i) of the current segment for one line.
 * base[i] + dl[i] (mod q) is the line's offset for sieve prime i: position
 * x is bad when (offset + x) mod q is a bad residue. Leaves the surviving
 * bits in w->alive and the non-zero word indices in w->list; returns their
 * number.
 */
static u32 sieve_line(worker_t *w, const u32 *base, const u32 *dl, u32 lo_i, u32 hi_i)
{
    const engine_t *E = &g_eng;
    u64 *alive = w->alive;
    u32 *list = w->list;
    const u32 nw = (hi_i + 63) >> 6;

    /* Phase 1: stamp periodic keep-masks. Word j of the line uses pattern
     * word (k0 + j) mod q with k0 = offset * 64^-1 mod q. */
    if (E->nstamp == 0) {
        for (u32 j = 0; j < nw; j++) alive[j] = ~UINT64_C(0);
    }
    for (u32 i = 0; i < E->nstamp; i++) {
        const u32 q = E->q[i];
        u32 off = base[i] + dl[i];
        if (off >= q) off -= q;
        u32 k = q < 65536 ? fastmod_u32(off * E->inv64[i], E->fm[i], q)
                          : (u32)((u64)off * E->inv64[i] % q);
        const u64 *pat = E->pat + E->pat_off[i];
        for (u32 j = 0; j < nw;) {
            u32 run = q - k;
            if (run > nw - j) run = nw - j;
            if (i == 0) copy_run(alive + j, pat + k, run);
            else and_run(alive + j, pat + k, run);
            j += run;
            k = 0;
        }
    }
    /* Clip to [lo_i, hi_i). */
    for (u32 j = 0; j < (lo_i >> 6); j++) alive[j] = 0;
    if (lo_i & 63) alive[lo_i >> 6] &= ~UINT64_C(0) << (lo_i & 63);
    if (hi_i & 63) alive[nw - 1] &= (UINT64_C(1) << (hi_i & 63)) - 1;

    u32 n = 0;
    for (u32 j = lo_i >> 6; j < nw; j++) {
        list[n] = j;
        n += alive[j] != 0;
    }

    /* Phase 2: remaining primes walk the list of non-zero words. */
    for (u32 i = E->nstamp; i < E->nsp && n; i++) {
        const u32 q = E->q[i];
        const u64 fm = E->fm[i];
        u32 off = base[i] + dl[i];
        if (off >= q) off -= q;
        const u64 *bad = E->pat + E->pat_off[i];
        u32 m = 0;
        for (u32 x = 0; x < n; x++) {
            u32 j = list[x];
            u32 r = fastmod_u32(off + (j << 6), fm, q);
            u32 wi = r >> 6, sh = r & 63;
            u64 win = (bad[wi] >> sh) | ((bad[wi + 1] << 1) << (63 - sh));
            u64 v = alive[j] & ~win;
            alive[j] = v;
            list[m] = j;
            m += v != 0;
        }
        n = m;
    }
    return n;
}

static void group_offsets(worker_t *w, const u32 *dig)
{
    const engine_t *E = &g_eng;
    u32 rows[MAX_LAT];
    u128 a = E->Dconst;
    u32 wraps = 0;
    for (int v = 0; v < E->nvar; v++) {
        u32 d = dig[v];
        a += E->Dvar[v][d];
        if (a >= E->M) {
            a -= E->M;
            wraps++;
        }
        rows[v] = E->var_row[v] + d;
    }
    w->a_prefix = a;
    /* cpref = d_const + sum of d_var rows - wraps (mod q), since
     * a_prefix = Dconst + sum D - wraps*M and M * M^-1 = 1 (mod q). */
    const u32 n = E->nsp;
    const u32 *restrict q = E->q;
    u32 *restrict acc = w->cpref;
    const u32 *restrict dc = E->d_const;
    for (u32 i = 0; i < n; i++) {
        u32 y = dc[i] + q[i] - wraps;           /* wraps < q: lattice has fewer primes than q */
        acc[i] = y >= q[i] ? y - q[i] : y;
    }
    for (int v = 0; v < E->nvar; v++) {
        const u32 *restrict row = E->d_var + (size_t)rows[v] * n;
        for (u32 i = 0; i < n; i++) {
            u32 y = acc[i] + row[i];
            acc[i] = y >= q[i] ? y - q[i] : y;
        }
    }
}

static void segment_offsets(worker_t *w, const range_t *R, u64 s)
{
    const engine_t *E = &g_eng;
    const u32 n = E->nsp;
    const u32 *q = E->q;
    if (w->have_qs && w->qs_range == R && w->qs_seg == s) return;
    if (s == 0) {
        memcpy(w->qs, R->qb_mod, sizeof(u32) * n);
    } else if (w->have_qs && w->qs_range == R && w->qs_seg + 1 == s) {
        for (u32 i = 0; i < n; i++) {
            u32 y = w->qs[i] + R->segq_mod[i];
            w->qs[i] = y >= q[i] ? y - q[i] : y;
        }
    } else {
        u64 off = s * R->segq;
        for (u32 i = 0; i < n; i++)
            w->qs[i] = (u32)((R->qb_mod[i] + off % q[i]) % q[i]);
    }
    w->have_qs = true;
    w->qs_range = R;
    w->qs_seg = s;
}

/* Makes group number g the worker's current group. */
static void set_group(worker_t *w, u64 g)
{
    if (w->have_group && w->group == g) return;
    u32 dig[MAX_LAT];
    group_digits(&g_eng, g, dig);
    group_offsets(w, dig);
    w->have_group = true;
    w->group = g;
}

/* --- sweep --- */

/* Every unit below the returned index is finished. */
static u64 sweep_low_water(void)
{
    u64 lw = atomic_load(&g_next_unit);
    for (int i = 0; i < g_nworkers; i++) {
        u64 f = atomic_load(&g_workers[i].inflight);
        if (f < lw) lw = f;
    }
    return lw < g_total_units ? lw : g_total_units;
}

/* --- hunt --- */

static const range_t *pick_range(worker_t *w)
{
    if (g_nranges == 1) return &g_ranges[0];
    double x = rng_unit(w->rng);
    for (int i = 0; i < g_nranges - 1; i++)
        if (x < g_ranges[i].pick) return &g_ranges[i];
    return &g_ranges[g_nranges - 1];
}

/* ======================================================================
 * Checkpoints (sweep)
 * ====================================================================== */

/* Unsigned decimal digits: no sign, spaces or leading zeros ("0" is fine). */
static bool parse_u64_dec(const char *str, u64 *out)
{
    if (!*str || (str[0] == '0' && str[1])) return false;
    u64 v = 0;
    for (; *str; str++) {
        if (*str < '0' || *str > '9') return false;
        const u64 d = (u64)(*str - '0');
        if (v > (UINT64_MAX - d) / 10) return false;
        v = v * 10 + d;
    }
    *out = v;
    return true;
}

/* The directory part of path ("." when there is none). */
static char *dir_of(const char *path)
{
    const char *slash = strrchr(path, '/');
    if (!slash) return xsprintf(".");
    return slash == path ? xsprintf("/") : xsprintf("%.*s", (int)(slash - path), path);
}

/* The absolute path of p, also when p does not exist yet (its directory
 * must); NULL when the directory does not exist. */
static char *canonical_path(const char *p)
{
    char *r = realpath(p, NULL);
    if (r) return r;
    char *dir = dir_of(p);
    char *rd = realpath(dir, NULL);
    free(dir);
    if (!rd) return NULL;
    const char *slash = strrchr(p, '/');
    char *out = xsprintf("%s/%s", strcmp(rd, "/") ? rd : "", slash ? slash + 1 : p);
    free(rd);
    return out;
}

/* Syncs the directory that holds path, so that a new or renamed entry in it
 * is durable. File systems that cannot sync a directory (EINVAL) pass. */
static bool sync_dir_of(const char *path)
{
    char *dir = dir_of(path);
    const int fd = open(dir, O_RDONLY);
    bool ok = fd >= 0;
    if (ok) {
        ok = fsync(fd) == 0 || errno == EINVAL || errno == ENOTSUP;
        close(fd);
    }
    if (!ok) {
        const int e = errno;
        char *m = xsprintf("cannot sync the directory %s: %s; stopping. A file just created or renamed there "
                           "may not survive a power loss; the checkpoint and the output agree either way",
                           dir, strerror(e));
        io_stop(m);
        free(m);
    }
    free(dir);
    return ok;
}

/* The FNV-1a hash of the first n bytes of the open file fd. */
static u64 hash_prefix(int fd, u64 n, const char *name)
{
    static char buf[1 << 16];
    u64 h = FNV_INIT, at = 0;
    while (at < n) {
        const size_t want = n - at < sizeof buf ? (size_t)(n - at) : sizeof buf;
        const ssize_t got = pread(fd, buf, want, (off_t)at);
        if (got <= 0) die("cannot read %s: %s", name, got < 0 ? strerror(errno) : "it is shorter than expected");
        h = fnv1a(h, buf, (size_t)got);
        at += (u64)got;
    }
    return h;
}

static char *checkpoint_params(void)
{
    const range_t *R = &g_ranges[0];
    char *lo = mpz_get_str(NULL, 16, R->lo), *hi = mpz_get_str(NULL, 16, R->hi);
    size_t n = strlen(lo) + strlen(hi) + 256;
    char *s = xmalloc(n);
    /* The sieve limit belongs to the identity: the counts of a sweep are
     * those of one limit. */
    snprintf(s, n, "pattern=%s lo=0x%s hi=0x%s lattice=%u sieve=%u segq=%" PRIu64
             " nseg=%" PRIu64 " groups=%" PRIu64 " lane=%u/%u first=%" PRIu64 " units=%" PRIu64,
             g_eng.tup->name, lo, hi, g_eng.lat_max, g_eng.sieve_limit, R->segq, R->nseg,
             g_eng.ngroups, C.lane, C.lanes, g_first_unit, g_total_units);
    free(lo);
    free(hi);
    return s;
}

/* Writes the checkpoint to a new temporary file in its directory and renames
 * it into place. Its last line is a hash of all the others. Returns false
 * (after a message) when that fails. */
static bool write_checkpoint(const tally_t &t, u64 out_bytes, u64 out_hash)
{
    char *params = checkpoint_params();
    char dec[40];
    char *body = xsprintf("%s\nparams %s\nnext_unit %" PRIu64 "\ntotal_units %" PRIu64 "\npositions %s"
                          "\nsurvivors %" PRIu64 "\nprp %" PRIu64 "\ncandidates %" PRIu64 "\nhits %" PRIu64
                          "\noutput %s\noutput_bytes %" PRIu64 "\noutput_hash %016" PRIx64 "\n",
                          CKPT_MAGIC, params, t.end, g_total_units, u128_dec(t.pos, dec), t.surv, t.prp, t.cand,
                          t.hits, g_out_path, out_bytes, out_hash);
    free(params);
    char *tmp = xsprintf("%s.XXXXXX", C.checkpoint);
    const int fd = mkstemp(tmp);
    FILE *f = fd >= 0 ? fdopen(fd, "w") : NULL;
    if (!f) {
        io_fail("cannot create a temporary checkpoint", tmp);
        if (fd >= 0) {
            close(fd);
            unlink(tmp);
        }
        free(tmp);
        free(body);
        return false;
    }
    fprintf(f, "%scheck %016" PRIx64 "\n", body, fnv1a(FNV_INIT, body, strlen(body)));
    free(body);
    bool ok = !ferror(f) && fflush(f) == 0 && fsync(fd) == 0;
    ok = fclose(f) == 0 && ok;
    if (ok) ok = rename(tmp, C.checkpoint) == 0;
    if (ok) {
        ok = sync_dir_of(C.checkpoint);
    } else {
        io_fail("cannot write checkpoint", C.checkpoint);
        unlink(tmp);
    }
    free(tmp);
    return ok;
}

/* Makes the finds of all units below t.end durable (commit_finds() has
 * written them), then records that unit, the counts up to it, the size of
 * the output and its hash. */
static bool save_progress(const tally_t &t)
{
    pthread_mutex_lock(&g_out_lock);
    bool ok = out_sync();
    struct stat st;
    if (ok && (fstat(fileno(g_out), &st) != 0 || (u64)st.st_size != g_out_size)) {
        io_fail_text("the output file was changed by another program");
        ok = false;
    }
    const u64 bytes = g_out_size, hash = g_out_hash;
    pthread_mutex_unlock(&g_out_lock);
    return ok && write_checkpoint(t, bytes, hash);
}

/* The monitor's sweep work at every tick: writes the finds of finished units
 * and saves a checkpoint when one is due. */
static void sweep_tick(double t, double *last_ckpt)
{
    const tally_t done = tally_at(sweep_low_water());
    commit_finds(done.end);
    if (C.checkpoint && !atomic_load(&g_io_failed) && t - *last_ckpt >= C.ckpt_interval) {
        save_progress(done);
        *last_ckpt = t;
    }
}

typedef struct {
    u64 next, total, out_bytes, out_hash;
    u128 pos;                               /* counts of the units below next */
    u64 surv, prp, cand, hits;
    char *out_path;
} ckpt_t;

/* Decimal digits without a leading zero, below 2^128. */
static bool parse_u128_dec(const char *str, u128 *out)
{
    if (!*str || (str[0] == '0' && str[1])) return false;
    const u128 max = ~(u128)0;
    u128 v = 0;
    for (; *str; str++) {
        if (*str < '0' || *str > '9') return false;
        const u128 d = (u128)(*str - '0');
        if (v > (max - d) / 10) return false;
        v = v * 10 + d;
    }
    *out = v;
    return true;
}

/* Exactly 16 lower-case hex digits. */
static bool parse_hex64(const char *str, u64 *out)
{
    u64 v = 0;
    int n = 0;
    for (; *str; str++, n++) {
        const char c = *str;
        if (n == 16 || !((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
        v = v << 4 | (u64)(c <= '9' ? c - '0' : c - 'a' + 10);
    }
    if (n != 16) return false;
    *out = v;
    return true;
}

/* Reads the checkpoint strictly: the first line names this program and
 * format, the last line is the hash of all lines before it, and each field
 * appears exactly once with a plain value. */
static void read_checkpoint(ckpt_t *ck)
{
    FILE *f = fopen(C.checkpoint, "r");
    if (!f) die("--resume: cannot open checkpoint %s: %s", C.checkpoint, strerror(errno));
    static char buf[1 << 16];
    const size_t n = fread(buf, 1, sizeof buf - 1, f);
    const bool rerr = ferror(f) || !feof(f);
    fclose(f);
    if (rerr) die("--resume: cannot read %s, or it is too large", C.checkpoint);
    buf[n] = 0;
    const size_t mlen = strlen(CKPT_MAGIC);
    if (strncmp(buf, CKPT_MAGIC, mlen) || buf[mlen] != '\n')
        die("--resume: %s is not a checkpoint of this program and format (it starts with \"%.*s\")", C.checkpoint,
            (int)strcspn(buf, "\n") < 60 ? (int)strcspn(buf, "\n") : 60, buf);
    if (memchr(buf, 0, n) || buf[n - 1] != '\n') die("--resume: %s is damaged: it is cut off", C.checkpoint);
    buf[n - 1] = 0;
    char *nl = strrchr(buf, '\n');          /* ends the line before the last */
    u64 want = 0;
    if (!nl || strncmp(nl + 1, "check ", 6) || !parse_hex64(nl + 7, &want)
        || fnv1a(FNV_INIT, buf, (size_t)(nl + 1 - buf)) != want)
        die("--resume: %s is damaged: its check line does not match the other lines", C.checkpoint);
    nl[1] = 0;
    char *params = checkpoint_params();
    enum { NFIELD = 11 };
    int seen[NFIELD] = {0}, nline = 1;
    memset(ck, 0, sizeof *ck);
    for (char *line = buf + mlen + 1, *eol; *line; line = eol + 1) {
        eol = strchr(line, '\n');
        *eol = 0;
        nline++;
        if (!strncmp(line, "params ", 7)) {
            seen[0]++;
            if (strcmp(line + 7, params))
                die("--resume: checkpoint %s was written for different parameters\n  expected: %s",
                    C.checkpoint, params);
            continue;
        }
        if (!strncmp(line, "output ", 7)) {
            seen[1]++;
            free(ck->out_path);
            ck->out_path = xsprintf("%s", line + 7);
            continue;
        }
        u64 *field = NULL;
        const char *val = NULL;
        int idx = 0;
        bool hex = false;
        if (!strncmp(line, "next_unit ", 10)) {
            idx = 2, val = line + 10, field = &ck->next;
        } else if (!strncmp(line, "total_units ", 12)) {
            idx = 3, val = line + 12, field = &ck->total;
        } else if (!strncmp(line, "output_bytes ", 13)) {
            idx = 4, val = line + 13, field = &ck->out_bytes;
        } else if (!strncmp(line, "output_hash ", 12)) {
            idx = 5, val = line + 12, field = &ck->out_hash, hex = true;
        } else if (!strncmp(line, "positions ", 10)) {
            seen[6]++;
            if (!parse_u128_dec(line + 10, &ck->pos))
                die("--resume: %s: bad value on line %d: %.60s", C.checkpoint, nline, line);
            continue;
        } else if (!strncmp(line, "survivors ", 10)) {
            idx = 7, val = line + 10, field = &ck->surv;
        } else if (!strncmp(line, "prp ", 4)) {
            idx = 8, val = line + 4, field = &ck->prp;
        } else if (!strncmp(line, "candidates ", 11)) {
            idx = 9, val = line + 11, field = &ck->cand;
        } else if (!strncmp(line, "hits ", 5)) {
            idx = 10, val = line + 5, field = &ck->hits;
        } else {
            die("--resume: %s: unexpected line %d: %.60s", C.checkpoint, nline, line);
        }
        seen[idx]++;
        if (!(hex ? parse_hex64(val, field) : parse_u64_dec(val, field)))
            die("--resume: %s: bad value on line %d: %.60s", C.checkpoint, nline, line);
    }
    for (int i = 0; i < NFIELD; i++)
        if (seen[i] != 1) die("--resume: %s is damaged: a field is missing or repeated", C.checkpoint);
    if (ck->total != g_total_units)
        die("--resume: checkpoint %s was written for different parameters\n  expected: %s", C.checkpoint, params);
    if (ck->next > ck->total || ck->next < g_first_unit)
        die("--resume: %s is damaged: next_unit %" PRIu64 " is outside the units %" PRIu64 "..%" PRIu64, C.checkpoint,
            ck->next, g_first_unit, ck->total);
    free(params);
}

/* True for a find record of this pattern, "HIT pattern=<name> base=<decimal>\n". */
static bool is_record(const char *str, const char *name)
{
    const size_t nl = strlen(name);
    if (strncmp(str, "HIT pattern=", 12) || strncmp(str + 12, name, nl) || strncmp(str + 12 + nl, " base=", 6))
        return false;
    str += 12 + nl + 6;
    if (*str < '1' || *str > '9') return false;
    while (*str >= '0' && *str <= '9') str++;
    return !strcmp(str, "\n");
}

/* Resuming into the output the checkpoint was written with (open as fd, size
 * bytes): the part the checkpoint vouches for must be unchanged, and what the
 * stopped run wrote after it (finds of units that run again) is moved to a
 * side file, so that every find is in the output exactly once. Anything else
 * stops the resume and leaves both files as they are. */
static void reconcile_output(const ckpt_t *ck, int fd, u64 size)
{
    if (strcmp(ck->out_path, g_out_path)) die("--resume: the checkpoint belongs to output %s", ck->out_path);
    if (size < ck->out_bytes)
        die("--resume: output %s has %" PRIu64 " bytes, fewer than the %" PRIu64 " the checkpoint recorded",
            C.output, size, ck->out_bytes);
    if (hash_prefix(fd, ck->out_bytes, C.output) != ck->out_hash)
        die("--resume: the first %" PRIu64 " bytes of %s do not match the checkpoint (changed or damaged); "
            "nothing was changed", ck->out_bytes, C.output);
    g_out_size = ck->out_bytes;
    g_out_hash = ck->out_hash;
    if (size == ck->out_bytes) return;
    const size_t tn = (size_t)(size - ck->out_bytes);
    char *tail = xmalloc(tn + 1);
    for (size_t at = 0; at < tn;) {
        const ssize_t got = pread(fd, tail + at, tn - at, (off_t)(ck->out_bytes + at));
        if (got <= 0) die("--resume: cannot read %s", C.output);
        at += (size_t)got;
    }
    tail[tn] = 0;
    const char *done = "# " V10_NAME " done: sweep";
    char line[8192];
    for (size_t at = 0; at < tn;) {
        const char *nl = (const char *)memchr(tail + at, '\n', tn - at);
        if (!nl) break;                     /* a last line cut off by the stop */
        const size_t len = (size_t)(nl - (tail + at)) + 1;
        if (len >= sizeof line || memchr(tail + at, 0, len))
            die("--resume: %s has an unreadable line after the checkpoint; nothing was changed", C.output);
        memcpy(line, tail + at, len);
        line[len] = 0;
        if (!is_record(line, g_eng.tup->name) && strncmp(line, g_head, strlen(g_head))
            && strncmp(line, done, strlen(done)))
            die("--resume: %s has a line after the checkpoint that this sweep did not write:\n  %s"
                "nothing was changed; resume with another --output file", C.output, line);
        at += len;
    }
    char *side = xsprintf("%s.after-checkpoint-%ld", C.output, (long)time(NULL));
    const int sfd = open(side, O_WRONLY | O_CREAT | O_EXCL, 0644);
    bool ok = sfd >= 0;
    for (size_t at = 0; ok && at < tn;) {
        const ssize_t put = write(sfd, tail + at, tn - at);
        ok = put > 0;
        at += ok ? (size_t)put : 0;
    }
    ok = ok && fsync(sfd) == 0;
    if (sfd >= 0) ok = close(sfd) == 0 && ok;
    if (!ok) die("--resume: cannot save the end of %s to %s: %s; nothing was changed", C.output, side, strerror(errno));
    if (!sync_dir_of(side) || ftruncate(fd, (off_t)ck->out_bytes) != 0 || fsync(fd) != 0)
        die("--resume: cannot shorten %s: %s", C.output, strerror(errno));
    if (!C.quiet)
        printf("Resume: moved the last %zu bytes of %s, written after the checkpoint, to %s\n", tn, C.output, side);
    free(side);
    free(tail);
}

/* Opens the output. A checkpointed sweep needs a regular file under its own
 * name (not a symbolic link): it is locked for the run, must not be the
 * checkpoint, and a resume reconciles it with the checkpoint first. */
static void open_output(const ckpt_t *ck)
{
    if (!C.checkpoint) {
        g_out = fopen(C.output, "a");
        if (!g_out) die("cannot open %s: %s", C.output, strerror(errno));
        struct stat st;
        g_out_regular = fstat(fileno(g_out), &st) == 0 && S_ISREG(st.st_mode);
        g_out_size = g_out_regular ? (u64)st.st_size : 0;
        return;
    }
    struct stat lst, st, sc;
    if (C.resume) {
        /* Only the output the checkpoint vouches for; checked before it is opened. */
        char *cp = canonical_path(C.output);
        if (!cp || strcmp(cp, ck->out_path))
            die("--resume: the checkpoint belongs to output %s; resume with that file (-o), "
                "or start the sweep again", ck->out_path);
        free(cp);
    }
    const bool existed = lstat(C.output, &lst) == 0;
    const int fd = open(C.output, O_RDWR | O_CREAT | O_APPEND | O_NOFOLLOW, 0644);
    if (fd < 0)
        die("cannot open %s: %s%s", C.output, strerror(errno),
            errno == ELOOP ? " (a checkpointed sweep needs the file's own name, not a link)" : "");
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode))
        die("--output %s: a checkpointed sweep needs a regular file", C.output);
    if (flock(fd, LOCK_EX | LOCK_NB) != 0) die("--output %s is in use by another run", C.output);
    g_out_path = canonical_path(C.output);
    char *pc = canonical_path(C.checkpoint);
    const bool same = (pc && g_out_path && !strcmp(pc, g_out_path))
                      || (stat(C.checkpoint, &sc) == 0 && sc.st_dev == st.st_dev && sc.st_ino == st.st_ino);
    free(pc);
    if (same) die("--output and --checkpoint name the same file");
    if (!g_out_path || strchr(g_out_path, '\n')) die("--output %s: cannot use this file name", C.output);
    if (!existed && !sync_dir_of(C.output)) end_now(3);
    g_out_regular = true;
    if (C.resume) {
        reconcile_output(ck, fd, (u64)st.st_size);
    } else {
        /* A new sweep would add its finds to the ones in the file, and a
         * sweep that died before its first checkpoint left some there. */
        if (st.st_size != 0)
            die("--output %s is not empty: a new checkpointed sweep needs a new or empty file. To continue the "
                "sweep that wrote it, give its checkpoint and --resume", C.output);
        g_out_size = 0;
        g_out_hash = hash_prefix(fd, 0, C.output);
    }
    g_out = fdopen(fd, "a");
    if (!g_out) die("cannot open %s: %s", C.output, strerror(errno));
}

/* ======================================================================
 * Run: monitor, status, summary
 * ====================================================================== */

/* The first SIGINT or SIGTERM asks for a stop at the next batch, with a last
 * checkpoint. A second one ends the process at once, as a crash would. */
static void on_signal(int sig)
{
    if (g_signal) _exit(128 + sig);
    g_signal = 1;
}

/* This run's counts so far. The positions come as a double: they serve
 * rates, and a long run sweeps more than 2^64 of them. */
static void totals(u64 *units, double *qpoints, u64 *surv, u64 *prps, u64 *cands)
{
    *units = *surv = *prps = *cands = 0;
    *qpoints = 0;
    for (int i = 0; i < g_nworkers; i++) {
        *units += atomic_load_explicit(&g_workers[i].pub_units, memory_order_relaxed);
        *qpoints += g_workers[i].pub_qpoints.load(std::memory_order_relaxed);
        *surv += atomic_load_explicit(&g_workers[i].pub_survivors, memory_order_relaxed);
        *prps += atomic_load_explicit(&g_workers[i].pub_prps, memory_order_relaxed);
        *cands += atomic_load_explicit(&g_workers[i].pub_cands, memory_order_relaxed);
    }
}

/* log2 of the integers that one Q position stands for (M / lines). */
static double ints_per_qpoint_log2(void)
{
    return u128_log2(g_eng.M) - g_eng.lgroups - log2((double)g_eng.n_inner);
}

static void format_eta(char *buf, size_t n, double sec)
{
    if (!(sec > 0) || sec > 1e12) snprintf(buf, n, "-");
    else if (sec < 3600) snprintf(buf, n, "%.0fm", sec / 60);
    else if (sec < 86400) snprintf(buf, n, "%.1fh", sec / 3600);
    else snprintf(buf, n, "%.1fd", sec / 86400);
}

static void print_status(double elapsed)
{
    u64 units, surv, prps, cands;
    double qp;
    totals(&units, &qp, &surv, &prps, &cands);
    double e = elapsed > 0 ? elapsed : 1e-9;
    double qrate = qp / e;
    double irate = qrate > 0 ? log2(qrate) + ints_per_qpoint_log2() : 0;
    pthread_mutex_lock(&g_out_lock);
    u64 found = g_found_total;
    pthread_mutex_unlock(&g_out_lock);
    if (C.sequential) {
        const u64 span = g_total_units - g_first_unit, done = g_resume_from - g_first_unit + units;
        double pct = 100.0 * (double)done / (double)span;
        char eta[32];
        format_eta(eta, sizeof eta, units ? e / (double)units * (double)(span - done) : 0);
        printf("[v10] %.4f%% | units %" PRIu64 "/%" PRIu64 " | %.3g Q/s (2^%.2f int/s) | surv %" PRIu64
               " | prp %" PRIu64 " | cand %" PRIu64 " | hits %" PRIu64 " | %.0fs | ETA %s\n",
               pct, done, span, qrate, irate, surv, prps, cands, found, elapsed, eta);
    } else {
        printf("[v10 hunt] units %" PRIu64 " | %.3g Q/s (2^%.2f int/s) | surv %" PRIu64 " | prp %" PRIu64
               " | cand %" PRIu64 " | hits %" PRIu64 " | %.0fs\n",
               units, qrate, irate, surv, prps, cands, found, elapsed);
    }
    fflush(stdout);
}

static void gpu_print_times(double wall);
static int g_device;

/* The decimal digits of z (malloc). */
static char *mpz_dec(const mpz_t z) { return mpz_get_str(NULL, 10, z); }

static void print_summary(double elapsed, bool complete)
{
    u64 units, surv, prps, cands;
    double qp;
    char dec[40];
    totals(&units, &qp, &surv, &prps, &cands);
    double e = elapsed > 0 ? elapsed : 1e-9;
    printf("\n=== SUMMARY ===\n");
    printf("Mode: %s | pattern %s (k=%d) | sieve %u | lattice %u#\n",
           C.sequential ? "sweep" : "hunt", g_eng.tup->name, g_eng.tup->k, g_eng.sieve_limit, g_eng.lat_max);
    if (C.sequential)
        printf("Units: %" PRIu64 " of %" PRIu64 " this run (resumed at %" PRIu64 ")\n",
               units, g_total_units - g_first_unit, g_resume_from - g_first_unit);
    else
        printf("Units: %" PRIu64 "\n", units);
    printf("Positions: %s | survivors: %" PRIu64 " | first-member PRP: %" PRIu64
           " | all-member PRP: %" PRIu64 "\n", u128_dec(run_positions(), dec), surv, prps, cands);
    printf("Rate: %.4g positions/s (2^%.2f integers/s)\n", qp / e,
           qp > 0 ? log2(qp / e) + ints_per_qpoint_log2() : 0.0);
    gpu_print_times(e);
    printf("Hits: %" PRIu64 "\n", g_found_total);
    if (g_out) printf("Records written to %s: %" PRIu64 "\n", C.output, g_saved);
    printf("Time: %.3f s\n", elapsed);
    fflush(stdout);
    if (g_out) {
        char *foot = xsprintf("# %s done: %s units=%" PRIu64 " found=%" PRIu64 " time=%.1fs%s\n", V10_NAME,
                              C.sequential ? "sweep" : "hunt", units, g_found_total, elapsed,
                              C.sieve_only ? " sieve-only" : complete ? " complete" : "");
        pthread_mutex_lock(&g_out_lock);
        out_puts(foot);
        out_flush();
        pthread_mutex_unlock(&g_out_lock);
        free(foot);
    }
}

/* The line that certifies a finished sweep: every unit of the range (or of
 * this lane) was sieved and every candidate checked. Counters are those of
 * this run; after --resume they leave out the units done before. */
static bool print_exhausted(double elapsed, const tally_t &all)
{
    u64 units, surv, prps, cands;
    double qp;
    char dec[40];
    totals(&units, &qp, &surv, &prps, &cands);
    const range_t *R = &g_ranges[0];
    const double e = elapsed > 0 ? elapsed : 1e-9;
    mpz_t hx, span, cv, t;
    mpz_inits(hx, span, cv, t, NULL);
    mpz_add_ui(hx, R->hi, 1);                   /* exclusive end, as v9 prints it */
    mpz_sub(span, hx, R->lo);
    /* covered: the lane's share of hi - lo, floor((i+1) W / n) - floor(i W / n),
     * so the n lanes of an interval add up to it exactly. */
    mpz_mul_ui(cv, span, C.lane + 1);
    mpz_fdiv_q_ui(cv, cv, C.lanes);
    mpz_mul_ui(t, span, C.lane);
    mpz_fdiv_q_ui(t, t, C.lanes);
    mpz_sub(cv, cv, t);
    char *lo = mpz_dec(R->lo), *hi = mpz_dec(hx), *cov = mpz_dec(cv);
    const double ints = mpz_get_d(span) * (double)units / (double)R->nunits;
    /* first_unit, end_unit, total_units: the lane's units. The lanes of an
     * interval must tile 0..total_units with one lattice: a unit number
     * means something else under another lattice or segment length. */
    const int put =
        printf("EXHAUSTED%s device=%d pattern=%s bits=%d prefix=%s lane=%u/%u lo=%s hi=%s covered=%s lattice=%u# "
               "sieve=%u first_unit=%" PRIu64 " end_unit=%" PRIu64 " total_units=%" PRIu64 " units=%" PRIu64
               " resumed_units=%" PRIu64 " positions=%s survivors=%" PRIu64
               " prp=%" PRIu64 " candidates=%" PRIu64 " hits=%" PRIu64
               " elapsed_s=%.6f positions_s=%.6g integers_s=%.6g\n",
               C.sieve_only ? "-SIEVE-ONLY" : "", g_device, g_eng.tup->name, R->bits, C.prefix ? C.prefix : "-",
               C.lane, C.lanes, lo, hi, cov, g_eng.lat_max, g_eng.sieve_limit, g_first_unit, g_total_units,
               R->nunits, units, g_resume_from - g_first_unit, u128_dec(all.pos, dec), all.surv, all.prp, all.cand,
               all.hits, elapsed, qp / e, ints / e);
    free(lo);
    free(hi);
    free(cov);
    mpz_clears(hx, span, cv, t, NULL);
    return put > 0;
}

/* Ends a run: writes the finds of the finished units, the summary and the
 * footer, closes the output and then saves the checkpoint. Returns false when
 * an output or checkpoint write failed; the success marker is withheld then. */
static bool finish_run(double elapsed, bool complete)
{
    tally_t done;
    memset(&done, 0, sizeof done);
    if (C.sequential) {
        done = tally_at(sweep_low_water());
        if (complete && done.end != g_total_units) fail("internal error: the sweep's counts end at another unit");
        /* With a checkpoint, finds of units from done.end on are found again
         * on resume; without one nothing runs again, so all are written. */
        commit_finds(C.checkpoint ? done.end : UINT64_MAX);
        drop_pending();
    }
    if (atomic_load(&g_io_failed)) complete = false;
    print_summary(elapsed, complete);
    bool ok = !atomic_load(&g_io_failed);
    u64 bytes = 0, hash = 0;
    if (ok && g_out) {
        pthread_mutex_lock(&g_out_lock);
        ok = out_sync();
        struct stat st;
        if (ok && C.checkpoint && (fstat(fileno(g_out), &st) != 0 || (u64)st.st_size != g_out_size)) {
            io_fail_text("the output file was changed by another program");
            ok = false;
        }
        bytes = g_out_size;
        hash = g_out_hash;
        pthread_mutex_unlock(&g_out_lock);
    }
    if (g_out) {
        if (fclose(g_out) != 0) io_fail("cannot close", C.output);
        g_out = NULL;
    }
    ok = ok && !atomic_load(&g_io_failed);
    if (ok && C.checkpoint) ok = write_checkpoint(done, bytes, hash);
    if (!ok) printf("NOT COMPLETE: a write failed (see the error above); the checkpoint keeps the last safe state\n");
    /* The certificate goes last, and counts only if stdout took it and
     * everything before it. After a failure here a --resume prints it. */
    if (ok && complete) ok = print_exhausted(elapsed, done);
    if (fflush(stdout) != 0 || ferror(stdout)) {
        if (ok) fprintf(stderr, "\nERROR: cannot write to stdout: this run certifies nothing%s\n",
                        C.checkpoint ? "; run it again with --resume" : "");
        ok = false;
    }
    return ok;
}

/* ======================================================================
 * GPU engine
 *
 * The host side is the CPU engine's: lattice, ranges, work units,
 * checkpoints and the final check are unchanged. The GPU takes over the
 * per-unit work that dominates the run time:
 *
 *   k_sieve  sieves every line of a batch of units and lists the
 *            surviving positions as records;
 *   k_prp    keeps the records whose base n passes a base-2 Fermat test;
 *   k_tuple  keeps the records whose other members n + h_1 .. n + h_{k-1}
 *            all pass it too.
 *
 * Every prime passes the Fermat test, so the screen drops no tuplet. The
 * host runs verify_tuplet_gmp() on each record that passes, so nothing is
 * reported on the GPU's word alone.
 *
 * Record (64 bits): unit index in the batch (24) | line k (20) |
 * position x in the segment (20).
 *
 * The sieve kernel differs from cc_cuda_v40's. There a warp sieved 4096
 * positions of one line, the block shared the offsets of 32 lines and
 * waited at a barrier for the next 32. Here
 *   - a lane's task is one entry: G_ENT = 256 positions of a line. The
 *     tasks of a unit are numbered line by line, a warp step takes the
 *     next 32, and nothing is set up per line, so lines of a thousand
 *     positions are as cheap as long ones and the lattice can take one
 *     more prime;
 *   - each warp works on its own unit and keeps that unit's offsets in
 *     its own part of shared memory: no barrier after the start;
 *   - stamp patterns have 128-bit entries (two loads per prime and lane);
 *   - the listed primes test single positions, not words, and the smaller
 *     ("hot") ones keep parameters, bitmaps and offsets in shared memory;
 *     an offset of a line is res * c - t instead of a table of all lines;
 *   - a sweep of one-segment lines uploads one unit per batch and the
 *     kernels derive the others.
 * ====================================================================== */

typedef uint16_t u16;

#define CUDA_OK(call)                                                           \
    do {                                                                        \
        cudaError_t e_ = (call);                                                \
        if (e_ != cudaSuccess)                                                  \
            fail("CUDA: %s (%s:%d)", cudaGetErrorString(e_), __FILE__, __LINE__); \
    } while (0)

#define G_FULL      0xffffffffu
#define G_EW        8                       /* 32-bit words per entry              */
#define G_ENT       (32 * G_EW)             /* positions per entry: one lane's task */
#define G_STEP      (32 * G_ENT)            /* positions per warp step             */
#define G_THREADS   1024                    /* sieve block                         */
#define G_WARPS     (G_THREADS / 32)
#define G_NL_MAX    10                      /* 32-bit limbs per number             */
#define G_PASS      4                       /* listed primes per lane per pass     */
#define G_NARROW    32                      /* live positions handled as a list    */
#define G_ITEM      32                      /* warp steps per work item            */
#define G_SEGQ_MAX  (1u << 17)              /* positions per segment               */
#define G_Q_MAX     20000u                  /* largest sieve prime                 */
#define G_NCNT      8                       /* batch counters, see GBatch          */
#define G_K_BITS    20
#define G_U_BITS    24
#define G_UNITS_MAX (1u << 18)              /* uploaded units per batch (derived: 2^22) */

/* x mod q is x - umulhi(x, magic) * q with magic = ceil(2^32 / q), exact
 * while x * (q - 1) < 2^32; the kernels reduce x < 3q + G_SEGQ_MAX. Two
 * offsets below q are added inside one 16-bit field. */
static_assert((u64)(G_Q_MAX - 1) * (3 * (u64)G_Q_MAX + G_SEGQ_MAX) < (UINT64_C(1) << 32),
              "magic reciprocal not exact");
static_assert(2 * G_Q_MAX < 65536, "two offsets must add up in 16 bits");
/* Listed primes reduce any x < 2^32 exactly with fm = floor(2^32 / q): the
 * remainder estimate x - umulhi(x, fm) * q is below 2q. Their offset sums
 * stay below 99q + G_SEGQ_MAX + 256. */
static_assert(99 * (u64)G_Q_MAX + G_SEGQ_MAX + 256 < (UINT64_C(1) << 32), "listed offset sum overflows");
static_assert((u64)G_Q_MAX * G_Q_MAX < (UINT64_C(1) << 32), "offset times inverse overflows");
static_assert(LATTICE_PRIME_CAP < 128, "a line number must fit 7 bits");

/* One sieve prime. fm = floor(2^32 / q). Stamped: ci = F^-1 mod q, F the
 * positions per entry of its pattern. Listed: ci = c = e_inner * M^-1 mod q
 * (the offset of line k is res_k * c - t_k) and off = bitmap offset. */
struct GPrime {
    u32 q, fm, ci, off;
};

/* One work unit as the GPU sees it: group prefix and segment. */
struct GUnit {
    u64 a_lo, a_hi;                         /* a_prefix                           */
    u64 s;                                  /* segment                            */
    u32 range, wraps;                       /* wraps: M subtracted in a_prefix    */
    u16 rows[MAX_LAT];                      /* d_var row of each variable digit   */
};

/* A range. An entry is G_ENT positions of a line; a line has ne entries per
 * segment, and a unit n_inner * ne entries ("tasks"). magic_e divides by ne
 * (0 when ne is 1). */
struct GRange {
    u64 rem_lo, rem_hi, hrem_lo, hrem_hi, nq, segq;
    u32 ne, magic_e, tpu, pad;
    u32 P0[G_NL_MAX];
};

/* Read-only search data, passed to every kernel by value. */
struct GConst {
    const GPrime *pr;                       /* all sieve primes                   */
    const u32 *sm_init;                     /* the constant part of shared memory */
    const u32 *bm;                          /* listed bitmaps                     */
    const u16 *dconst, *dvar, *dinq, *qb;   /* offsets mod q, as in engine_t      */
    const u64 *dinner;                      /* Dinner[k] as (lo, hi)              */
    const u64 *dvard;                       /* D value of every d_var row, (lo, hi) */
    const GRange *ranges;
    u32 nsp, nstamp, nhe, n128, n64, nvar, n_inner, nyw, npat;   /* nhe: first cold prime */
    u32 spu, ipu;                           /* warp steps, work items per unit    */
    u32 sm_words;                           /* 32-bit words of sm_init            */
    u32 sm_p64, sm_p32, sm_sp, sm_ds, sm_lp, sm_bm, sm_lt, sm_yw, sm_gw, sm_st;   /* shared layout (bytes) */
    u32 h[KT_MAX_K];                        /* pattern offsets                    */
    u16 vcnt[MAX_LAT], vrow[MAX_LAT];       /* residues and first d_var row of each variable digit */
    u64 dconst_lo, dconst_hi;               /* Dconst                             */
    u64 M_lo, M_hi;
    u32 Mw[4];
};

/* One batch: its units and output lists. cnt: survivors, Fermat primes,
 * candidates, positions sieved. A list holds the first cap records; a
 * count above cap tells the host to grow the list and run the batch again. */
struct GBatch {
    const GUnit *units;
    u32 implicit;                           /* units[0] is the first unit, segment 0, and unit
                                             * i is the group i steps further: nothing else
                                             * is uploaded (sweeps of one-segment lines)   */
    u32 nunits, surv_cap, prim_cap, cand_cap;
    u64 *surv, *prim, *cand;
    u16 *ygl;                               /* each warp's offsets of the cold primes: two
                                             * batches can be on the GPU at once, so every
                                             * batch slot has its own */
    /* G_NCNT counters: survivors, Fermat primes, candidates, positions;
     * GPU clock (ns) at k_sieve's first start (inverted) and last end and
     * at the test kernels' last end; the next work item of k_sieve. */
    unsigned long long *cnt;
};

/* A warp's unit in shared memory: which lines wrap (a_prefix + Dinner >= M)
 * and which lose their first or last position to the range bounds, and the
 * segment: positions [0, seglen), first/last segment of the line. */
struct GWarp {
    u32 wrap[4], low[4], high[4];
    u32 seglen, elast, first, last;
    u16 rows[MAX_LAT + 7];                  /* d_var row of each variable digit   */
};

/* --- multi-limb arithmetic (little-endian 32-bit limbs) --- */

/* x = 2x mod n, for x < n. */
template <int NL>
__device__ __forceinline__ void g_dbl(u32 *x, const u32 *n)
{
    const u32 top = x[NL - 1] >> 31;
#pragma unroll
    for (int j = NL - 1; j > 0; j--) x[j] = (x[j] << 1) | (x[j - 1] >> 31);
    x[0] <<= 1;
    u32 d[NL], br = 0;
#pragma unroll
    for (int j = 0; j < NL; j++) {
        const u64 s = (u64)x[j] - n[j] - br;
        d[j] = (u32)s;
        br = (u32)(s >> 63);
    }
    const bool ge = top || !br;
#pragma unroll
    for (int j = 0; j < NL; j++) x[j] = ge ? d[j] : x[j];
}

/* x = x^2 / 2^(32 NL) mod n (Montgomery, CIOS), for x < n < 2^(32 NL). */
template <int NL>
__device__ __forceinline__ void g_mont_sqr(u32 *x, const u32 *n, u32 ninv)
{
    u32 t[NL + 2];
#pragma unroll
    for (int i = 0; i < NL + 2; i++) t[i] = 0;
#pragma unroll
    for (int i = 0; i < NL; i++) {
        u64 c = 0, s;
#pragma unroll
        for (int j = 0; j < NL; j++) {
            s = (u64)x[j] * x[i] + t[j] + c;
            t[j] = (u32)s;
            c = s >> 32;
        }
        s = (u64)t[NL] + c;
        t[NL] = (u32)s;
        t[NL + 1] = (u32)(s >> 32);
        const u32 m = t[0] * ninv;
        s = (u64)m * n[0] + t[0];
        c = s >> 32;
#pragma unroll
        for (int j = 1; j < NL; j++) {
            s = (u64)m * n[j] + t[j] + c;
            t[j - 1] = (u32)s;
            c = s >> 32;
        }
        s = (u64)t[NL] + c;
        t[NL - 1] = (u32)s;
        t[NL] = t[NL + 1] + (u32)(s >> 32);
    }
    u32 d[NL], br = 0;
#pragma unroll
    for (int j = 0; j < NL; j++) {
        const u64 s = (u64)t[j] - n[j] - br;
        d[j] = (u32)s;
        br = (u32)(s >> 63);
    }
    const bool ge = t[NL] || !br;
#pragma unroll
    for (int j = 0; j < NL; j++) x[j] = ge ? d[j] : t[j];
}

/* Base-2 Fermat test: 2^(n-1) = 1 (mod n). False for n < 3 and even n. */
template <int NL>
__device__ bool g_fermat(const u32 *n)
{
    int nbits = 0;
#pragma unroll
    for (int t = 0; t < NL; t++)
        if (n[t]) nbits = 32 * t + 32 - __clz(n[t]);
    if (nbits < 2 || !(n[0] & 1)) return false;
    u32 ninv = n[0];                        /* n^-1 mod 2^32 by Newton steps      */
#pragma unroll
    for (int t = 0; t < 4; t++) ninv *= 2 - n[0] * ninv;
    ninv = 0u - ninv;
    /* r = 2^(32 NL) mod n: double 2^(nbits-1) < n up to the full width. */
    u32 r[NL], x[NL];
#pragma unroll
    for (int t = 0; t < NL; t++) r[t] = t == (nbits - 1) >> 5 ? 1u << ((nbits - 1) & 31) : 0;
    for (int i = nbits - 1; i < 32 * NL; i++) g_dbl<NL>(r, n);
    /* x = 2 in Montgomery form, then left-to-right over the bits of n-1
     * below its top bit; bit 0 of n-1 is 0. */
#pragma unroll
    for (int t = 0; t < NL; t++) x[t] = r[t];
    g_dbl<NL>(x, n);
    for (int bi = nbits - 2; bi >= 0; bi--) {
        g_mont_sqr<NL>(x, n, ninv);
        u32 w = 0;
#pragma unroll
        for (int t = 0; t < NL; t++)
            if (t == bi >> 5) w = n[t];
        if (bi && ((w >> (bi & 31)) & 1)) g_dbl<NL>(x, n);
    }
    bool eq = true;
#pragma unroll
    for (int t = 0; t < NL; t++) eq &= x[t] == r[t];
    return eq;
}

/* a_prefix of batch unit bu, and the number of times M was subtracted in
 * it. In an implicit batch (see GBatch) unit bu is the group bu mixed-radix
 * steps after the first one: its digits, then the sum as gpu_unit() forms
 * it. rows (if not NULL) receives the d_var row of every variable digit. */
__device__ __forceinline__ u128 g_unit_prefix(const GConst &g, const GBatch &b, u32 bu, u32 *wraps, u16 *rows)
{
    const GUnit *U = b.units + (b.implicit ? 0 : bu);
    const u128 M = (u128)g.M_hi << 64 | g.M_lo;
    if (!b.implicit) {
        if (rows)
            for (u32 v = 0; v < g.nvar; v++) rows[v] = U->rows[v];
        *wraps = U->wraps;
        return (u128)U->a_hi << 64 | U->a_lo;
    }
    u128 ap = (u128)g.dconst_hi << 64 | g.dconst_lo;
    u32 carry = bu, w = 0;
    for (u32 v = 0; v < g.nvar; v++) {
        const u32 t = (u32)U->rows[v] - g.vrow[v] + carry;
        carry = t / g.vcnt[v];
        const u32 row = g.vrow[v] + (t - carry * g.vcnt[v]);
        if (rows) rows[v] = (u16)row;
        ap += (u128)__ldg(g.dvard + 2 * row + 1) << 64 | __ldg(g.dvard + 2 * row);
        if (ap >= M) {
            ap -= M;
            w++;
        }
    }
    *wraps = w;
    return ap;
}

/* p of a record: P0 + a + Q*M (mod 2^(32 NL)). */
template <int NL>
__device__ __forceinline__ void g_build(const GConst &g, const GBatch &b, u64 rec, u32 *p)
{
    const u32 bu = (u32)(rec >> 40);
    const GUnit *U = b.units + (b.implicit ? 0 : bu);
    const u32 k = (u32)(rec >> 20) & 0xfffffu, x = (u32)rec & 0xfffffu;
    const GRange *R = g.ranges + U->range;
    const u128 M = (u128)g.M_hi << 64 | g.M_lo;
    u32 wraps;
    u128 a = g_unit_prefix(g, b, bu, &wraps, NULL) + ((u128)g.dinner[2 * k + 1] << 64 | g.dinner[2 * k]);
    if (a >= M) a -= M;
    const u64 Q = U->s * R->segq + x;
    u64 c = 0;
#pragma unroll
    for (int t = 0; t < NL; t++) {
        const u64 s = (u64)R->P0[t] + (t < 4 ? (u32)(a >> (32 * t)) : 0u) + c;
        p[t] = (u32)s;
        c = s >> 32;
    }
#pragma unroll
    for (int jq = 0; jq < 2; jq++) {
        const u32 qj = (u32)(Q >> (32 * jq));
        c = 0;
#pragma unroll
        for (int t = jq; t < NL; t++) {
            const u32 m = t - jq < 4 ? g.Mw[t - jq] : 0u;
            const u64 s = (u64)m * qj + p[t] + c;
            p[t] = (u32)s;
            c = s >> 32;
        }
    }
}

/* --- sieve --- */

/* The GPU clock in nanoseconds. */
__device__ __forceinline__ unsigned long long g_now(void)
{
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

/* Bits of the word at positions [lo, lo+32) that lie in [fx, tx). */
__device__ __forceinline__ u32 g_clip(u32 lo, u32 fx, u32 tx)
{
    if (lo >= tx || lo + 32 <= fx) return 0;
    u32 m = G_FULL;
    if (lo < fx) m <<= fx - lo;
    if (lo + 32 > tx) m &= G_FULL >> (lo + 32 - tx);
    return m;
}

__device__ __forceinline__ u32 g_popc(const u32 *a)
{
    u32 c = 0;
#pragma unroll
    for (int j = 0; j < G_EW; j++) c += __popc(a[j]);
    return c;
}

/* Listed prime j: (q, fm, c, bitmap offset). The hot primes (j < g.nhe: the
 * smallest ones, used the most) have this, their bitmaps and the unit's
 * offsets in shared memory, the cold ones in global memory. */
template <int HOT>
__device__ __forceinline__ uint4 g_listed(const GConst &g, const char *base, u32 j)
{
    return HOT ? ((const uint4 *)(base + g.sm_lp))[j - g.nstamp] : __ldg((const uint4 *)g.pr + j);
}

/* Word w of the listed bitmaps. */
template <int HOT>
__device__ __forceinline__ u32 g_bm(const GConst &g, const char *base, u32 w)
{
    return HOT ? ((const u32 *)(base + g.sm_bm))[w] : __ldg(g.bm + w);
}

/* x mod q for any 32-bit x, fm = floor(2^32 / q). */
__device__ __forceinline__ u32 g_mod(u32 x, u32 q, u32 fm)
{
    const u32 r = x - __umulhi(x, fm) * q;
    return r >= q ? r - q : r;
}

/* The offset of a line (lt = res_k | t_k << 8) for listed prime P of index
 * j, plus q: t_k and the wrap the caller subtracts stay below it, since
 * t_k < res_k < the inner lattice prime < q. */
template <int HOT>
__device__ __forceinline__ u32 g_loff(const GConst &g, const u16 *yw, const u16 *ywl, u32 j, u32 lt, const uint4 P)
{
    return (HOT ? yw[g.nstamp + j] : ywl[j - g.nhe]) + (lt & 0xffu) * P.z + P.x - (lt >> 8);
}

/* Listed primes [i, i1) on a lane's own words (cc: first position - wrap):
 * 32 positions at a time through the prime's bitmap of bad offset residues. */
template <int HOT>
__device__ __forceinline__ void g_wide(const GConst &g, const char *base, const u16 *yw, const u16 *ywl, u32 *a,
                                       u32 lt, u32 cc, u32 i, u32 i1)
{
    for (u32 j = i; j < i1; j++) {
        const uint4 P = g_listed<HOT>(g, base, j);
        const u32 o = g_loff<HOT>(g, yw, ywl, j, lt, P) + cc;
#pragma unroll
        for (int t = 0; t < G_EW; t++) {
            const u32 r = g_mod(o + 32 * t, P.x, P.y);
            a[t] &= ~__funnelshift_r(g_bm<HOT>(g, base, P.w + (r >> 5)), g_bm<HOT>(g, base, P.w + (r >> 5) + 1), r);
        }
    }
}

/* A lane's share of listed primes [i, i1), every gs-th from i, on one list
 * entry: position x of a line (lt), wrap w1. Returns 1 when the position is
 * bad for one of them. */
template <int HOT>
__device__ __forceinline__ u32 g_narrow(const GConst &g, const char *base, const u16 *yw, const u16 *ywl, u32 x,
                                        u32 lt, u32 w1, u32 i, u32 i1, u32 gs)
{
    u32 dead = 0;
    for (u32 j = i; j < i1; j += gs) {
        const uint4 P = g_listed<HOT>(g, base, j);
        const u32 r = g_mod(g_loff<HOT>(g, yw, ywl, j, lt, P) - w1 + x, P.x, P.y);
        dead |= (g_bm<HOT>(g, base, P.w + (r >> 5)) >> (r & 31)) & 1;
    }
    return dead;
}

/*
 * Prepares a warp for unit U: the offset of every sieve prime (as
 * group_offsets() + segment_offsets()) and the line masks (as process_unit():
 * n >= lo needs Q >= 1 when a < rem; n <= hi needs Q <= nq - 2 when a > hrem).
 * yw: the stamped primes' offsets as pattern entry numbers (times F^-1), for
 * lines without and with a wrap, then the hot primes' offsets.
 */
__device__ __forceinline__ void g_unit_setup(const GConst &g, const GBatch &b, u32 bu, u16 *yw, u16 *ywl, GWarp *gw,
                                             u32 lane)
{
    const GUnit *U = b.units + (b.implicit ? 0 : bu);
    const GRange *R = g.ranges + U->range;
    const u128 M = (u128)g.M_hi << 64 | g.M_lo;
    const u64 ss = U->s * R->segq;
    u16 rows[MAX_LAT];
    u32 wraps;
    const u128 ap = g_unit_prefix(g, b, bu, &wraps, rows);
    if (lane < g.nvar) gw->rows[lane] = rows[lane];
    __syncwarp();
    for (u32 i = lane; i < g.nsp; i += 32) {
        const uint4 P = __ldg((const uint4 *)g.pr + i);
        const u32 q = P.x;
        u32 y = __ldg(g.dconst + i) + q - wraps;
        y = y >= q ? y - q : y;
        for (u32 v = 0; v < g.nvar; v++) {
            y += __ldg(g.dvar + (size_t)gw->rows[v] * g.nsp + i);
            y = y >= q ? y - q : y;
        }
        y += __ldg(g.qb + (size_t)U->range * g.nsp + i);
        y = y >= q ? y - q : y;
        if (ss) {
            y += (u32)(ss % q);
            y = y >= q ? y - q : y;
        }
        if (i < g.nstamp) {
            const u32 ya = y * P.z % q;
            yw[i] = (u16)ya;
            yw[g.nstamp + i] = (u16)(ya >= P.z ? ya - P.z : ya + q - P.z);
        } else if (i < g.nhe) {
            yw[g.nstamp + i] = (u16)y;
        } else {
            ywl[i - g.nhe] = (u16)y;
        }
    }
    const u128 rem = (u128)R->rem_hi << 64 | R->rem_lo;
    const u128 hrem = (u128)R->hrem_hi << 64 | R->hrem_lo;
#pragma unroll
    for (int t = 0; t < 4; t++) {
        const u32 k = lane + 32 * t;
        bool wr = false, lo = false, hi = false;
        if (k < g.n_inner) {
            u128 a = ap + ((u128)__ldg(g.dinner + 2 * k + 1) << 64 | __ldg(g.dinner + 2 * k));
            wr = a >= M;
            if (wr) a -= M;
            lo = a < rem;
            hi = a > hrem;
        }
        const u32 wm = __ballot_sync(G_FULL, wr), lm = __ballot_sync(G_FULL, lo), hm = __ballot_sync(G_FULL, hi);
        if (lane == 0) {
            gw->wrap[t] = wm;
            gw->low[t] = lm;
            gw->high[t] = hm;
        }
    }
    if (lane == 0) {
        const u64 se = ss + R->segq < R->nq ? ss + R->segq : R->nq;
        gw->seglen = (u32)(se - ss);
        gw->elast = (gw->seglen - 1) / G_ENT;
        gw->first = ss == 0;
        gw->last = se == R->nq;
    }
    __syncwarp();
}

/*
 * One warp step of unit bu: lane l sieves task step*32 + l, the G_ENT
 * positions of entry e of line k, and the warp appends the survivors to
 * b.surv.
 *
 * Stamped primes: a pattern is a sequence of entries of F = 128, 64 or 32
 * positions; entry number m holds the keep-bits of the offset residues
 * F*m, F*m+1, ... (mod q), so the lane's G_ENT positions are G_ENT/F
 * consecutive entries from number (offset * F^-1 + first position / F) mod q.
 * The smallest primes get the widest entries: two loads instead of eight.
 * Listed primes: while more than G_NARROW positions of the step are alive,
 * each lane clears the bad bits of its own words; then the live positions
 * form a list and the lanes share them, 32/n' lanes per position, each
 * taking every (32/n')-th prime of the next G_PASS*32/n' primes. A pass
 * stays on one side of the hot/cold border.
 */
__device__ __forceinline__ void g_sieve_step(const GConst &g, const GBatch &b, const char *base, const GRange *R,
                                             const u16 *yw, const u16 *ywl, const GWarp *gw, u32 *st, u32 step,
                                             u32 bu, u32 lane, u32 *pts)
{
    const u32 tt = step * 32 + lane;
    const bool valid = tt < R->tpu;
    const u32 k = !valid ? 0 : R->magic_e ? __umulhi(tt, R->magic_e) : tt;
    const u32 e = valid ? tt - k * R->ne : 0;
    const u32 wr = (gw->wrap[k >> 5] >> (k & 31)) & 1;
    u32 a[G_EW];
#pragma unroll
    for (int j = 0; j < G_EW; j++) a[j] = valid ? G_FULL : 0;
    if (valid && (e == 0 || e >= gw->elast)) {
        const u32 fx = gw->first & (gw->low[k >> 5] >> (k & 31)) & 1;
        const u32 tx = gw->seglen - (gw->last & (gw->high[k >> 5] >> (k & 31)) & 1);
#pragma unroll
        for (int j = 0; j < G_EW; j++) a[j] = g_clip(e * G_ENT + 32 * j, fx, tx);
    }
    *pts += g_popc(a);

    /* Stamped primes, two at a time. */
    const uint4 *sp = (const uint4 *)(base + g.sm_sp);
    const u32 *yS = (const u32 *)(yw + (wr ? g.nstamp : 0));
    const u32 *ds2 = (const u32 *)(base + g.sm_ds) + k * (g.nstamp >> 1);
    u32 p = 0;
    {
        const uint4 *pat = (const uint4 *)base;
        const u32 c = e * (G_ENT / 128);
        for (; p < g.n128 >> 1; p++) {
            const uint4 P = sp[p];
            const u32 s2 = yS[p] + ds2[p];
            const u32 qa = P.x & 0xffffu, qb = P.z & 0xffffu;
            u32 xa = (s2 & 0xffffu) + c, xb = (s2 >> 16) + c;
            xa -= __umulhi(xa, P.y) * qa;
            xb -= __umulhi(xb, P.w) * qb;
            const uint4 *ea = pat + (P.x >> 16) + xa, *eb = pat + (P.z >> 16) + xb;
#pragma unroll
            for (int j = 0; j < G_ENT / 128; j++) {
                const uint4 A = ea[j], B = eb[j];
                a[4 * j] &= A.x & B.x;
                a[4 * j + 1] &= A.y & B.y;
                a[4 * j + 2] &= A.z & B.z;
                a[4 * j + 3] &= A.w & B.w;
            }
        }
    }
    {
        const unsigned long long *pat = (const unsigned long long *)(base + g.sm_p64);
        const u32 c = e * (G_ENT / 64);
        for (; p < (g.n128 + g.n64) >> 1; p++) {
            const uint4 P = sp[p];
            const u32 s2 = yS[p] + ds2[p];
            const u32 qa = P.x & 0xffffu, qb = P.z & 0xffffu;
            u32 xa = (s2 & 0xffffu) + c, xb = (s2 >> 16) + c;
            xa -= __umulhi(xa, P.y) * qa;
            xb -= __umulhi(xb, P.w) * qb;
            const unsigned long long *ea = pat + (P.x >> 16) + xa, *eb = pat + (P.z >> 16) + xb;
#pragma unroll
            for (int j = 0; j < G_ENT / 64; j++) {
                const unsigned long long v = ea[j] & eb[j];
                a[2 * j] &= (u32)v;
                a[2 * j + 1] &= (u32)(v >> 32);
            }
        }
    }
    {
        const u32 *pat = (const u32 *)(base + g.sm_p32);
        const u32 c = e * (G_ENT / 32);
        for (; p < g.nstamp >> 1; p++) {
            const uint4 P = sp[p];
            const u32 s2 = yS[p] + ds2[p];
            const u32 qa = P.x & 0xffffu, qb = P.z & 0xffffu;
            u32 xa = (s2 & 0xffffu) + c, xb = (s2 >> 16) + c;
            xa -= __umulhi(xa, P.y) * qa;
            xb -= __umulhi(xb, P.w) * qb;
            const u32 *ea = pat + (P.x >> 16) + xa, *eb = pat + (P.z >> 16) + xb;
#pragma unroll
            for (int j = 0; j < G_EW; j++) a[j] &= ea[j] & eb[j];
        }
    }

    /* Listed primes. */
    u32 cnt = g_popc(a);
    u32 total = __reduce_add_sync(G_FULL, cnt);
    if (!total) return;
    const u16 *ltab = (const u16 *)(base + g.sm_lt);
    const u32 cc = e * G_ENT - wr;          /* first position minus the wrap */
    u32 i = g.nstamp;
    if (total > G_NARROW) {
        const u32 lt = ltab[k];
        while (total > G_NARROW && i < g.nsp) {
            const bool hot = i < g.nhe;
            const u32 i1 = min(i + G_PASS, hot ? g.nhe : g.nsp);
            if (cnt) {
                if (hot) g_wide<1>(g, base, yw, ywl, a, lt, cc, i, i1);
                else g_wide<0>(g, base, yw, ywl, a, lt, cc, i, i1);
                cnt = g_popc(a);
            }
            i = i1;
            total = __reduce_add_sync(G_FULL, cnt);
        }
    }
    if (!total) return;
    u32 incl = cnt;                         /* inclusive prefix sum over the lanes */
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const u32 t = __shfl_up_sync(G_FULL, incl, o);
        if (lane >= (u32)o) incl += t;
    }
    if (total > G_NARROW) {
        /* No prime left: every live position is a survivor. */
        unsigned long long bp = 0;
        if (lane == 31) bp = atomicAdd(b.cnt, (unsigned long long)incl);
        bp = __shfl_sync(G_FULL, bp, 31);
        unsigned long long pos = bp + incl - cnt;
        const u64 hi = (u64)bu << 40 | (u64)k << 20;
#pragma unroll
        for (int t = 0; t < G_EW; t++) {
            u32 v = a[t];
            const u32 x0 = e * G_ENT + 32 * t;
            while (v) {
                const u32 bit = __ffs(v) - 1;
                v &= v - 1;
                if (pos < b.surv_cap) b.surv[pos] = hi | (x0 + bit);
                pos++;
            }
        }
        __syncwarp();
        return;
    }
    /* The live positions as a list: position (17 bits) | line (7) | wrap. */
    {
        u32 pos = incl - cnt;
        const u32 tag = k << 17 | wr << 24;
#pragma unroll
        for (int t = 0; t < G_EW; t++) {
            u32 v = a[t];
            const u32 x0 = e * G_ENT + 32 * t;
            while (v) {
                const u32 bit = __ffs(v) - 1;
                v &= v - 1;
                st[pos++] = (x0 + bit) | tag;
            }
        }
    }
    __syncwarp();
    u32 n = total;
    while (n && i < g.nsp) {
        const u32 lg = n > 1 ? 32 - __clz(n - 1) : 0;       /* n' = 2^lg            */
        const u32 gs = 32u >> lg, ei = lane >> (5 - lg), sub = lane & (gs - 1);
        const u32 ent = st[ei < n ? ei : 0];
        const u32 x = ent & 0x1ffffu, kk = (ent >> 17) & 0x7fu, w1 = ent >> 24;
        const u32 lt = ltab[kk];
        const bool hot = i < g.nhe;
        const u32 i1 = min(i + G_PASS * gs, hot ? g.nhe : g.nsp);
        u32 dead = hot ? g_narrow<1>(g, base, yw, ywl, x, lt, w1, i + sub, i1, gs)
                       : g_narrow<0>(g, base, yw, ywl, x, lt, w1, i + sub, i1, gs);
        if (ei >= n) dead = 1;
        for (u32 o = 1; o < gs; o <<= 1) dead |= __shfl_xor_sync(G_FULL, dead, o);
        const bool lead = sub == 0 && !dead;
        const u32 live = __ballot_sync(G_FULL, lead);
        if (lead) st[__popc(live & ((1u << lane) - 1))] = ent;
        __syncwarp();
        i = i1;
        n = __popc(live);
    }
    if (!n) return;
    unsigned long long bp = 0;
    if (lane == 0) bp = atomicAdd(b.cnt, (unsigned long long)n);
    bp = __shfl_sync(G_FULL, bp, 0);
    if (lane < n) {
        const u32 ent = st[lane];
        const unsigned long long pos = bp + lane;
        if (pos < b.surv_cap)
            b.surv[pos] = (u64)bu << 40 | (u64)((ent >> 17) & 0x7fu) << 20 | (ent & 0x1ffffu);
    }
    __syncwarp();
}

/*
 * Sieve kernel: one block per SM, and no barrier between its warps. A work
 * item is G_ITEM consecutive warp steps of one unit; the warps of all blocks
 * take items from one counter (b.cnt[7]). A warp that moves to another unit
 * computes that unit's offsets into its own part of shared memory.
 */
__global__ void __launch_bounds__(G_THREADS, 1) k_sieve(const GConst g, const GBatch b)
{
    extern __shared__ __align__(16) u32 g_sm[];
    char *base = (char *)g_sm;
    const u32 tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    u16 *yw = (u16 *)(base + g.sm_yw) + warp * g.nyw;
    u16 *ywl = b.ygl + (size_t)(blockIdx.x * G_WARPS + warp) * (g.nsp - g.nhe + 1);
    GWarp *gw = (GWarp *)(base + g.sm_gw) + warp;
    u32 *st = (u32 *)(base + g.sm_st) + warp * G_NARROW;

    if (tid == 0) atomicMax(b.cnt + 4, ~g_now());     /* earliest start */
    for (u32 i = tid; i < g.sm_words; i += G_THREADS) g_sm[i] = __ldg(g.sm_init + i);
    __syncthreads();
    const u32 nitems = b.nunits * g.ipu;
    u32 cu = ~0u;
    for (;;) {
        u32 it = 0;
        if (lane == 0) it = (u32)atomicAdd(b.cnt + 7, 1ull);
        it = __shfl_sync(G_FULL, it, 0);
        if (it >= nitems) break;
        const u32 bu = it / g.ipu, s0 = (it - bu * g.ipu) * G_ITEM;
        const GRange *R = g.ranges + b.units[b.implicit ? 0 : bu].range;
        if (bu != cu) {
            g_unit_setup(g, b, bu, yw, ywl, gw, lane);
            cu = bu;
        }
        const u32 spu = (R->tpu + 31) >> 5;
        const u32 s1 = min(s0 + G_ITEM, spu);
        u32 pts = 0;
        for (u32 step = s0; step < s1; step++)
            g_sieve_step(g, b, base, R, yw, ywl, gw, st, step, bu, lane, &pts);
        pts = __reduce_add_sync(G_FULL, pts);
        if (lane == 0 && pts) atomicAdd(b.cnt + 3, (unsigned long long)pts);
    }
    __syncthreads();
    if (tid == 0) atomicMax(b.cnt + 5, g_now());
}

/* Keeps the survivors whose p passes the Fermat test. */
template <int NL>
__global__ void __launch_bounds__(256) k_prp(const GConst g, const GBatch b)
{
    const u32 n = (u32)min(b.cnt[0], (unsigned long long)b.surv_cap);
    for (u32 i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const u64 rec = b.surv[i];
        u32 p[NL];
        g_build<NL>(g, b, rec, p);
        if (g_fermat<NL>(p)) {
            const unsigned long long pos = atomicAdd(b.cnt + 1, 1ull);
            if (pos < b.prim_cap) b.prim[pos] = rec;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) atomicMax(b.cnt + 6, g_now());
}

/* Keeps the records whose members n + h_1 .. n + h_{k-1} all pass the Fermat
 * test (k_prp tested n itself). NL limbs hold the largest member. */
template <int NL>
__global__ void __launch_bounds__(256) k_tuple(const GConst g, const GBatch b)
{
    const u32 n = (u32)min(b.cnt[1], (unsigned long long)b.prim_cap);
    for (u32 i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const u64 rec = b.prim[i];
        u32 p[NL], x[NL];
        g_build<NL>(g, b, rec, p);
        bool ok = true;
        for (u32 m = 1; m < g.npat && ok; m++) {
            u64 c = g.h[m];
#pragma unroll
            for (int j = 0; j < NL; j++) {
                const u64 s = (u64)p[j] + c;
                x[j] = (u32)s;
                c = s >> 32;
            }
            ok = g_fermat<NL>(x);
        }
        if (ok) {
            const unsigned long long pos = atomicAdd(b.cnt + 2, 1ull);
            if (pos < b.cand_cap) b.cand[pos] = rec;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) atomicMax(b.cnt + 6, g_now());
}

#define G_DISPATCH(nl, F, ...)                                                  \
    switch (nl) {                                                               \
    case 1: F<1>(__VA_ARGS__); break;                                           \
    case 2: F<2>(__VA_ARGS__); break;                                           \
    case 3: F<3>(__VA_ARGS__); break;                                           \
    case 4: F<4>(__VA_ARGS__); break;                                           \
    case 5: F<5>(__VA_ARGS__); break;                                           \
    case 6: F<6>(__VA_ARGS__); break;                                           \
    case 7: F<7>(__VA_ARGS__); break;                                           \
    case 8: F<8>(__VA_ARGS__); break;                                           \
    case 9: F<9>(__VA_ARGS__); break;                                           \
    case 10: F<10>(__VA_ARGS__); break;                                         \
    default: fail("GPU: %u-limb numbers are not supported", (unsigned)(nl));    \
    }

/* --- host side --- */

/* A candidate as the host analyses it: p = P0 + a + Q*M in range `range`. */
struct GCand {
    u128 a;
    u64 Q;
    u32 range;
    u64 unit;                   /* sweep: the unit it comes from */
};

/* The analysis of one batch. done: all its candidates are analysed. */
struct GJob {
    u64 u_start, u_end;                     /* sweep: its units */
    u64 pos, surv, prp, cand;               /* the GPU's counts of the batch */
    std::vector<GCand> c;
    std::atomic<u64> hits;
    std::atomic<u32> left;
    std::atomic<bool> done;
    GJob(u64 u, u64 end) : u_start(u), u_end(end), pos(0), surv(0), prp(0), cand(0), hits(0), left(0), done(false) {}
};

struct GWork {
    GJob *job;
    u32 i0, i1;
};

/* A batch slot: stream, buffers and the batch it holds. */
struct GSlot {
    cudaStream_t st;
    cudaEvent_t ev;
    GUnit *h_units, *d_units;
    bool implicit;              /* see GBatch */
    u16 *d_ygl;
    u64 *d_surv, *d_prim, *d_cand, *h_cand;
    unsigned long long *d_cnt, *h_cnt;
    u32 surv_cap, prim_cap, cand_cap, nunits;
    bool busy;
    GJob *job;
};

static struct {
    bool dev_ready, ready;
    int sms, smem_optin;
    char name[256];
    GConst c;
    u32 nl, nl2, units_per_batch, units_implicit, stamp_q, hot_q;
    size_t smem;
    double density;
    u32 regrown;                            /* batches run again with larger lists */
    double t_busy;                          /* GPU busy seconds, completed */
    unsigned long long t_end;               /* last batch's end, GPU clock */
    GSlot slot[2];
    GUnit *h_next;                          /* hunt: next batch's units (pinned)  */
} G;

static std::mutex g_qm;
static std::condition_variable g_qcv;
static std::deque<GWork> g_q;
static bool g_qclosed;

static void gq_push(const GWork &it)
{
    {
        std::lock_guard<std::mutex> l(g_qm);
        g_q.push_back(it);
    }
    g_qcv.notify_one();
}

static void gq_close(void)
{
    {
        std::lock_guard<std::mutex> l(g_qm);
        g_qclosed = true;
    }
    g_qcv.notify_all();
}

/* Takes one work item; with wait, blocks until there is one or the queue
 * is closed and empty. */
static bool gq_pop(GWork *it, bool wait)
{
    std::unique_lock<std::mutex> l(g_qm);
    if (wait) g_qcv.wait(l, [] { return !g_q.empty() || g_qclosed; });
    if (g_q.empty()) return false;
    *it = g_q.front();
    g_q.pop_front();
    return true;
}

template <class T>
static T *gpu_upload(const T *h, size_t n)
{
    T *d;
    CUDA_OK(cudaMalloc((void **)&d, (n ? n : 1) * sizeof(T)));
    if (n) CUDA_OK(cudaMemcpy(d, h, n * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

static void gpu_device_init(void)
{
    if (G.dev_ready) return;
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) die("no CUDA device found");
    if (g_device >= n) die("--device %d: there are %d CUDA device(s)", g_device, n);
    CUDA_OK(cudaSetDevice(g_device));
    cudaDeviceProp p;
    CUDA_OK(cudaGetDeviceProperties(&p, g_device));
    snprintf(G.name, sizeof G.name, "%s", p.name);
    G.sms = p.multiProcessorCount;
    CUDA_OK(cudaDeviceGetAttribute(&G.smem_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, g_device));
    G.dev_ready = true;
}

/* CUDA's current device belongs to the calling thread, and a new thread
 * starts on device 0: memory allocated there is not valid in kernels that
 * run on device 1. Every thread that calls CUDA selects g_device first
 * (gpu_device_init(), gpu_driver()); this guards the allocations and
 * launches against one that did not. */
static void gpu_check_device(void)
{
    int d = -1;
    if (cudaGetDevice(&d) != cudaSuccess || d != g_device)
        fail("internal error: this thread uses CUDA device %d, the search runs on device %d", d, g_device);
}

static void gpu_slot_caps(GSlot *S, u32 surv, u32 prim, u32 cand)
{
    gpu_check_device();
    cudaFree(S->d_surv);
    cudaFree(S->d_prim);
    cudaFree(S->d_cand);
    cudaFreeHost(S->h_cand);
    S->surv_cap = surv;
    S->prim_cap = prim;
    S->cand_cap = cand;
    CUDA_OK(cudaMalloc((void **)&S->d_surv, (size_t)surv * sizeof(u64)));
    CUDA_OK(cudaMalloc((void **)&S->d_prim, (size_t)prim * sizeof(u64)));
    CUDA_OK(cudaMalloc((void **)&S->d_cand, (size_t)cand * sizeof(u64)));
    CUDA_OK(cudaMallocHost((void **)&S->h_cand, (size_t)cand * sizeof(u64)));
}

/*
 * Sieve limit when --deep-sieve is not given, from the optimum measured on
 * an RTX 5090: sieving deeper pays when a Fermat test costs more (more
 * limbs) or when more positions survive (lower depth). Near the optimum a
 * factor of 1.5 either way costs only a few percent.
 */
static u32 gpu_auto_sieve_limit(int bits, int depth)
{
    const int nl = (bits + 31) / 32;
    if (nl >= 5) return 4000;
    if (depth <= 13 || (depth <= 16 && nl >= 4)) return 2500;
    return 1500;
}

/* Bytes of a stamp pattern of prime q with entries of fmt = 128, 64 or 32
 * positions: q entries and the G_ENT/fmt - 1 that a lane reads past them. */
static size_t gpu_pat_bytes(u32 q, int fmt)
{
    return (size_t)(q + G_ENT / fmt - 1) * (fmt / 8);
}

/* Appends the pattern of a prime to img. bad[y]: positions x with
 * (offset + x) mod q = y are bad. Bit b of entry m is the keep-bit of the
 * offset residue (fmt * m + b) mod q. */
static void gpu_pat_build(std::vector<u32> *img, const std::vector<u8> &bad, u32 q, int fmt)
{
    const u32 words = fmt / 32, entries = q + G_ENT / fmt - 1;
    for (u32 m = 0; m < entries; m++)
        for (u32 w = 0; w < words; w++) {
            u32 word = G_FULL;
            for (u32 bt = 0; bt < 32; bt++)
                if (bad[((u64)fmt * m + 32 * w + bt) % q]) word &= ~(1u << bt);
            img->push_back(word);
        }
}

/* Builds the GPU tables and batch slots for the search setup_search() made. */
static void gpu_setup(void)
{
    const engine_t *E = &g_eng;
    gpu_device_init();
    const u32 nsp = E->nsp;
    u64 segq_max = 0;
    int bits_max = 0;
    for (int r = 0; r < g_nranges; r++) {
        if (g_ranges[r].segq > segq_max) segq_max = g_ranges[r].segq;
        if (g_ranges[r].bits > bits_max) bits_max = g_ranges[r].bits;
    }
    for (u32 i = 1; i < nsp; i++)
        if (E->q[i] <= E->q[i - 1]) die("GPU: sieve primes out of order");
    if (nsp && E->q[nsp - 1] > G_Q_MAX) die("GPU: sieve primes above %u are not supported", G_Q_MAX);
    if (segq_max > G_SEGQ_MAX) die("GPU: segments above 2^17 positions (lower --seg-words)");
    if (E->n_inner > (1u << G_K_BITS)) die("GPU: %u lattice lines (at most 2^20)", E->n_inner);
    G.nl = (u32)(bits_max + 31) / 32;
    G.nl2 = (u32)(bits_max + 1 + 31) / 32;      /* n + h_i < 2^bits + 256 */
    if (G.nl2 > G_NL_MAX) die("GPU: numbers above %d bits are not supported", 32 * G_NL_MAX - 1);

    /* Bad residues of each prime, as engine_init(): position x is bad for q
     * when (offset + x) mod q is f * M^-1 for a forbidden residue f. */
    std::vector<GPrime> pr(nsp);
    std::vector<std::vector<u8>> badv(nsp);
    std::vector<u8> forb;
    double dens = 1;
    for (u32 i = 0; i < nsp; i++) {
        const u32 q = E->q[i];
        forb.assign(q, 0);
        badv[i].assign(q, 0);
        forbidden_residues(q, E->tup, forb.data());
        const u32 minv = invmod_u32(mod_u128(E->M, q), q);
        u32 nbad = 0;
        for (u32 f = 0; f < q; f++)
            if (forb[f]) {
                badv[i][(u64)f * minv % q] = 1;
                nbad++;
            }
        dens *= (double)(q - nbad) / q;
        pr[i].q = q;
        pr[i].fm = (u32)((UINT64_C(1) << 32) / q);
        pr[i].ci = (u32)((u64)mod_u128(E->einner, q) * minv % q);       /* c; stamped primes: set below */
        pr[i].off = 0;
    }
    G.density = dens;
    /* Line k of a group: a = a_prefix + Dinner[k], Dinner[k] = res_k * e - t_k * M,
     * so its offset for prime q is res_k * c - t_k (mod q). */
    std::vector<u32> lres(E->n_inner), ltk(E->n_inner);
    for (u32 k = 0; k < E->n_inner; k++) {
        lres[k] = E->lat_res[E->inner][k];
        ltk[k] = (u32)((E->einner * lres[k]) / E->M);
        if (E->einner * lres[k] - (u128)ltk[k] * E->M != E->Dinner[k] || lres[k] > 255 || ltk[k] > 255)
            die("internal error: line %u is not res * e - t * M", k);
        for (u32 i = 0; i < nsp; i++)
            if (((u64)lres[k] * pr[i].ci + (u64)E->q[i] * 256 - ltk[k]) % E->q[i] != E->d_inner[(size_t)k * nsp + i])
                die("internal error: offset of line %u for prime %u", k, E->q[i]);
    }

    /* Shared memory plan. Constant part: stamp patterns, stamped prime
     * parameters, the stamped offsets of every line, the hot listed primes'
     * parameters and bitmaps, the line table. Then each warp's unit offsets
     * (stamped primes twice: lines without and with a wrap; hot primes),
     * line masks and position list. The cold listed primes stay in global
     * memory. When the plan does not fit, the hot primes shrink first, then
     * the stamped ones. */
    auto al16 = [](size_t x) { return (x + 15) & ~(size_t)15; };
    u32 nstamp = 0;
    while (nstamp < nsp && E->q[nstamp] <= C.stamp_limit) nstamp++;
    nstamp &= ~1u;                              /* the sieve takes pairs */
    u32 nhot = 0;
    while (nstamp + nhot < nsp && E->q[nstamp + nhot] <= C.hot_limit) nhot++;
    u32 n128 = 0, n64 = 0, nyw = 0;
    std::vector<size_t> bmoff(nsp + 1, 0);      /* listed bitmaps, in words */
    for (;;) {
        for (u32 i = 0; i < nsp; i++) bmoff[i + 1] = bmoff[i] + (i < nstamp ? 0 : ((E->q[i] - 1) >> 5) + 2);
        nyw = (2 * nstamp + nhot + 7) & ~7u;
        const size_t used = al16((size_t)nstamp * 8) + al16((size_t)E->n_inner * nstamp * 2) +
                            al16((size_t)nhot * 16) + al16(bmoff[nstamp + nhot] * 4) + al16((size_t)E->n_inner * 2) +
                            al16((size_t)G_WARPS * nyw * 2) + al16((size_t)G_WARPS * sizeof(GWarp)) +
                            (size_t)G_WARPS * G_NARROW * sizeof(u32) + 64;
        /* Entry formats: the first n128 primes 128-bit, the next n64 64-bit,
         * the others 32-bit. A lane reads G_ENT/F entries per prime, and
         * measured on RTX 50 cards a stamped prime with 128-bit entries costs
         * less than a listed one, with narrower entries more. So unless
         * --fmt128/--fmt64 say otherwise every stamped prime gets 128-bit
         * entries, and the plan fits when their patterns do. */
        bool found = false;
        if (used <= (size_t)G.smem_optin) {
            const size_t budget = (size_t)G.smem_optin - used;
            const u32 a = C.fmt128 >= 0 ? std::min<u32>((u32)C.fmt128 & ~1u, nstamp) : nstamp;
            const u32 bb = C.fmt64 >= 0 ? std::min<u32>((u32)C.fmt64 & ~1u, nstamp - a) : C.fmt128 >= 0 ? nstamp - a : 0;
            size_t bytes = 0;
            for (u32 i = 0; i < nstamp; i++) bytes += gpu_pat_bytes(E->q[i], i < a ? 128 : i < a + bb ? 64 : 32);
            if (al16(bytes) + 32 <= budget) {
                n128 = a;
                n64 = bb;
                found = true;
            }
        }
        if (found) break;
        /* Too large: the stamped primes above the smallest hot ones go first
         * (down to --stamp-floor), then the hot primes, then the rest. */
        if (nstamp && E->q[nstamp - 1] > C.stamp_floor) {
            nstamp -= 2;
            while (nstamp + nhot < nsp && E->q[nstamp + nhot] <= C.hot_limit) nhot++;
        } else if (nhot) nhot--;
        else if (nstamp) nstamp -= 2;
        else die("GPU: the sieve tables do not fit in %d bytes of shared memory", G.smem_optin);
    }
    const u32 nhe = nstamp + nhot;
    G.stamp_q = nstamp ? E->q[nstamp - 1] : 0;
    G.hot_q = nhot ? E->q[nhe - 1] : 0;

    /* The constant image. Pattern offsets count entries of their own format
     * from the start of that format's area. */
    std::vector<u32> img, bm;
    std::vector<u32> poff(nstamp);
    for (u32 i = 0; i < nstamp; i++) {
        const u32 fmt = i < n128 ? 128 : i < n128 + n64 ? 64 : 32;
        pr[i].ci = invmod_u32(fmt % E->q[i], E->q[i]);
    }
    GConst &c = G.c;
    memset(&c, 0, sizeof c);
    auto pad16 = [&img]() { while (img.size() & 3) img.push_back(0); };
    for (u32 i = 0; i < n128; i++) {
        poff[i] = (u32)(img.size() / 4);
        gpu_pat_build(&img, badv[i], E->q[i], 128);
    }
    pad16();
    c.sm_p64 = (u32)(img.size() * 4);
    for (u32 i = n128; i < n128 + n64; i++) {
        poff[i] = (u32)((img.size() * 4 - c.sm_p64) / 8);
        gpu_pat_build(&img, badv[i], E->q[i], 64);
    }
    pad16();
    c.sm_p32 = (u32)(img.size() * 4);
    for (u32 i = n128 + n64; i < nstamp; i++) {
        poff[i] = (u32)((img.size() * 4 - c.sm_p32) / 4);
        gpu_pat_build(&img, badv[i], E->q[i], 32);
    }
    pad16();
    c.sm_sp = (u32)(img.size() * 4);
    for (u32 i = 0; i < nstamp; i++) {
        if (poff[i] >= 65536) die("GPU: stamp pattern offset out of range");
        img.push_back(E->q[i] | poff[i] << 16);
        img.push_back((u32)(((UINT64_C(1) << 32) + E->q[i] - 1) / E->q[i]));       /* ceil: exact, see above */
    }
    pad16();
    c.sm_ds = (u32)(img.size() * 4);         /* line offsets as entry numbers: times F^-1 */
    for (u32 k = 0; k < E->n_inner; k++)
        for (u32 i = 0; i < nstamp; i += 2) {
            const u32 d0 = (u32)((u64)E->d_inner[(size_t)k * nsp + i] * pr[i].ci % E->q[i]);
            const u32 d1 = (u32)((u64)E->d_inner[(size_t)k * nsp + i + 1] * pr[i + 1].ci % E->q[i + 1]);
            img.push_back(d0 | d1 << 16);
        }
    pad16();
    /* Listed bitmaps: bit b of word m is set when (32m+b) mod q is bad. The
     * hot primes' bitmaps come first and are also copied to shared memory. */
    for (u32 i = nstamp; i < nsp; i++) {
        const u32 q = E->q[i];
        pr[i].off = (u32)bm.size();
        const u32 nw = ((q - 1) >> 5) + 2;
        for (u32 m = 0; m < nw; m++) {
            u32 word = 0;
            for (u32 bt = 0; bt < 32; bt++)
                if (badv[i][(32 * (u64)m + bt) % q]) word |= 1u << bt;
            bm.push_back(word);
        }
    }
    c.sm_lp = (u32)(img.size() * 4);
    for (u32 i = nstamp; i < nhe; i++) {
        img.push_back(pr[i].q);
        img.push_back(pr[i].fm);
        img.push_back(pr[i].ci);
        img.push_back(pr[i].off);
    }
    c.sm_bm = (u32)(img.size() * 4);
    img.insert(img.end(), bm.begin(), bm.begin() + (ptrdiff_t)bmoff[nhe]);
    pad16();
    c.sm_lt = (u32)(img.size() * 4);
    for (u32 k = 0; k < E->n_inner; k += 2)
        img.push_back((lres[k] | ltk[k] << 8) | (k + 1 < E->n_inner ? (lres[k + 1] | ltk[k + 1] << 8) << 16 : 0));
    pad16();
    c.sm_words = (u32)img.size();
    c.sm_yw = (u32)al16(img.size() * 4);
    c.sm_gw = c.sm_yw + (u32)al16((size_t)G_WARPS * nyw * 2);
    c.sm_st = c.sm_gw + (u32)al16((size_t)G_WARPS * sizeof(GWarp));
    G.smem = c.sm_st + (size_t)G_WARPS * G_NARROW * sizeof(u32);
    if (G.smem > (size_t)G.smem_optin) die("GPU: shared memory plan too large (%zu bytes)", G.smem);

    const u32 rows = E->nvar ? (u32)(E->var_row[E->nvar - 1] + E->var_cnt[E->nvar - 1]) : 0;
    if (rows > 65535) die("GPU: lattice too large (%u digit rows)", rows);
    std::vector<u16> dconst(nsp), dvar((size_t)rows * nsp), dinq((size_t)E->n_inner * nsp),
        qb((size_t)g_nranges * nsp);
    for (u32 i = 0; i < nsp; i++) dconst[i] = (u16)E->d_const[i];
    for (size_t j = 0; j < dvar.size(); j++) dvar[j] = (u16)E->d_var[j];
    for (size_t j = 0; j < dinq.size(); j++) dinq[j] = (u16)E->d_inner[j];
    for (int r = 0; r < g_nranges; r++)
        for (u32 i = 0; i < nsp; i++) qb[(size_t)r * nsp + i] = (u16)g_ranges[r].qb_mod[i];
    std::vector<u64> dinner(2 * (size_t)E->n_inner);
    for (u32 k = 0; k < E->n_inner; k++) {
        dinner[2 * k] = (u64)E->Dinner[k];
        dinner[2 * k + 1] = (u64)(E->Dinner[k] >> 64);
    }
    std::vector<u64> dvard(2 * (size_t)(rows ? rows : 1));
    for (int v = 0; v < E->nvar; v++) {
        c.vcnt[v] = (u16)E->var_cnt[v];
        c.vrow[v] = (u16)E->var_row[v];
        for (u32 d = 0; d < E->var_cnt[v]; d++) {
            dvard[2 * (size_t)(E->var_row[v] + d)] = (u64)E->Dvar[v][d];
            dvard[2 * (size_t)(E->var_row[v] + d) + 1] = (u64)(E->Dvar[v][d] >> 64);
        }
    }
    c.dconst_lo = (u64)E->Dconst;
    c.dconst_hi = (u64)(E->Dconst >> 64);
    std::vector<GRange> rg(g_nranges);
    u32 spu = 1;
    for (int r = 0; r < g_nranges; r++) {
        const range_t *R = &g_ranges[r];
        GRange &D = rg[r];
        memset(&D, 0, sizeof D);
        D.rem_lo = (u64)R->rem;
        D.rem_hi = (u64)(R->rem >> 64);
        D.hrem_lo = (u64)R->hrem;
        D.hrem_hi = (u64)(R->hrem >> 64);
        D.nq = R->nq;
        D.segq = R->segq;
        D.ne = (u32)((R->segq + G_ENT - 1) / G_ENT);
        D.magic_e = D.ne == 1 ? 0 : (u32)(((UINT64_C(1) << 32) + D.ne - 1) / D.ne);
        D.tpu = E->n_inner * D.ne;
        if ((D.tpu + 31) / 32 > spu) spu = (D.tpu + 31) / 32;
        if (mpz_sizeinbase(R->P0, 2) > 32 * G_NL_MAX) die("GPU: range base too large");
        size_t cnt = 0;
        mpz_export(D.P0, &cnt, -1, sizeof(u32), 0, 0, R->P0);
    }
    c.pr = gpu_upload(pr.data(), pr.size());
    c.sm_init = gpu_upload(img.data(), img.size());
    c.bm = gpu_upload(bm.data(), bm.size());
    c.dconst = gpu_upload(dconst.data(), dconst.size());
    c.dvar = gpu_upload(dvar.data(), dvar.size());
    c.dinq = gpu_upload(dinq.data(), dinq.size());
    c.qb = gpu_upload(qb.data(), qb.size());
    c.dinner = gpu_upload(dinner.data(), dinner.size());
    c.dvard = gpu_upload(dvard.data(), dvard.size());
    c.ranges = gpu_upload(rg.data(), rg.size());
    c.nsp = nsp;
    c.nstamp = nstamp;
    c.nhe = nhe;
    c.n128 = n128;
    c.n64 = n64;
    c.nvar = (u32)E->nvar;
    c.n_inner = E->n_inner;
    c.nyw = nyw;
    c.spu = spu;
    c.ipu = (spu + G_ITEM - 1) / G_ITEM;
    c.npat = (u32)E->tup->k;
    for (int t = 0; t < E->tup->k; t++) c.h[t] = (u32)E->tup->offsets[t];
    c.M_lo = (u64)E->M;
    c.M_hi = (u64)(E->M >> 64);
    for (int t = 0; t < 4; t++) c.Mw[t] = (u32)(E->M >> (32 * t));
    CUDA_OK(cudaFuncSetAttribute(k_sieve, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)G.smem));

    /* Batches of about 2^36 positions and at most about 4M survivors. */
    const double per_unit = (double)E->n_inner * (double)segq_max;
    double target = 6.9e10;
    if (target * dens > 4e6) target = 4e6 / dens;
    double units = floor(target / per_unit);
    if (units < 1) units = 1;
    /* Batches whose units the GPU derives itself (see GBatch) can hold more. */
    double units_i = units < (double)(1u << 22) ? units : (double)(1u << 22);
    if (units > G_UNITS_MAX) units = G_UNITS_MAX;
    for (double *x : {&units, &units_i}) {
        if ((double)c.ipu * *x > 4e9) *x = floor(4e9 / c.ipu);
        if (C.batch_units && *x > C.batch_units) *x = C.batch_units;
        if (C.sequential && *x > (double)(g_total_units - g_first_unit)) *x = (double)(g_total_units - g_first_unit);
    }
    G.units_implicit = (u32)units_i;
    /* A hunt in a small range would draw the same units many times in one
     * batch: cap the batch at the number of units (nunits 0: too many). */
    if (!C.sequential) {
        double all = 0;
        for (int r = 0; r < g_nranges; r++)
            all += g_ranges[r].nunits ? (double)g_ranges[r].nunits : 1e30;
        if (units > all) units = all;
    }
    G.units_per_batch = (u32)units;
    const double expect = (units_i > units ? units_i : units) * per_unit * dens;
    const u32 cap = (u32)fmin(expect * 1.5 + 65536, 1e9);
    for (int s = 0; s < 2; s++) {
        GSlot *S = &G.slot[s];
        memset(S, 0, sizeof *S);
        CUDA_OK(cudaStreamCreateWithFlags(&S->st, cudaStreamNonBlocking));
        CUDA_OK(cudaEventCreateWithFlags(&S->ev, cudaEventBlockingSync | cudaEventDisableTiming));
        CUDA_OK(cudaMallocHost((void **)&S->h_units, (size_t)G.units_per_batch * sizeof(GUnit)));
        CUDA_OK(cudaMalloc((void **)&S->d_units, (size_t)G.units_per_batch * sizeof(GUnit)));
        CUDA_OK(cudaMallocHost((void **)&S->h_cnt, G_NCNT * sizeof(unsigned long long)));
        CUDA_OK(cudaMalloc((void **)&S->d_cnt, G_NCNT * sizeof(unsigned long long)));
        CUDA_OK(cudaMalloc((void **)&S->d_ygl, (size_t)G.sms * G_WARPS * (nsp - nhe + 1) * sizeof(u16)));
        gpu_slot_caps(S, cap, cap, 65536);
    }
    CUDA_OK(cudaMallocHost((void **)&G.h_next, (size_t)G.units_per_batch * sizeof(GUnit)));
    G.ready = true;
}

static void gpu_teardown(void)
{
    if (!G.ready) return;
    for (int s = 0; s < 2; s++) {
        GSlot *S = &G.slot[s];
        cudaStreamDestroy(S->st);
        cudaEventDestroy(S->ev);
        cudaFreeHost(S->h_units);
        cudaFree(S->d_units);
        cudaFreeHost(S->h_cnt);
        cudaFree(S->d_cnt);
        cudaFree(S->d_ygl);
        cudaFree(S->d_surv);
        cudaFree(S->d_prim);
        cudaFree(S->d_cand);
        cudaFreeHost(S->h_cand);
        memset(S, 0, sizeof *S);
    }
    cudaFreeHost(G.h_next);
    G.h_next = NULL;
    cudaFree((void *)G.c.pr);
    cudaFree((void *)G.c.sm_init);
    cudaFree((void *)G.c.bm);
    cudaFree((void *)G.c.dconst);
    cudaFree((void *)G.c.dvar);
    cudaFree((void *)G.c.dinq);
    cudaFree((void *)G.c.qb);
    cudaFree((void *)G.c.dinner);
    cudaFree((void *)G.c.dvard);
    cudaFree((void *)G.c.ranges);
    memset(&G.c, 0, sizeof G.c);
    G.ready = false;
}

static void gpu_print_setup(void)
{
    if (!G.ready) return;
    printf("GPU: %s (device %d, %d SMs) | sieve primes: %u stamped (to %u; %u/%u/%u with 128/64/32-bit "
           "entries), %u listed (%u hot, to %u) | shared %zu of %d bytes | %u units/batch\n",
           G.name, g_device, G.sms, G.c.nstamp, G.stamp_q, G.c.n128, G.c.n64, G.c.nstamp - G.c.n128 - G.c.n64,
           G.c.nsp - G.c.nstamp, G.c.nhe - G.c.nstamp, G.hot_q, G.smem, G.smem_optin,
           C.sequential && g_ranges[0].nseg == 1 ? G.units_implicit : G.units_per_batch);
}

/* GPU busy time of the completed batches against the run's wall time. */
static void gpu_print_times(double wall)
{
    if (!G.ready || wall <= 0) return;
    printf("GPU: busy %.0f%% of wall | %u batch(es) run again with larger lists\n", 100.0 * G.t_busy / wall,
           G.regrown);
}

/* The unit with digits dig and segment s, as group_offsets() builds it. */
static void gpu_unit(GUnit *u, const u32 *dig, u64 s, u32 range)
{
    const engine_t *E = &g_eng;
    u128 a = E->Dconst;
    u32 wraps = 0;
    memset(u, 0, sizeof *u);
    for (int v = 0; v < E->nvar; v++) {
        a += E->Dvar[v][dig[v]];
        if (a >= E->M) {
            a -= E->M;
            wraps++;
        }
        u->rows[v] = (u16)(E->var_row[v] + dig[v]);
    }
    u->a_lo = (u64)a;
    u->a_hi = (u64)(a >> 64);
    u->s = s;
    u->range = range;
    u->wraps = wraps;
}

/* The units of a sweep come in group order: the next group's digits follow by
 * one mixed-radix step, and its a_prefix by one digit's difference. */
struct GUnitGen {
    bool have;
    u64 grp;
    u32 dig[MAX_LAT];
    GUnit u;                                /* the group's unit, segment 0 */
};

static void gpu_group(GUnitGen *gen, u64 grp)
{
    const engine_t *E = &g_eng;
    if (gen->have && grp == gen->grp + 1) {
        u128 a = (u128)gen->u.a_hi << 64 | gen->u.a_lo;
        u32 wraps = gen->u.wraps;
        for (int v = 0; v < E->nvar; v++) {
            const u32 old = gen->dig[v];
            const u32 nw = old + 1 == E->var_cnt[v] ? 0 : old + 1;
            gen->dig[v] = nw;
            a += E->Dvar[v][nw];
            if (a >= E->Dvar[v][old]) {
                a -= E->Dvar[v][old];
                if (a >= E->M) {
                    a -= E->M;
                    wraps++;
                }
            } else {
                a += E->M - E->Dvar[v][old];
                wraps--;
            }
            gen->u.rows[v] = (u16)(E->var_row[v] + nw);
            if (nw) break;
        }
        gen->u.a_lo = (u64)a;
        gen->u.a_hi = (u64)(a >> 64);
        gen->u.wraps = wraps;
        if ((grp & 0xffff) == 0x1234) {         /* spot check against the direct form */
            GUnit ref;
            u32 d2[MAX_LAT];
            group_digits(E, grp, d2);
            gpu_unit(&ref, d2, 0, 0);
            if (memcmp(&ref, &gen->u, sizeof ref)) fail("internal error: unit stepping went wrong at group %" PRIu64, grp);
        }
    } else {
        group_digits(E, grp, gen->dig);
        gpu_unit(&gen->u, gen->dig, 0, 0);
    }
    gen->have = true;
    gen->grp = grp;
}

/* The units [u0, u1) of a sweep, in order. */
static void gpu_fill(GUnitGen *gen, u64 u0, u64 u1, u64 nseg, GUnit *out)
{
    for (u64 u = u0; u < u1; u++) {
        const u64 grp = nseg == 1 ? u : u / nseg;
        if (!gen->have || grp != gen->grp) gpu_group(gen, grp);
        *out = gen->u;
        out->s = u - grp * nseg;
        out++;
    }
}

template <int NL>
static void gpu_launch_prp(const GBatch &b, cudaStream_t st)
{
    k_prp<NL><<<G.sms * 4, 256, 0, st>>>(G.c, b);
}

template <int NL>
static void gpu_launch_tuple(const GBatch &b, cudaStream_t st)
{
    k_tuple<NL><<<G.sms * 4, 256, 0, st>>>(G.c, b);
}

static void gpu_launch(GSlot *S)
{
    gpu_check_device();
    GBatch b;
    b.units = S->d_units;
    b.implicit = S->implicit;
    b.nunits = S->nunits;
    b.surv_cap = S->surv_cap;
    b.prim_cap = S->prim_cap;
    b.cand_cap = S->cand_cap;
    b.surv = S->d_surv;
    b.prim = S->d_prim;
    b.cand = S->d_cand;
    b.ygl = S->d_ygl;
    b.cnt = S->d_cnt;
    CUDA_OK(cudaMemcpyAsync(S->d_units, S->h_units, (size_t)(S->implicit ? 1 : S->nunits) * sizeof(GUnit),
                            cudaMemcpyHostToDevice, S->st));
    CUDA_OK(cudaMemsetAsync(S->d_cnt, 0, G_NCNT * sizeof(unsigned long long), S->st));
    k_sieve<<<G.sms, G_THREADS, G.smem, S->st>>>(G.c, b);
    if (!C.sieve_only) {
        G_DISPATCH(G.nl, gpu_launch_prp, b, S->st);
        G_DISPATCH(G.nl2, gpu_launch_tuple, b, S->st);
    }
    CUDA_OK(cudaGetLastError());
    CUDA_OK(cudaMemcpyAsync(S->h_cnt, S->d_cnt, G_NCNT * sizeof(unsigned long long), cudaMemcpyDeviceToHost,
                            S->st));
    CUDA_OK(cudaEventRecord(S->ev, S->st));
}

/* Waits for the slot's batch; if a list overflowed, grows it and reruns. */
static void gpu_wait(GSlot *S)
{
    for (;;) {
        CUDA_OK(cudaEventSynchronize(S->ev));
        const unsigned long long *n = S->h_cnt;
        if (n[0] <= S->surv_cap && n[1] <= S->prim_cap && n[2] <= S->cand_cap) {
            /* Busy time: the union of the batches' spans on the GPU clock
             * (the two slots overlap). */
            const unsigned long long s0 = ~n[4], end = n[6] > n[5] ? n[6] : n[5];
            const unsigned long long from = s0 > G.t_end ? s0 : G.t_end;
            if (end > from) G.t_busy += (end - from) * 1e-9;
            if (end > G.t_end) G.t_end = end;
            return;
        }
        if (n[0] > 1000000000ull) fail("GPU: %llu survivors in one batch", n[0]);
        G.regrown++;
        u32 sc = S->surv_cap, pc = S->prim_cap, cc = S->cand_cap;
        if (n[0] > sc) sc = (u32)(n[0] + n[0] / 4 + 4096);
        if (n[1] > pc || pc < sc) pc = sc;
        if (n[2] > cc) cc = (u32)(n[2] + n[2] / 4 + 4096);
        gpu_slot_caps(S, sc, pc, cc);
        gpu_launch(S);
    }
}

/* The host's exact path for one candidate: n = P0 + a + Q*M, then GMP. */
static bool gpu_analyze(worker_t *w, const GCand &c)
{
    const range_t *R = &g_ranges[c.range];
    mpz_set_u128(w->p, c.a);
    mpz_addmul_ui(w->p, g_eng.Mz, (unsigned long)c.Q);
    mpz_add(w->p, w->p, R->P0);
    w->unit = c.unit;
    return analyze_candidate(w, R);
}

static void gpu_work(worker_t *w, const GWork &it)
{
    u64 hits = 0;
    for (u32 i = it.i0; i < it.i1; i++) hits += gpu_analyze(w, it.job->c[i]);
    if (hits) it.job->hits.fetch_add(hits);
    g_progress.fetch_add(1, std::memory_order_relaxed);
    if (it.job->left.fetch_sub(1) == 1) it.job->done = true;
}

/* Collects the slot's batch: counters, then its candidates to the queue. */
static void gpu_collect(worker_t *w, GSlot *S)
{
    gpu_wait(S);
    const unsigned long long *n = S->h_cnt;
    const u32 nc = (u32)n[2];
    GJob *job = S->job;
    if (nc) {
        CUDA_OK(cudaMemcpy(S->h_cand, S->d_cand, (size_t)nc * sizeof(u64), cudaMemcpyDeviceToHost));
        job->c.resize(nc);
        for (u32 i = 0; i < nc; i++) {
            const u64 rec = S->h_cand[i];
            const u32 k = (u32)(rec >> 20) & 0xfffffu;
            GCand &cd = job->c[i];
            cd.unit = job->u_start + (rec >> 40);
            if (S->implicit) {              /* unit = group, one segment */
                u32 dig[MAX_LAT];
                group_digits(&g_eng, cd.unit, dig);
                cd.a = engine_line(&g_eng, dig, k);
                cd.Q = rec & 0xfffffu;
                cd.range = 0;
            } else {
                const GUnit *u = &S->h_units[rec >> 40];
                cd.a = ((u128)u->a_hi << 64 | u->a_lo) + g_eng.Dinner[k];
                if (cd.a >= g_eng.M) cd.a -= g_eng.M;
                cd.Q = u->s * g_ranges[u->range].segq + (rec & 0xfffffu);
                cd.range = u->range;
            }
        }
    }
    w->units += S->nunits;
    w->qpoints += n[3];
    w->survivors += n[0];
    w->prps += n[1];
    w->cands += n[2];
    worker_publish(w);
    g_progress.fetch_add(1, std::memory_order_relaxed);
    job->pos = n[3];
    job->surv = n[0];
    job->prp = n[1];
    job->cand = n[2];
    S->busy = false;
    if (!nc) {
        job->done = true;
        return;
    }
    const u32 per = 16;
    job->left = (nc + per - 1) / per;
    for (u32 i = 0; i < nc; i += per) gq_push(GWork{job, i, i + per < nc ? i + per : nc});
}

/* Drops the finished batches at the front. A sweep's counts take them in
 * before the caller moves its inflight mark past them. */
static void gpu_retire(std::deque<GJob *> *out)
{
    while (!out->empty() && out->front()->done) {
        const GJob *j = out->front();
        if (C.sequential) tally_add(j->u_end, j->pos, j->surv, j->prp, j->cand, j->hits.load());
        delete j;
        out->pop_front();
    }
}

/*
 * The GPU driver (worker 0): fills a slot with the next units, launches it,
 * and collects the other slot while the GPU works. In a sweep its inflight
 * is the first unit of the oldest batch not yet fully analysed.
 */
static void *gpu_driver(void *arg)
{
    worker_t *w = (worker_t *)arg;
    CUDA_OK(cudaSetDevice(g_device));       /* per thread: see gpu_check_device() */
    std::deque<GJob *> out;                 /* launched batches, oldest first */
    u32 collected = 0;
    const range_t *R0 = &g_ranges[0];
    u32 dig[MAX_LAT];
    GUnitGen gen;
    memset(&gen, 0, sizeof gen);
    bool more = true, drawn = false;
    int cur = 0;
    for (;;) {
        GSlot *S = &G.slot[cur];
        /* A hunt draws the next batch's units before it waits for the GPU:
         * drawing takes up to ~15% of a batch's GPU time (short lines, many
         * units) and would otherwise leave the GPU idle. */
        if (!C.sequential && more && !drawn && !atomic_load(&g_stop)) {
            for (u32 n = 0; n < G.units_per_batch; n++) {
                const range_t *R = pick_range(w);
                random_digits(&g_eng, w->rng, dig);
                gpu_unit(&G.h_next[n], dig, rng_below(w->rng, R->nseg), (u32)(R - g_ranges));
            }
            drawn = true;
        }
        if (S->busy) {
            gpu_collect(w, S);
            if (C.fault_kind && ++collected == C.fault_after) {     /* --test-fault */
                if (C.fault_kind == 1) fail("test fault after %u batches (--test-fault)", collected);
                for (;;) sleep_sec(1);                              /* as a GPU call that never returns */
            }
        }
        gpu_retire(&out);
        if (C.sequential) atomic_store(&w->inflight, out.empty() ? UINT64_MAX : out.front()->u_start);
        /* Backpressure: launch only while at most one collected batch still
         * waits for analysis, so the queue stays short and a stop (time
         * limit, signal) takes effect at once. The driver helps meanwhile. */
        while (more && !atomic_load(&g_stop)) {
            size_t waiting = 0;
            for (const GJob *j : out) waiting += !j->done;
            if (G.slot[cur ^ 1].busy) waiting--;    /* its batch is on the GPU */
            if (waiting < 2) break;
            GWork it;
            if (gq_pop(&it, false)) gpu_work(w, it);
            else sleep_sec(0.0002);
        }
        if (more && atomic_load(&g_stop)) more = false;
        if (more) {
            u32 n = 0;
            if (C.sequential) {
                const u64 start = atomic_load(&g_next_unit);
                if (start >= g_total_units) {
                    more = false;
                } else {
                    /* One-segment lines: the GPU steps from the first unit. */
                    const bool implicit = R0->nseg == 1;
                    const u64 upb = implicit ? G.units_implicit : G.units_per_batch;
                    const u64 end = start + upb < g_total_units ? start + upb : g_total_units;
                    if (implicit) {
                        group_digits(&g_eng, start, dig);
                        gpu_unit(&S->h_units[0], dig, 0, 0);
                    } else {
                        gpu_fill(&gen, start, end, R0->nseg, S->h_units);
                    }
                    S->implicit = implicit;
                    n = (u32)(end - start);
                    out.push_back(new GJob(start, end));
                    /* Lower inflight before the units leave g_next_unit. */
                    atomic_store(&w->inflight, out.front()->u_start);
                    atomic_store(&g_next_unit, end);
                }
            } else if (drawn) {
                /* S's batch is collected, so its unit buffer is free. */
                std::swap(S->h_units, G.h_next);
                S->implicit = false;
                drawn = false;
                n = G.units_per_batch;
                out.push_back(new GJob(0, 0));
            }
            if (n) {
                S->nunits = n;
                S->job = out.back();
                gpu_launch(S);
                S->busy = true;
            }
        }
        if (!more && !G.slot[0].busy && !G.slot[1].busy) break;
        cur ^= 1;
    }
    gq_close();
    /* Help the analysts finish, then report everything launched as done. */
    for (;;) {
        gpu_retire(&out);
        if (out.empty()) break;
        GWork it;
        if (gq_pop(&it, false)) gpu_work(w, it);
        else sleep_sec(0.001);
    }
    atomic_store(&w->inflight, UINT64_MAX);
    atomic_fetch_sub(&g_running, 1);
    return NULL;
}

/* Analysis thread: runs the exact host path on queued candidates. */
static void *gpu_analyst(void *arg)
{
    worker_t *w = (worker_t *)arg;
    GWork it;
    while (gq_pop(&it, true)) gpu_work(w, it);
    atomic_fetch_sub(&g_running, 1);
    return NULL;
}

/* Runs the search: worker 0 drives the GPU, the others analyse. Returns
 * true when a sweep finished its range. */
static bool run_workers(void)
{
    if (!G.ready) die("GPU not set up");
    atomic_store(&g_stop, false);
    g_signal = 0;
    g_qclosed = false;
    if (C.sequential) {
        tally_t t = g_tally_base;
        t.end = g_resume_from;
        tally_reset(t);
    }
    atomic_store(&g_running, g_nworkers);
    for (int i = 0; i < g_nworkers; i++) {
        if (pthread_create(&g_workers[i].thread, NULL, i == 0 ? gpu_driver : gpu_analyst, &g_workers[i]) != 0)
            fail("cannot start thread %d", i);
    }
    double t0 = now_sec(), last_report = t0, last_ckpt = t0, last_move = t0;
    u64 moved = g_progress.load();
    while (atomic_load(&g_running) > 0) {
        sleep_sec(0.05);
        double t = now_sec();
        /* Watchdog. Batches take milliseconds to seconds; when none ends and
         * no candidate is analysed for this long, a GPU call hangs. Failing
         * loses nothing (the checkpoint is safe) and lets a scheduler retry. */
        const u64 now_moved = g_progress.load(std::memory_order_relaxed);
        if (now_moved != moved) {
            moved = now_moved;
            last_move = t;
        } else if (C.stall_timeout > 0 && t - last_move > C.stall_timeout) {
            fail("no progress for %.0f s (--stall-timeout): the GPU or its driver seems to hang. "
                 "The checkpoint keeps the last safe state", t - last_move);
        }
        if (g_signal && !atomic_load(&g_stop)) {
            atomic_store(&g_stop, true);
            if (!g_collect) fprintf(stderr, "\nstopping (signal); finishing current units...\n");
        }
        if (C.time_limit > 0 && t - t0 >= C.time_limit) atomic_store(&g_stop, true);
        if (!C.quiet && !g_collect && C.report > 0 && t - last_report >= C.report) {
            print_status(t - t0);
            last_report = t;
        }
        if (C.sequential) sweep_tick(t, &last_ckpt);
    }
    for (int i = 0; i < g_nworkers; i++) pthread_join(g_workers[i].thread, NULL);
    return C.sequential && sweep_low_water() >= g_total_units;
}

/* Builds engine, ranges and workers for the current configuration. */
static void setup_search(void)
{
    /* Ranges: one band with an optional prefix, an explicit [lo, hi), or
     * (hunt only) the bands bits_min..bits_max. */
    const KTupletPattern *pat = C.pat;
    int nb = C.sequential || C.prefix || C.lo_str ? 1 : C.bits_max - C.bits_min + 1;
    mpz_t lo[BITS_MAX + 1], hi[BITS_MAX + 1];
    int bits_of[BITS_MAX + 1];
    mpz_t span, span_min, span_max;
    mpz_inits(span, span_min, span_max, NULL);
    for (int i = 0; i < nb; i++) {
        mpz_inits(lo[i], hi[i], NULL);
        int bits = nb == 1 ? C.bits : C.bits_min + i, pb;
        if (C.lo_str) {
            if (mpz_set_str(lo[i], C.lo_str, 10) != 0 || mpz_set_str(hi[i], C.hi_str, 10) != 0
                || mpz_cmp(lo[i], hi[i]) >= 0 || mpz_sgn(lo[i]) <= 0)
                die("--lo/--hi take decimal integers with 0 < lo < hi");
            mpz_sub_ui(hi[i], hi[i], 1);                /* the range is [lo, hi - 1] */
            bits = (int)mpz_sizeinbase(hi[i], 2);
            if (bits < BITS_MIN || bits > BITS_MAX)
                die("--hi: bases of %d bits; the engine takes %d..%d bits", bits, BITS_MIN, BITS_MAX);
            C.bits = C.bits_min = C.bits_max = bits;
        } else {
            const char *err = band_bounds(bits, nb == 1 ? C.prefix : NULL, lo[i], hi[i], &pb);
            if (err) die("%s", err);
        }
        bits_of[i] = bits;
        mpz_sub(span, hi[i], lo[i]);
        mpz_add_ui(span, span, 1);
        if (i == 0 || mpz_cmp(span, span_min) < 0) mpz_set(span_min, span);
        if (i == 0 || mpz_cmp(span, span_max) > 0) mpz_set(span_max, span);
    }
    u32 P = choose_lattice(span_min, span_max, C.lattice_cap, C.min_line_bits, pat, C.seg_words, C.sequential);
    if (!P) {
        if (C.sequential) die("range too large to sweep (more than 2^62 units): narrow it with --prefix");
        die("range too large (more than 2^62 positions per line even at %u#): narrow it with --prefix",
            C.lattice_cap);
    }
    if (!C.sieve_limit) C.sieve_limit = gpu_auto_sieve_limit(nb == 1 ? C.bits : C.bits_max, pat->k);
    engine_init(&g_eng, pat, P, C.sieve_limit, C.stamp_limit);

    g_nranges = nb;
    g_ranges = xcalloc((size_t)nb, sizeof(range_t));
    double wsum = 0;
    for (int i = 0; i < nb; i++) {
        const char *err = range_init(&g_ranges[i], &g_eng, bits_of[i], lo[i], hi[i], C.seg_words);
        if (err) die("%s", err);
        mpz_sub(span, hi[i], lo[i]);
        mpz_add_ui(span, span, 1);
        g_ranges[i].pick = C.uniform_bands ? 1.0 : mpz_get_d(span);
        wsum += g_ranges[i].pick;
        mpz_clears(lo[i], hi[i], NULL);
    }
    double acc = 0;
    for (int i = 0; i < nb; i++) {
        acc += g_ranges[i].pick / wsum;
        g_ranges[i].pick = acc;
    }
    mpz_clears(span, span_min, span_max, NULL);

    g_nworkers = C.threads + 1;     /* worker 0 drives the GPU, the others analyse */
    g_workers = xcalloc((size_t)g_nworkers, sizeof(worker_t));
    for (int i = 0; i < g_nworkers; i++) worker_init(&g_workers[i], i);

    g_found_total = 0;
    g_first_unit = g_total_units = g_resume_from = 0;
    memset(&g_tally_base, 0, sizeof g_tally_base);
    if (C.sequential) {
        const range_t *R = &g_ranges[0];
        if (R->nunits == 0) die("range too large to sweep: narrow it with --prefix");
        /* Lane i of n takes the units [i*N/n, (i+1)*N/n): whole work units,
         * so the lanes of one range are disjoint and cover it together. */
        if (C.lanes > R->nunits) die("--prefix-lanes %u: the range has only %" PRIu64 " units", C.lanes, R->nunits);
        g_first_unit = (u64)((u128)R->nunits * C.lane / C.lanes);
        g_total_units = (u64)((u128)R->nunits * (C.lane + 1) / C.lanes);
        g_resume_from = g_first_unit;           /* main() moves it when resuming */
        atomic_store(&g_next_unit, g_first_unit);
    }
    gpu_setup();
}

static void teardown_search(void)
{
    gpu_teardown();
    for (int i = 0; i < g_nworkers; i++) worker_free(&g_workers[i]);
    free(g_workers);
    g_workers = NULL;
    g_nworkers = 0;
    for (int i = 0; i < g_nranges; i++) range_free(&g_ranges[i]);
    free(g_ranges);
    g_ranges = NULL;
    g_nranges = 0;
    engine_free(&g_eng);
}

static void print_setup(void)
{
    const engine_t *E = &g_eng;
    printf("%s %s | prime k-tuplets, pattern %s (k=%d, diameter %d)\n", V10_NAME, V10_VERSION,
           E->tup->name, E->tup->k, E->tup->diameter);
    printf("Sieve limit %u (%u primes above the lattice)\n", E->sieve_limit, E->nsp);
    char groups[32];
    if (E->ngroups) snprintf(groups, sizeof groups, "%" PRIu64, E->ngroups);
    else snprintf(groups, sizeof groups, "2^%.2f", E->lgroups);
    printf("Lattice %u# (2^%.2f) | lines %s x %u = 2^%.2f | one position = 2^%.2f integers\n",
           E->lat_max, u128_log2(E->M), groups, E->n_inner,
           E->lgroups + log2((double)E->n_inner), ints_per_qpoint_log2());
    for (int i = 0; i < g_nranges; i++) {
        const range_t *R = &g_ranges[i];
        mpz_t hx;
        mpz_init(hx);
        mpz_add_ui(hx, R->hi, 1);
        char *lo = mpz_dec(R->lo), *hi = mpz_dec(hx);
        char units[32];
        if (R->nunits) snprintf(units, sizeof units, "%" PRIu64, R->nunits);
        else snprintf(units, sizeof units, "2^%.2f", E->lgroups + log2((double)R->nseg));
        printf("Range %d bits: lo=%s hi=%s | %" PRIu64 " positions/line | %" PRIu64 " segment(s) of %" PRIu64
               " | %s units\n", R->bits, lo, hi, R->nq, R->nseg, R->segq, units);
        free(lo);
        free(hi);
        mpz_clear(hx);
    }
    if (C.sequential)
        printf("Mode: sweep (--sequential) | lane %u/%u: units %" PRIu64 "..%" PRIu64 " | analysis threads %d\n",
               C.lane, C.lanes, g_first_unit, g_total_units, C.threads);
    else
        printf("Mode: hunt (random units) | analysis threads %d\n", C.threads);
    gpu_print_setup();
    if (!C.sequential) printf("Seed: %" PRIu64 " (--seed %" PRIu64 " repeats this hunt)\n", C.seed, C.seed);
    if (C.sieve_only) printf("SIEVE-ONLY BENCHMARK: no candidate is tested and no tuplet is reported\n");
    if (!C.sequential) {
        bool small = false;
        for (int i = 0; i < g_nranges; i++)
            small |= g_ranges[i].nunits && g_ranges[i].nunits < (UINT64_C(1) << 32);
        if (small)
            printf("Note: a hunt draws units at random, so in a range of fewer than 2^32 units it visits\n"
                   "units again and reports the same tuplets again; --sequential covers each unit once.\n");
    }
    printf("\n");
    fflush(stdout);
}

/* ======================================================================
 * Self-tests (--test)
 * ====================================================================== */

static int g_fail;

#define CHECK(cond, ...)                                    \
    do {                                                    \
        if (!(cond)) {                                      \
            g_fail++;                                       \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
            fprintf(stderr, __VA_ARGS__);                   \
            fprintf(stderr, "\n");                          \
        }                                                   \
    } while (0)

static void test_forbidden(void)
{
    u8 forb[1024];
    for (int pi = 0; pi < KT_PATTERNS_COUNT; pi++) {
        const KTupletPattern *pat = &KT_PATTERNS[pi];
        for (u32 i = 0; i < g_nprimes && g_primes[i] < 1000; i++) {
            const u32 q = g_primes[i];
            const u32 n = forbidden_residues(q, pat, forb);
            u32 cnt = 0;
            for (u32 x = 0; x < q; x++) {
                /* Brute force: does q divide a member x + h_j? */
                bool hit = false;
                for (int j = 0; j < pat->k; j++) hit |= (x + (u32)pat->offsets[j]) % q == 0;
                CHECK(hit == (forb[x] != 0), "forbidden %s q=%u x=%u", pat->name, q, x);
                cnt += hit;
            }
            CHECK(cnt == n, "forbidden count %s q=%u", pat->name, q);
            CHECK(n < q, "pattern %s leaves no residue modulo %u", pat->name, q);
        }
    }
}

/* Compares the sieve with a direct residue check, unit by unit. */
static void test_sieve_config(const char *pattern, int bits, const char *prefix, u32 sieve_limit,
                              u32 stamp_limit, u32 seg_words, u32 lat_cap, int units_to_check)
{
    config_t saved = C;
    C.pattern = pattern;
    C.pat = pattern_or_die(pattern);
    const int depth = C.pat->k;
    C.bits = bits;
    C.prefix = prefix;
    C.sequential = true;
    C.sieve_limit = sieve_limit;
    C.stamp_limit = stamp_limit;
    C.seg_words = seg_words;
    C.lattice_cap = lat_cap;
    C.threads = 1;
    C.sieve_only = true;
    setup_search();
    const engine_t *E = &g_eng;
    const range_t *R = &g_ranges[0];
    worker_t *w = &g_workers[0];

    /* Lattice: every line start has allowed residues. */
    u64 rs[4] = {1, 2, 3, (u64)depth * 977 + (u64)bits};
    for (int t = 0; t < 200; t++) {
        u32 dig[MAX_LAT];
        random_digits(E, rs, dig);
        u32 k = (u32)rng_below(rs, E->n_inner);
        u128 a = engine_line(E, dig, k);
        CHECK(a < E->M, "line start out of range");
        for (int j = 0; j < E->nlat; j++) {
            u32 r = mod_u128(a, E->lat_p[j]);
            bool ok = false;
            for (u32 c = 0; c < E->lat_cnt[j]; c++) ok |= E->lat_res[j][c] == r;
            CHECK(ok, "line residue %u mod %u not allowed", r, E->lat_p[j]);
        }
    }

    /* Forbidden residues of p for the direct check. */
    u8 **forb = xmalloc(sizeof(u8 *) * E->nsp);
    for (u32 i = 0; i < E->nsp; i++) {
        forb[i] = xmalloc(E->q[i]);
        forbidden_residues(E->q[i], E->tup, forb[i]);
    }
    mpz_t p;
    mpz_init(p);
    u64 checked = 0, alive_total = 0;
    for (int t = 0; t < units_to_check; t++) {
        u64 u = (t == 0) ? 0 : (t == 1) ? R->nunits - 1 : rng_below(rs, R->nunits);
        u64 g = u / R->nseg, s = u % R->nseg;
        u32 dig[MAX_LAT];
        group_digits(E, g, dig);
        /* Run the real unit pipeline up to the sieve, line by line. */
        w->have_group = false;
        set_group(w, g);
        w->have_qs = false;
        segment_offsets(w, R, s);
        for (u32 i = 0; i < E->nsp; i++) {
            u32 y = w->cpref[i] + w->qs[i];
            y = y >= E->q[i] ? y - E->q[i] : y;
            w->c0[i] = y;
            w->c1[i] = (y ? y : E->q[i]) - 1;
        }
        u64 seg_start = s * R->segq;
        u64 seg_end = seg_start + R->segq < R->nq ? seg_start + R->segq : R->nq;
        for (u32 k = 0; k < E->n_inner; k++) {
            u128 a = w->a_prefix + E->Dinner[k];
            bool wrap = a >= E->M;
            if (wrap) a -= E->M;
            CHECK(a == engine_line(E, dig, k), "line start mismatch");
            u64 qmin = a < R->rem ? 1 : 0, qend = R->nq - (a > R->hrem ? 1 : 0);
            u64 from = qmin > seg_start ? qmin : seg_start, to = qend < seg_end ? qend : seg_end;
            if (from >= to) continue;
            u32 n = sieve_line(w, wrap ? w->c1 : w->c0, E->d_inner + (size_t)k * E->nsp,
                               (u32)(from - seg_start), (u32)(to - seg_start));
            /* Mark the listed words; words outside the list must be zero. */
            u8 *listed = xcalloc(C.seg_words, 1);
            for (u32 x = 0; x < n; x++) listed[w->list[x]] = 1;
            u32 *res = xmalloc(sizeof(u32) * E->nsp), *step = xmalloc(sizeof(u32) * E->nsp);
            mpz_set_u128(p, a);
            mpz_addmul_ui(p, E->Mz, (unsigned long)seg_start);
            mpz_add(p, p, R->P0);
            for (u32 i = 0; i < E->nsp; i++) {
                res[i] = (u32)mpz_fdiv_ui(p, E->q[i]);
                step[i] = mod_u128(E->M, E->q[i]);
            }
            for (u64 x = 0; x < seg_end - seg_start; x++) {
                bool expect = x + seg_start >= from && x + seg_start < to;
                for (u32 i = 0; i < E->nsp && expect; i++)
                    if (forb[i][res[i]]) expect = false;
                u32 j = (u32)(x >> 6);
                bool got = listed[j] && ((w->alive[j] >> (x & 63)) & 1);
                CHECK(got == expect, "sieve mismatch %s bits=%d unit=%" PRIu64
                      " line=%u pos=%" PRIu64, pattern, bits, u, k, x);
                if (got != expect) { x = seg_end; break; }
                alive_total += got;
                checked++;
                for (u32 i = 0; i < E->nsp; i++) {
                    res[i] += step[i];
                    if (res[i] >= E->q[i]) res[i] -= E->q[i];
                }
            }
            /* Survivors must also respect the lattice (exact range check). */
            free(res);
            free(step);
            free(listed);
        }
    }
    mpz_clear(p);
    for (u32 i = 0; i < E->nsp; i++) free(forb[i]);
    free(forb);
    printf("  sieve %-8s bits=%3d S=%5u stamp=%4u lattice=%2u#: %" PRIu64 " positions, %" PRIu64 " alive\n",
           pattern, bits, sieve_limit, stamp_limit, E->lat_max, checked, alive_total);
    teardown_search();
    C = saved;
}

/* Published tuplets: the verifier accepts them and rejects their neighbours,
 * and no sieve prime removes them. */
static const struct { const char *pat, *n; } g_known[] = {
    {"KT18_P0", "5939475363571138621950554773"},  {"KT18_P0", "5873226952993754762331570583"},
    {"KT18_P1", "5867208169546174917450987997"},  {"KT19_P0", "622803914376064301858782434517"},
    {"KT19_P3", "2406179998282157386567481191"},  {"KT20_P1", "1236637204227022808686214288579"},
    {"KT21_P0", "248283957683772055928836513589"}, {"KT17_P2", "5867858511511066075839766927"},
    {"KT16_P0", "13125343221510995631897017912127497"}, {"KT15_P1", "10004646546202610858599716515809907"},
};

static void test_known_tuples(void)
{
    mpz_t n, t;
    mpz_inits(n, t, NULL);
    u8 forb[SIEVE_LIMIT_MAX + 1];
    for (size_t i = 0; i < sizeof g_known / sizeof g_known[0]; i++) {
        const KTupletPattern *pat = pattern_or_die(g_known[i].pat);
        mpz_set_str(n, g_known[i].n, 10);
        CHECK(verify_tuplet_gmp(n, pat, t), "%s %s should be a tuplet", pat->name, g_known[i].n);
        for (int d = -6; d <= 6; d += 2) {
            if (!d) continue;
            if (d > 0) mpz_add_ui(t, n, (unsigned long)d);
            else mpz_sub_ui(t, n, (unsigned long)-d);
            mpz_t s;
            mpz_init(s);
            CHECK(!verify_tuplet_gmp(t, pat, s), "%s %s%+d should not be a tuplet", pat->name, g_known[i].n, d);
            mpz_clear(s);
        }
        for (u32 j = 0; j < g_nprimes && g_primes[j] <= SIEVE_LIMIT_MAX; j++) {
            const u32 q = g_primes[j];
            forbidden_residues(q, pat, forb);
            CHECK(!forb[mpz_fdiv_ui(n, q)], "%s %s is forbidden modulo %u", pat->name, g_known[i].n, q);
        }
    }
    mpz_clears(n, t, NULL);
}

/* Sweeps a small window around a published tuplet and expects one report of it. */
static void test_find_tuple(const char *pattern, const char *base_str, int window_bits, int threads)
{
    mpz_t base;
    mpz_init_set_str(base, base_str, 10);
    int bits = (int)mpz_sizeinbase(base, 2);
    int pb = bits - window_bits;
    char *bin = mpz_get_str(NULL, 2, base);
    char *prefix = xmalloc((size_t)pb + 3);
    prefix[0] = '0';
    prefix[1] = 'b';
    memcpy(prefix + 2, bin, (size_t)pb);
    prefix[pb + 2] = 0;

    config_t saved = C;
    C.pattern = pattern;
    C.pat = pattern_or_die(pattern);
    C.bits = bits;
    C.prefix = prefix;
    C.sequential = true;
    C.threads = threads;
    C.sieve_only = false;
    C.checkpoint = NULL;
    C.time_limit = 0;
    C.sieve_limit = 0;                  /* the engine's own choice */
    double t0 = now_sec();
    bool complete;
    u32 lat = 0;
    g_collect = true;
    g_finds.clear();
    setup_search();
    lat = g_eng.lat_max;
    complete = run_workers();
    int hits = 0;
    for (const std::string &f : g_finds) hits += f == base_str;
    printf("  find %s %s in a 2^%d window (%d bits, lattice %u#): %d report(s), %zu tuplet(s) total, %.2fs\n",
           pattern, base_str, window_bits, bits, lat, hits, g_finds.size(), now_sec() - t0);
    CHECK(complete, "sweep did not complete");
    CHECK(hits == 1, "tuplet %s reported %d times", base_str, hits);
    teardown_search();
    g_collect = false;
    g_finds.clear();
    C = saved;
    free(bin);
    free(prefix);
    mpz_clear(base);
}

/* Every tuplet base in [lo, lo + width) by direct search: residues modulo
 * 30030, trial division by 17..97, then GMP on every member. It shares only
 * the pattern table with the engine. */
static std::vector<std::string> brute_tuples(const KTupletPattern *pat, const mpz_t lo, u64 width)
{
    static const u32 sp[] = {17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97};
    std::vector<u8> ok(30030, 1);
    for (u32 r = 0; r < 30030; r++)
        for (int i = 0; i < pat->k; i++) {
            const u32 v = r + (u32)pat->offsets[i];
            if (v % 2 == 0 || v % 3 == 0 || v % 5 == 0 || v % 7 == 0 || v % 11 == 0 || v % 13 == 0) ok[r] = 0;
        }
    std::vector<std::string> out;
    mpz_t n, t;
    mpz_inits(n, t, NULL);
    u32 r = (u32)mpz_fdiv_ui(lo, 30030);
    for (u64 d = 0; d < width; d++, r = r + 1 == 30030 ? 0 : r + 1) {
        if (!ok[r]) continue;
        mpz_add_ui(n, lo, d);
        bool good = true;
        for (u32 q : sp) {
            const u32 x = (u32)mpz_fdiv_ui(n, q);
            for (int i = 0; i < pat->k && good; i++) good = (x + (u32)pat->offsets[i]) % q != 0;
            if (!good) break;
        }
        for (int i = 0; i < pat->k && good; i++) {
            mpz_add_ui(t, n, (unsigned long)pat->offsets[i]);
            good = mpz_probab_prime_p(t, 25) > 0;
        }
        if (good) {
            char *s = mpz_get_str(NULL, 10, n);
            out.push_back(s);
            free(s);
        }
    }
    mpz_clears(n, t, NULL);
    std::sort(out.begin(), out.end());
    return out;
}

/* A complete sweep of [lo, lo + width), in `lanes` lanes, against brute
 * force: the same bases, each once. lo is "2^E+D" or "2^E-D". */
static void test_vs_brute(const char *pattern, int e2, long delta, u64 width, u32 sieve_limit, u32 lat_cap,
                          u32 seg_words, u32 lanes)
{
    mpz_t lo, hi;
    mpz_inits(lo, hi, NULL);
    mpz_setbit(lo, (mp_bitcnt_t)e2);
    if (delta >= 0) mpz_add_ui(lo, lo, (unsigned long)delta);
    else mpz_sub_ui(lo, lo, (unsigned long)-delta);
    mpz_add_ui(hi, lo, width);
    char *los = mpz_get_str(NULL, 10, lo), *his = mpz_get_str(NULL, 10, hi);
    config_t saved = C;
    C.pattern = pattern;
    C.pat = pattern_or_die(pattern);
    C.prefix = NULL;
    C.lo_str = los;
    C.hi_str = his;
    C.sequential = true;
    C.threads = 2;
    C.sieve_only = false;
    C.checkpoint = NULL;
    C.time_limit = 0;
    C.sieve_limit = sieve_limit;
    C.lattice_cap = lat_cap;
    C.seg_words = seg_words;
    C.lanes = lanes;
    double t0 = now_sec();
    std::vector<std::string> got;
    bool all = true;
    u32 lat = 0;
    for (u32 l = 0; l < lanes; l++) {
        C.lane = l;
        bool complete;
        g_collect = true;
        g_finds.clear();
        setup_search();
        lat = g_eng.lat_max;
        complete = run_workers();
        all = all && complete;
        got.insert(got.end(), g_finds.begin(), g_finds.end());
        teardown_search();
        g_collect = false;
        g_finds.clear();
    }
    std::sort(got.begin(), got.end());
    const double t1 = now_sec();
    const std::vector<std::string> want = brute_tuples(C.pat, lo, width);
    printf("  sweep %-8s 2^%d%+ld width %" PRIu64 " (lattice %u#, %u lane(s)): %zu tuplet(s), brute force %zu, "
           "%.2fs + %.2fs\n", pattern, e2, delta, width, lat, lanes, got.size(), want.size(), t1 - t0,
           now_sec() - t1);
    CHECK(all, "sweep did not complete");
    CHECK(got == want, "%s 2^%d%+ld: the sweep reports %zu bases, brute force %zu", pattern, e2, delta,
          got.size(), want.size());
    C = saved;
    free(los);
    free(his);
    mpz_clears(lo, hi, NULL);
}

/* --- GPU tests --- */

template <int NL>
__global__ void k_fermat_check(const u32 *n, u8 *out, u32 count)
{
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) out[i] = g_fermat<NL>(n + (size_t)i * NL);
}

template <int NL>
static void gpu_fermat_run(const u32 *d_n, u8 *d_out, u32 count)
{
    k_fermat_check<NL><<<(count + 127) / 128, 128>>>(d_n, d_out, count);
}

/* The GPU Fermat test against 2^(n-1) mod n from GMP: random odd numbers
 * and random primes of many sizes plus pseudoprimes and edge cases, each
 * with its own limb count and with one limb more. */
static void test_gpu_fermat(void)
{
    gpu_device_init();
    std::vector<u32> limbs[G_NL_MAX + 1];
    std::vector<u8> want[G_NL_MAX + 1];
    mpz_t n, e, r;
    mpz_inits(n, e, r, NULL);
    gmp_randstate_t rs;
    gmp_randinit_default(rs);
    gmp_randseed_ui(rs, 40);
    auto add = [&](const mpz_t x) {
        const int nl = (int)((mpz_sizeinbase(x, 2) + 31) / 32);
        bool w = false;
        if (mpz_cmp_ui(x, 1) > 0) {
            mpz_sub_ui(e, x, 1);
            mpz_set_ui(r, 2);
            mpz_powm(r, r, e, x);
            w = mpz_cmp_ui(r, 1) == 0;
        }
        u32 v[G_NL_MAX + 1] = {0};
        size_t cnt = 0;
        mpz_export(v, &cnt, -1, sizeof(u32), 0, 0, x);
        for (int L = nl; L <= nl + 1 && L <= G_NL_MAX; L++) {
            limbs[L].insert(limbs[L].end(), v, v + L);
            want[L].push_back(w);
        }
    };
    const int bits[] = {2, 3, 20, 31, 32, 33, 63, 64, 65, 89, 127, 128, 129, 160, 200, 255, 256, 300, 320};
    for (int b : bits) {
        for (int t = 0; t < 48; t++) {
            mpz_urandomb(n, rs, b - 1);
            mpz_setbit(n, b - 1);
            if (t & 1) mpz_setbit(n, 0);
            add(n);
        }
        for (int t = 0; t < 16; t++) {
            mpz_urandomb(n, rs, b - 1);
            mpz_setbit(n, b - 1);
            mpz_nextprime(n, n);
            if (mpz_sizeinbase(n, 2) <= 32 * G_NL_MAX) add(n);
        }
    }
    static const char *const fixed[] = {
        "1", "2", "3", "4", "5", "9", "15", "341", "561", "1105", "1729", "4294967291", "4294967295",
        "4294967297", "18446744073709551557", "18446744073709551615", "2305843009213693951",
        "618970019642690137449562111", "170141183460469231731687303715884105727",
        "340282366920938463463374607431768211297"};
    for (const char *s : fixed) {
        mpz_set_str(n, s, 10);
        add(n);
    }
    for (int L = 1; L <= G_NL_MAX; L++) {
        const u32 cnt = (u32)want[L].size();
        if (!cnt) continue;
        u32 *d_n = gpu_upload(limbs[L].data(), limbs[L].size());
        u8 *d_o;
        CUDA_OK(cudaMalloc((void **)&d_o, cnt));
        G_DISPATCH(L, gpu_fermat_run, d_n, d_o, cnt);
        CUDA_OK(cudaGetLastError());
        std::vector<u8> got(cnt);
        CUDA_OK(cudaMemcpy(got.data(), d_o, cnt, cudaMemcpyDeviceToHost));
        u32 bad = 0;
        for (u32 i = 0; i < cnt; i++) bad += got[i] != want[L][i];
        CHECK(bad == 0, "GPU Fermat test: %u of %u results wrong with %d limbs", bad, cnt, L);
        cudaFree(d_n);
        cudaFree(d_o);
        u32 pos = 0;
        for (u32 i = 0; i < cnt; i++) pos += want[L][i];
        printf("  fermat %2d limbs: %4u numbers, %3u pass\n", L, cnt, pos);
    }
    gmp_randclear(rs);
    mpz_clears(n, e, r, NULL);
}

/* The sieve kernel against the CPU sieve (sieve_line, as process_unit runs
 * it) on the first, the last and random units of a sweep, all in one
 * batch: the same survivors (unit, line, position) and positions count. */
static void test_gpu_sieve(const char *pattern, int bits, const char *prefix, u32 sieve_limit,
                           u32 stamp_limit, u32 seg_words, u32 lat_cap, int units_to_check)
{
    config_t saved = C;
    C.pattern = pattern;
    C.pat = pattern_or_die(pattern);
    C.bits = bits;
    C.prefix = prefix;
    C.sequential = true;
    C.sieve_limit = sieve_limit;
    C.stamp_limit = stamp_limit;
    C.seg_words = seg_words;
    C.lattice_cap = lat_cap;
    C.threads = 1;
    C.sieve_only = true;
    setup_search();
    const engine_t *E = &g_eng;
    const range_t *R = &g_ranges[0];
    worker_t *w = &g_workers[0];
    GSlot *S = &G.slot[0];
    u64 rs[4] = {5, 6, 7, (u64)C.pat->k * 131 + (u64)bits};
    u64 nu = (u64)units_to_check;
    if (nu > G.units_per_batch) nu = G.units_per_batch;
    if (nu > R->nunits) nu = R->nunits;
    std::vector<u64> want;
    u64 want_pts = 0;
    for (u64 t = 0; t < nu; t++) {
        const u64 u = t == 0 ? 0 : t == 1 ? R->nunits - 1 : rng_below(rs, R->nunits);
        const u64 g = u / R->nseg, s = u % R->nseg;
        u32 dig[MAX_LAT];
        group_digits(E, g, dig);
        gpu_unit(&S->h_units[t], dig, s, 0);
        w->have_group = false;
        set_group(w, g);
        w->have_qs = false;
        segment_offsets(w, R, s);
        for (u32 i = 0; i < E->nsp; i++) {
            u32 y = w->cpref[i] + w->qs[i];
            y = y >= E->q[i] ? y - E->q[i] : y;
            w->c0[i] = y;
            w->c1[i] = (y ? y : E->q[i]) - 1;
        }
        const u64 seg_start = s * R->segq;
        const u64 seg_end = seg_start + R->segq < R->nq ? seg_start + R->segq : R->nq;
        for (u32 k = 0; k < E->n_inner; k++) {
            u128 a = w->a_prefix + E->Dinner[k];
            const bool wrap = a >= E->M;
            if (wrap) a -= E->M;
            const u64 qmin = a < R->rem ? 1 : 0, qend = R->nq - (a > R->hrem ? 1 : 0);
            const u64 from = qmin > seg_start ? qmin : seg_start, to = qend < seg_end ? qend : seg_end;
            if (from >= to) continue;
            want_pts += to - from;
            const u32 n = sieve_line(w, wrap ? w->c1 : w->c0, E->d_inner + (size_t)k * E->nsp,
                                     (u32)(from - seg_start), (u32)(to - seg_start));
            for (u32 x = 0; x < n; x++) {
                const u32 j = w->list[x];
                for (u64 v = w->alive[j]; v; v &= v - 1)
                    want.push_back(t << 40 | (u64)k << 20 | ((u64)j << 6 | (u64)__builtin_ctzll(v)));
            }
        }
    }
    S->nunits = (u32)nu;
    S->implicit = false;
    gpu_launch(S);
    gpu_wait(S);
    const u64 ng = S->h_cnt[0];
    std::vector<u64> got(ng);
    if (ng) CUDA_OK(cudaMemcpy(got.data(), S->d_surv, ng * sizeof(u64), cudaMemcpyDeviceToHost));
    std::sort(want.begin(), want.end());
    std::sort(got.begin(), got.end());
    CHECK(got == want, "GPU sieve: %zu survivors, CPU sieve %zu (%s, %d bits)", got.size(),
          want.size(), pattern, bits);
    CHECK(S->h_cnt[3] == want_pts, "GPU sieve: %llu positions, CPU %" PRIu64, S->h_cnt[3], want_pts);
    printf("  gpu sieve %-8s bits=%3d S=%5u stamp=%4u seg=%4u lattice=%2u#: %" PRIu64 " units, %" PRIu64
           " positions, %zu alive\n", pattern, bits, sieve_limit, stamp_limit, seg_words, g_eng.lat_max, nu,
           want_pts, got.size());
    teardown_search();
    C = saved;
}

/* A whole sweep in many small batches (two are on the GPU at a time) against
 * the CPU sieve of every unit: the same survivors and positions in total. */
static void test_gpu_sweep(const char *pattern, int bits, const char *prefix, u32 sieve_limit, u32 hot_limit,
                           u32 stamp_limit, double min_line_bits, u32 seg_words, u32 batch_units)
{
    config_t saved = C;
    C.pattern = pattern;
    C.pat = pattern_or_die(pattern);
    C.bits = bits;
    C.prefix = prefix;
    C.sequential = true;
    C.sieve_limit = sieve_limit;
    C.hot_limit = hot_limit;
    C.stamp_limit = stamp_limit;
    C.min_line_bits = min_line_bits;
    C.seg_words = seg_words;
    C.batch_units = batch_units;
    C.threads = 1;
    C.sieve_only = true;
    g_collect = true;
    const double t0 = now_sec();
    setup_search();
    const engine_t *E = &g_eng;
    const range_t *R = &g_ranges[0];
    worker_t *w = &g_workers[0];
    u64 want = 0, want_pts = 0;
    w->have_group = false;
    w->have_qs = false;
    for (u64 u = 0; u < R->nunits; u++) {
        const u64 g = u / R->nseg, s = u % R->nseg;
        set_group(w, g);
        segment_offsets(w, R, s);
        for (u32 i = 0; i < E->nsp; i++) {
            u32 y = w->cpref[i] + w->qs[i];
            y = y >= E->q[i] ? y - E->q[i] : y;
            w->c0[i] = y;
            w->c1[i] = (y ? y : E->q[i]) - 1;
        }
        const u64 seg_start = s * R->segq;
        const u64 seg_end = seg_start + R->segq < R->nq ? seg_start + R->segq : R->nq;
        for (u32 k = 0; k < E->n_inner; k++) {
            u128 a = w->a_prefix + E->Dinner[k];
            const bool wrap = a >= E->M;
            if (wrap) a -= E->M;
            const u64 qmin = a < R->rem ? 1 : 0, qend = R->nq - (a > R->hrem ? 1 : 0);
            const u64 from = qmin > seg_start ? qmin : seg_start, to = qend < seg_end ? qend : seg_end;
            if (from >= to) continue;
            want_pts += to - from;
            const u32 n = sieve_line(w, wrap ? w->c1 : w->c0, E->d_inner + (size_t)k * E->nsp,
                                     (u32)(from - seg_start), (u32)(to - seg_start));
            for (u32 x = 0; x < n; x++) want += (u64)__builtin_popcountll(w->alive[w->list[x]]);
        }
    }
    const double t1 = now_sec();
    const bool complete = run_workers();
    u64 units, sv, pr, cd;
    double qrate;
    totals(&units, &qrate, &sv, &pr, &cd);
    const u64 qp = (u64)run_positions();
    printf("  gpu sweep %-8s bits=%3d S=%5u hot=%4u lattice=%2u# (%" PRIu64 " positions/line, %" PRIu64
           " segment(s)): %" PRIu64 " units in batches of %u, %" PRIu64 " positions, %" PRIu64
           " alive, CPU %.2fs, GPU %.2fs\n",
           pattern, bits, sieve_limit, hot_limit, E->lat_max, R->nq, R->nseg, units,
           R->nseg == 1 ? G.units_implicit : G.units_per_batch, qp, sv, t1 - t0, now_sec() - t1);
    CHECK(complete && units == R->nunits, "sweep did not complete");
    CHECK(sv == want, "GPU sweep: %" PRIu64 " survivors, CPU sieve %" PRIu64 " (%s, %d bits)", sv, want, pattern, bits);
    CHECK(qp == want_pts, "GPU sweep: %" PRIu64 " positions, CPU %" PRIu64, qp, want_pts);
    teardown_search();
    g_collect = false;
    g_finds.clear();
    C = saved;
}

static int run_tests(bool long_too)
{
    double t0 = now_sec();
    printf("%s %s self-test\n", V10_NAME, V10_VERSION);
    printf("[1] forbidden residues vs brute force (%d patterns)\n", KT_PATTERNS_COUNT);
    test_forbidden();
    printf("[2] published tuplets: verifier and sieve residues\n");
    test_known_tuples();
    printf("[3] lattice and sieve vs direct residue checks\n");
    test_sieve_config("KT9_P0", 40, NULL, 2000, 300, 16, 97, 12);
    test_sieve_config("KT12_P1", 40, NULL, 2000, 300, 16, 97, 12);
    test_sieve_config("KT18_P0", 64, "0b1010", 500, 0, 32, 97, 6);        /* list phase only  */
    test_sieve_config("KT18_P1", 64, "0b1100", 500, 500, 32, 97, 6);      /* stamp phase only */
    test_sieve_config("KT6_P0", 52, "0b11", 1500, 200, 8, 13, 10);        /* short pattern    */
    test_sieve_config("KT5_P1", 60, "0b1011", SIEVE_LIMIT_MAX, 300, 16, 13, 4);  /* largest primes */
    test_sieve_config("KT21_P0", 100, "0b10110111", 2500, 300, 64, 97, 4);
    test_sieve_config("KT28_P9", 140, "0b1" "0110111001011010110001110100101011100101100011101010010111"
                      "00101101010111001110101010110100111010110", 2000, 300, 64, 97, 4);  /* wide */
    test_sieve_config("KT3_P0", 44, "0b101", 128, 128, 64, 97, 6);        /* smallest sieve   */
    printf("[4] GPU Fermat test vs GMP\n");
    test_gpu_fermat();
    printf("[5] GPU sieve vs CPU sieve\n");
    test_gpu_sieve("KT9_P0", 40, NULL, 2000, 300, 16, 97, 12);
    test_gpu_sieve("KT12_P1", 40, NULL, 2000, 300, 16, 97, 12);
    test_gpu_sieve("KT18_P0", 64, "0b1010", 500, 0, 32, 97, 6);
    test_gpu_sieve("KT18_P1", 64, "0b1100", 500, 500, 32, 97, 6);
    test_gpu_sieve("KT6_P0", 52, "0b11", 1500, 200, 8, 13, 10);
    test_gpu_sieve("KT5_P1", 60, "0b1011", SIEVE_LIMIT_MAX, 300, 16, 13, 4);
    test_gpu_sieve("KT21_P0", 100, "0b10110111", 2500, 300, 64, 97, 4);
    test_gpu_sieve("KT18_P0", 94, "0b10000000000000000000", 1500, 300, 2048, 97, 3);
    test_gpu_sieve("KT19_P1", 100, "0b100111111", 4000, 300, 2048, 97, 3);
    test_gpu_sieve("KT28_P9", 126, "0b1111111111", 2000, 300, 2048, 97, 3);
    printf("[6] GPU sweeps in many batches vs the CPU sieve of every unit\n");
    test_gpu_sweep("KT18_P0", 94, "0b1000000000000000000000000000000000000", 1500, 600, 400, 14, 2048, 8);
    test_gpu_sweep("KT18_P0", 94, "0b1000000000000000000000000000000000001", 1500, 0, 400, 10, 2048, 64);   /* all cold */
    test_gpu_sweep("KT18_P1", 94, "0b1111111111111111111111111111111111111", 3000, 20000, 400, 12, 2048, 16); /* all hot */
    test_gpu_sweep("KT12_P1", 72, "0b100000000000000000000000", 863, 400, 150, 14, 2048, 4);
    test_gpu_sweep("KT9_P0", 66, "0b1000000000000000000000000", 2000, 800, 0, 11, 2048, 32);                /* no stamps */
    test_gpu_sweep("KT21_P0", 100, "0b101101110000000000000000000000000000000000", 4000, 1000, 400, 9, 2048, 128);
    test_gpu_sweep("KT18_P0", 94, "0b100000000000000000000000000000000000", 1500, 600, 400, 17, 64, 32); /* segments */
    test_gpu_sweep("KT9_P1", 66, "0b1100000000000000000000000", 863, 300, 100, 18, 64, 8);
    if (long_too) {
        test_gpu_sweep("KT18_P0", 94, "0b10000000000000000000000000000", 1500, 600, 400, 14, 2048, 8);
        test_gpu_sweep("KT18_P0", 94, "0b10000000000000000000000000001", 1500, 0, 400, 10, 2048, 64);
        test_gpu_sweep("KT18_P1", 94, "0b11111111111111111111111111111", 3000, 20000, 400, 12, 2048, 16);
        test_gpu_sweep("KT12_P1", 72, "0b100000000000000000000", 863, 400, 150, 14, 2048, 4);
        test_gpu_sweep("KT21_P0", 100, "0b1011011100000000000000000000000000", 4000, 1000, 400, 9, 2048, 128);
    }
    printf("[7] complete sweeps vs brute force\n");
    test_vs_brute("KT3_P0", 39, 12345, UINT64_C(1) << 22, 0, 97, 2048, 1);
    test_vs_brute("KT3_P0", 39, 12345, UINT64_C(1) << 22, 0, 97, 64, 3);        /* three lanes        */
    test_vs_brute("KT3_P1", 39, 12345, UINT64_C(1) << 22, 128, 7, 2048, 1);     /* small lattice      */
    test_vs_brute("KT4_P0", 44, -77777, UINT64_C(1) << 24, 0, 97, 2048, 1);
    test_vs_brute("KT5_P0", 31, 1, UINT64_C(1) << 24, 0, 97, 64, 2);
    test_vs_brute("KT3_P0", 64, -(1L << 21), UINT64_C(1) << 22, 0, 97, 2048, 1);   /* across 2^64        */
    test_vs_brute("KT3_P1", 96, -(1L << 21), UINT64_C(1) << 22, 0, 97, 2048, 1);   /* across 2^96        */
    test_vs_brute("KT3_P0", 127, -(1L << 21), UINT64_C(1) << 22, 0, 97, 2048, 1);  /* across 2^127       */
    test_vs_brute("KT3_P1", 128, -(1L << 21), UINT64_C(1) << 22, 0, 97, 2048, 1);  /* across 2^128       */
    test_vs_brute("KT3_P0", 139, 99, UINT64_C(1) << 22, 0, 97, 2048, 1);           /* five limbs         */
    printf("[8] end-to-end sweeps around published tuplets\n");
    test_find_tuple("KT18_P0", "5939475363571138621950554773", 32, 4);
    test_find_tuple("KT18_P0", "5873226952993754762331570583", 48, 4);
    test_find_tuple("KT19_P3", "2406179998282157386567481191", 30, 4);
    test_find_tuple("KT21_P0", "248283957683772055928836513589", 40, 4);
    test_find_tuple("KT16_P0", "13125343221510995631897017912127497", 44, 4);
    test_find_tuple("KT15_P1", "10004646546202610858599716515809907", 36, 4);
    printf("%s: %d failure(s), %.1f s\n", g_fail ? "FAILED" : "ALL TESTS PASSED", g_fail, now_sec() - t0);
    return g_fail ? 1 : 0;
}

/* ======================================================================
 * Command line
 * ====================================================================== */

static void usage(void)
{
    printf(
        "%s %s - prime k-tuplet search\n"
        "\n"
        "Usage: %s --pattern NAME (--sequential | --hunt) [options]\n"
        "       %s --test | --validate-known [K]\n"
        "\n"
        "Search space\n"
        "  --pattern NAME          tuplet pattern, e.g. KT18_P0 (src/common/ktuplet_pattern.c)\n"
        "  --bits N                band [2^(N-1), 2^N - 1]\n"
        "  --prefix, -p 0b1...     only bases whose top bits are this prefix\n"
        "  --lo A --hi B           instead of --bits/--prefix: decimal bases A <= n < B\n"
        "  --bits-min A --bits-max B   hunt over the bands A..B\n"
        "\n"
        "Mode\n"
        "  --sequential, -s        sweep every unit in order (complete, checkpointed);\n"
        "                          also --exhaustive and --prefix-mode sequential\n"
        "  --hunt                  sample random units until --time or a signal;\n"
        "                          also --prefix-mode random\n"
        "  --prefix-lanes N --prefix-lane-id I\n"
        "                          sweep: this run takes lane I (0..N-1) of the range's units\n"
        "  --checkpoint FILE       sweep checkpoint (needs -o FILE, new or empty); it is\n"
        "                          written at the start, every --ckpt-interval and at a stop\n"
        "  --resume                continue the sweep of --checkpoint FILE; required when\n"
        "                          FILE exists\n"
        "  --ckpt-interval SECS    checkpoint period                                  [60]\n"
        "  --stall-timeout SECS    fail (status 4) when no batch finishes for SECS; 0 = never [600]\n"
        "  --time SECS             stop after SECS (both modes); also --max-time\n"
        "  --seed N                hunt random seed, decimal (printed at start)      [random]\n"
        "  --uniform-bands         hunt: pick bands with equal probability (default: by width)\n"
        "\n"
        "Output\n"
        "  --output, -o FILE       append finds as 'HIT pattern=<name> base=<decimal>'\n"
        "  --report, -r SECS       status line period, 0 = off                       [10]\n"
        "  --quiet                 no banner or status lines\n"
        "\n"
        "Tuning\n"
        "  --threads N             host threads that check GPU candidates            [4]\n"
        "  --gpu-device N          CUDA device; also --device                        [0]\n"
        "  --deep-sieve S          sieve primes up to S (128..20000)                  [auto: 1500-4000]\n"
        "  --stamp-limit X         stamp primes up to X as periodic masks, as far as\n"
        "                          shared memory allows                              [400]\n"
        "  --hot-limit H           listed primes up to H keep their tables in shared\n"
        "                          memory                                            [800]\n"
        "  --seg-words W           segment length in 64-bit words (64..2048)          [2048]\n"
        "  --lattice-max-prime P   largest lattice prime (2..97)                      [97]\n"
        "  --min-line-bits B       keep at least 2^B positions per line   [sweep 10, hunt 14]\n"
        "  --sieve-only            count sieve survivors only (benchmark, no checkpoint)\n"
        "  --fmt128 N, --fmt64 N, --stamp-floor Q, --batch-units N\n"
        "                          pattern entry widths, memory plan and batch size: for\n"
        "                          measurements and tests (src/cuda/V10.md)\n"
        "\n"
        "  --test [long]           run the self-tests (long: larger sweeps, a few minutes)\n"
        "  --validate-known [K]    sweep a window around every published record (of k = K)\n"
        "  --window-bits W         ... of 2^W bases                                  [44]\n"
        "  --version\n"
        "\n"
        "Completeness: a --sequential run that ends with an EXHAUSTED line and exit\n"
        "status 0 has reported every tuplet of the pattern whose base is in the range\n"
        "(or in its lane), each once. HIT lines are GMP probable-prime results; prove a\n"
        "tuplet independently before publishing it.\n"
        "\n"
        "Exit status: 0 finished, or stopped by --time or a signal (then no EXHAUSTED\n"
        "line; resume it); 2 arguments or files refused; 3 a write failed, stdout\n"
        "included; 4 GPU or internal failure, or no progress (--stall-timeout). After 3\n"
        "and 4 the checkpoint is the last safe state and --resume continues from it.\n",
        V10_NAME, V10_VERSION, V10_NAME, V10_NAME);
}

/* Plain decimal digits only (a sign when lo < 0). strtol() alone would take
 * an empty value as 0 and, in base 0, 010 as 8: a lane or device number must
 * never be guessed. */
static long parse_long(const char *opt, const char *s, long lo, long hi)
{
    const char *d = s + (lo < 0 && *s == '-');
    bool digits = *d != 0;
    for (const char *p = d; *p; p++) digits = digits && *p >= '0' && *p <= '9';
    char *end = NULL;
    errno = 0;
    const long v = digits ? strtol(s, &end, 10) : 0;
    if (!digits || errno || *end || v < lo || v > hi)
        die("%s: expected a decimal integer in %ld..%ld, got '%s'", opt, lo, hi, s);
    return v;
}

static double parse_double(const char *opt, const char *s, double lo, double hi)
{
    char *end = NULL;
    errno = 0;
    const bool starts = (*s >= '0' && *s <= '9') || *s == '.' || (lo < 0 && *s == '-');
    const double v = starts ? strtod(s, &end) : 0;
    if (!starts || errno || end == s || *end || !(v >= lo && v <= hi))
        die("%s: expected a number in %g..%g, got '%s'", opt, lo, hi, s);
    return v;
}

/* --- published records (--validate-known) --- */

struct record_t {
    std::string pattern, base;
};

/* Opens a file of the repository: as given, from the repository root when
 * the current directory is src/cuda, or relative to the program's own place. */
static FILE *open_repo_file(const char *rel)
{
    FILE *f = fopen(rel, "r");
    if (f) return f;
    char *p = xsprintf("../../%s", rel);
    f = fopen(p, "r");
    free(p);
    if (f) return f;
    char exe[4096];
    const ssize_t n = readlink("/proc/self/exe", exe, sizeof exe - 1);
    if (n <= 0) return NULL;
    exe[n] = 0;
    char *dir = dir_of(exe);
    p = xsprintf("%s/../../%s", dir, rel);
    f = fopen(p, "r");
    free(p);
    free(dir);
    return f;
}

/* Rows "k <tab> pattern <tab> base_dec [<tab> ...]" under a header line. */
static void read_records(const char *rel, int kfilter, std::vector<record_t> *out)
{
    FILE *f = open_repo_file(rel);
    if (!f) die("cannot read %s (run from the repository root or src/cuda)", rel);
    char line[4096];
    int row = 0;
    while (fgets(line, sizeof line, f)) {
        row++;
        line[strcspn(line, "\r\n")] = 0;
        if (row == 1) {
            if (strncmp(line, "k\tpattern\tbase_dec", 18)) die("%s: unexpected header", rel);
            continue;
        }
        if (!line[0]) continue;
        char *t1 = strchr(line, '\t'), *t2 = t1 ? strchr(t1 + 1, '\t') : NULL;
        if (!t2) die("%s: bad row %d", rel, row);
        *t1 = *t2 = 0;
        char *t3 = strchr(t2 + 1, '\t');
        if (t3) *t3 = 0;
        const long k = strtol(line, NULL, 10);
        const char *b = t2 + 1;
        if (k < 1 || k > KT_MAX_K || !*b || strspn(b, "0123456789") != strlen(b) || *b == '0')
            die("%s: bad row %d", rel, row);
        if (kfilter && k != kfilter) continue;
        out->push_back(record_t{t1 + 1, b});
    }
    fclose(f);
}

/* Sweeps a window of 2^window_bits bases around every published record and
 * expects the record exactly once. Only the top bits of a record enter the
 * search, as its --prefix; the base itself only checks the result. */
static int run_validate(int kfilter, int window_bits)
{
    std::vector<record_t> recs;
    read_records("tools/records_manifest.tsv", kfilter, &recs);
    read_records("src/cpu/v9/largest_extra.tsv", kfilter, &recs);
    if (recs.empty()) die("--validate-known: no matching records");
    const double t0 = now_sec();
    u64 positions = 0, units = 0;
    int bad = 0;
    mpz_t base;
    mpz_init(base);
    for (const record_t &r : recs) {
        mpz_set_str(base, r.base.c_str(), 10);
        const int bits = (int)mpz_sizeinbase(base, 2);
        const int pb = bits > window_bits ? bits - window_bits : 1;
        char *bin = mpz_get_str(NULL, 2, base);
        std::string prefix = "0b" + std::string(bin, (size_t)pb);
        free(bin);
        C.pattern = r.pattern.c_str();
        C.pat = pattern_or_die(C.pattern);
        C.bits = bits;
        C.prefix = prefix.c_str();
        C.sequential = true;
        C.sieve_limit = 0;
        g_collect = true;
        g_finds.clear();
        setup_search();
        const u32 lat = g_eng.lat_max;
        const bool complete = run_workers();
        u64 u, sv, pr, cd;
        double qrate;
        totals(&u, &qrate, &sv, &pr, &cd);
        const u64 qp = (u64)run_positions();
        positions += qp;
        units += u;
        int hits = 0;
        for (const std::string &f : g_finds) hits += f == r.base;
        teardown_search();
        g_collect = false;
        const bool ok = complete && hits == 1;
        bad += !ok;
        printf("%s %s bits=%d prefix=%s lattice=%u# base=%s\n", ok ? "PASS" : "FAIL", r.pattern.c_str(), bits,
               prefix.c_str(), lat, r.base.c_str());
        g_finds.clear();
    }
    mpz_clear(base);
    printf("validate-known: gate=%s records=%zu window_bits=%d units=%" PRIu64 " positions=%" PRIu64 " time=%.1fs\n",
           bad ? "FAIL" : "PASS", recs.size(), window_bits, units, positions, now_sec() - t0);
    return bad ? 1 : 0;
}

int main(int argc, char **argv)
{
    if (GMP_NUMB_BITS != 64 || sizeof(unsigned long) != 8) die("needs 64-bit GMP limbs and 64-bit long");
    init_primes();

    memset(&C, 0, sizeof C);
    C.lanes = 1;
    C.ckpt_interval = 60;
    C.report = 10;
    C.sieve_limit = 0;                  /* 0: gpu_auto_sieve_limit() */
    C.stamp_limit = STAMP_LIMIT_DEF;
    C.seg_words = SEG_WORDS_DEF;
    C.lattice_cap = LATTICE_PRIME_CAP;
    C.min_line_bits = MIN_LINE_BITS_SWEEP;
    C.fmt128 = C.fmt64 = -1;
    C.hot_limit = HOT_LIMIT_DEF;
    C.stamp_floor = STAMP_FLOOR_DEF;
    C.stall_timeout = STALL_TIMEOUT_DEF;
    long nproc = sysconf(_SC_NPROCESSORS_ONLN);
    C.threads = nproc > 4 ? 4 : nproc > 0 ? (int)nproc : 1;
    bool test = false, test_long = false, hunt = false, lane_set = false, bits_set = false, mlb_set = false;
    int validate = -1, window_bits = 44;

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
#define NEXT() (i + 1 < argc ? argv[++i] : (die("%s needs a value", a), ""))
        if (!strcmp(a, "--pattern")) C.pattern = NEXT();
        else if (!strcmp(a, "--bits")) { C.bits = (int)parse_long(a, NEXT(), BITS_MIN, BITS_MAX); bits_set = true; }
        else if (!strcmp(a, "--bits-min")) C.bits_min = (int)parse_long(a, NEXT(), BITS_MIN, BITS_MAX);
        else if (!strcmp(a, "--bits-max")) C.bits_max = (int)parse_long(a, NEXT(), BITS_MIN, BITS_MAX);
        else if (!strcmp(a, "--prefix") || !strcmp(a, "-p")) C.prefix = NEXT();
        else if (!strcmp(a, "--lo")) C.lo_str = NEXT();
        else if (!strcmp(a, "--hi")) C.hi_str = NEXT();
        else if (!strcmp(a, "--threads")) C.threads = (int)parse_long(a, NEXT(), 1, 4096);
        else if (!strcmp(a, "--gpu-device") || !strcmp(a, "--device")) g_device = (int)parse_long(a, NEXT(), 0, 63);
        else if (!strcmp(a, "--sequential") || !strcmp(a, "-s") || !strcmp(a, "--exhaustive")) C.sequential = true;
        else if (!strcmp(a, "--hunt")) hunt = true;
        else if (!strcmp(a, "--prefix-mode")) {
            const char *v = NEXT();
            if (!strcmp(v, "sequential")) C.sequential = true;
            else if (!strcmp(v, "random")) hunt = true;
            else die("--prefix-mode takes sequential or random, not '%s'", v);
        }
        else if (!strcmp(a, "--prefix-lanes") || !strcmp(a, "--lanes")) C.lanes = (u32)parse_long(a, NEXT(), 1, 1 << 20);
        else if (!strcmp(a, "--prefix-lane-id") || !strcmp(a, "--lane-id")) {
            C.lane = (u32)parse_long(a, NEXT(), 0, (1 << 20) - 1);
            lane_set = true;
        }
        else if (!strcmp(a, "--checkpoint")) C.checkpoint = NEXT();
        else if (!strcmp(a, "--resume")) C.resume = true;
        else if (!strcmp(a, "--ckpt-interval")) C.ckpt_interval = parse_double(a, NEXT(), 0.1, 1e9);
        else if (!strcmp(a, "--output") || !strcmp(a, "-o")) C.output = NEXT();
        else if (!strcmp(a, "--report") || !strcmp(a, "-r")) C.report = parse_double(a, NEXT(), 0, 1e9);
        else if (!strcmp(a, "--quiet")) C.quiet = true;
        else if (!strcmp(a, "--sieve-only")) C.sieve_only = true;
        else if (!strcmp(a, "--deep-sieve")) C.sieve_limit = (u32)parse_long(a, NEXT(), SIEVE_LIMIT_MIN, SIEVE_LIMIT_MAX);
        else if (!strcmp(a, "--stamp-limit")) C.stamp_limit = (u32)parse_long(a, NEXT(), 0, SIEVE_LIMIT_MAX);
        else if (!strcmp(a, "--seg-words")) C.seg_words = (u32)parse_long(a, NEXT(), 64, SEG_WORDS_MAX);
        else if (!strcmp(a, "--lattice-max-prime")) C.lattice_cap = (u32)parse_long(a, NEXT(), 2, LATTICE_PRIME_CAP);
        else if (!strcmp(a, "--min-line-bits")) { C.min_line_bits = parse_double(a, NEXT(), 0, 62); mlb_set = true; }
        else if (!strcmp(a, "--fmt128")) C.fmt128 = (int)parse_long(a, NEXT(), -1, 4096);
        else if (!strcmp(a, "--fmt64")) C.fmt64 = (int)parse_long(a, NEXT(), -1, 4096);
        else if (!strcmp(a, "--hot-limit")) C.hot_limit = (u32)parse_long(a, NEXT(), 0, SIEVE_LIMIT_MAX);
        else if (!strcmp(a, "--stamp-floor")) C.stamp_floor = (u32)parse_long(a, NEXT(), 0, SIEVE_LIMIT_MAX);
        else if (!strcmp(a, "--batch-units")) C.batch_units = (u32)parse_long(a, NEXT(), 0, G_UNITS_MAX);
        else if (!strcmp(a, "--stall-timeout")) C.stall_timeout = parse_double(a, NEXT(), 0, 1e9);
        else if (!strcmp(a, "--test-fault")) {
            /* die@N or stall@N: fail, or hang, after N batches. For the tests of the failure paths. */
            const char *v = NEXT(), *at = strchr(v, '@');
            C.fault_kind = at && !strncmp(v, "die@", 4) ? 1 : at && !strncmp(v, "stall@", 6) ? 2 : 0;
            if (!C.fault_kind) die("--test-fault takes die@N or stall@N, not '%s'", v);
            C.fault_after = (u32)parse_long(a, at + 1, 1, 1000000000);
        }
        else if (!strcmp(a, "--time") || !strcmp(a, "--max-time")) C.time_limit = parse_double(a, NEXT(), 0, 1e12);
        else if (!strcmp(a, "--seed")) {
            const char *v = NEXT();
            if (!parse_u64_dec(v, &C.seed)) die("--seed takes decimal digits without a leading zero, not '%s'", v);
            C.seed_set = true;
        }
        else if (!strcmp(a, "--uniform-bands")) C.uniform_bands = true;
        else if (!strcmp(a, "--test")) {
            test = true;
            if (i + 1 < argc && !strcmp(argv[i + 1], "long")) {
                test_long = true;
                i++;
            }
        }
        else if (!strcmp(a, "--validate-known")) {
            validate = 0;
            if (i + 1 < argc && argv[i + 1][0] != '-') validate = (int)parse_long(a, argv[++i], 1, KT_MAX_K);
        }
        else if (!strcmp(a, "--window-bits")) window_bits = (int)parse_long(a, NEXT(), 1, 62);
        else if (!strcmp(a, "--version")) { printf("%s %s\n", V10_NAME, V10_VERSION); return 0; }
        else if (!strcmp(a, "--help") || !strcmp(a, "-h")) { usage(); return 0; }
        else die("unknown option '%s' (see --help)", a);
#undef NEXT
    }
    if (argc == 1) {
        usage();
        return 1;
    }

    if (test || validate >= 0) {
        if ((test && validate >= 0) || C.pattern || bits_set || C.prefix || C.lo_str || C.hi_str || C.sequential || hunt
            || C.bits_min || C.bits_max || C.checkpoint || C.output || C.lanes != 1 || lane_set || C.sieve_only)
            die("--test and --validate-known take no search options");
        C.report = 0;
        C.quiet = true;
        C.seed = 40;
        if (test) {
            C.sieve_limit = SIEVE_LIMIT_DEF;
            return run_tests(test_long);
        }
        return run_validate(validate, window_bits);
    }

    if (!C.pattern) die("give a --pattern (for example --pattern KT18_P0); see --help");
    C.pat = pattern_or_die(C.pattern);
    if (C.sequential == hunt)
        die(hunt ? "--sequential and --hunt cannot be combined"
                 : "choose a mode: --sequential (complete sweep) or --hunt (random units)");
    /* A hunt draws and uploads every unit, so its units should be large. */
    if (hunt && !mlb_set) C.min_line_bits = MIN_LINE_BITS_HUNT;
    if (!C.lo_str != !C.hi_str) die("give both --lo and --hi");
    if (C.lo_str && (bits_set || C.prefix || C.bits_min || C.bits_max))
        die("--lo/--hi replace --bits, --prefix and --bits-min/--bits-max");
    if (C.bits_min || C.bits_max) {
        if (C.sequential) die("--bits-min/--bits-max are for hunting; sweep one band with --bits and --prefix");
        if (!C.bits_min || !C.bits_max || C.bits_min > C.bits_max) die("give both --bits-min and --bits-max, min <= max");
        if (C.prefix || bits_set) die("--bits/--prefix and --bits-min/--bits-max cannot be combined");
        C.bits = C.bits_min;
    } else {
        if (!bits_set && !C.lo_str) die("give the size of the bases: --bits N (or --lo/--hi, or --bits-min/--bits-max)");
        C.bits_min = C.bits_max = C.bits;
    }
    if (C.lane >= C.lanes || (C.lanes > 1 && !lane_set) || (lane_set && !C.sequential))
        die("lanes need --sequential, --prefix-lanes N and an explicit --prefix-lane-id in 0..N-1");
    if (C.resume && !C.checkpoint) die("--resume needs --checkpoint FILE");
    if (C.checkpoint && !C.sequential) die("--checkpoint is for --sequential sweeps");
    if (C.sieve_only && C.checkpoint)
        die("--sieve-only tests no candidate (a benchmark) and cannot be combined with --checkpoint");
    if (C.checkpoint && !C.output)
        die("--checkpoint needs --output FILE: the checkpoint vouches for the finds written there");
    if (!C.seed_set && getentropy(&C.seed, sizeof C.seed) != 0)
        C.seed = (u64)time(NULL) ^ ((u64)getpid() << 32) ^ (u64)(now_sec() * 1e6);
    if (C.output && C.checkpoint) {
        char *po = canonical_path(C.output), *pc = canonical_path(C.checkpoint);
        bool same = po && pc && !strcmp(po, pc);
        struct stat so, sc;
        if (stat(C.output, &so) == 0 && stat(C.checkpoint, &sc) == 0)
            same = same || (so.st_dev == sc.st_dev && so.st_ino == sc.st_ino);
        free(po);
        free(pc);
        if (same) die("--output and --checkpoint name the same file");
    }

    const double t_setup = now_sec();
    setup_search();
    if (!C.quiet) {
        print_setup();
        printf("Setup: %.3f s\n\n", now_sec() - t_setup);
    }

    ckpt_t ck;
    memset(&ck, 0, sizeof ck);
    if (C.checkpoint) {
        /* One run per checkpoint: the lock lasts until the process ends. */
        char *lk = xsprintf("%s.lock", C.checkpoint);
        const int lfd = open(lk, O_RDWR | O_CREAT, 0644);
        if (lfd < 0 || flock(lfd, LOCK_EX | LOCK_NB) != 0)
            die("checkpoint %s is in use by another run (lock file %s)", C.checkpoint, lk);
        free(lk);
        /* Fail now, not at the first checkpoint, when its directory is not writable. */
        char *tmp = xsprintf("%s.XXXXXX", C.checkpoint);
        const int fd = mkstemp(tmp);
        if (fd < 0) die("cannot create files next to checkpoint %s: %s", C.checkpoint, strerror(errno));
        close(fd);
        unlink(tmp);
        free(tmp);
        if (C.resume) read_checkpoint(&ck);
        else if (access(C.checkpoint, F_OK) == 0)
            /* Starting again would overwrite the progress recorded there. */
            die("checkpoint %s exists: add --resume to continue that sweep, or remove the file to start it again",
                C.checkpoint);
    }
    if (C.output) {
        const range_t *R = &g_ranges[0];
        char *lo = mpz_get_str(NULL, 16, R->lo), *hi = mpz_get_str(NULL, 16, R->hi);
        g_head = C.sequential
                     ? xsprintf("# %s %s pattern=%s lo=0x%s hi=0x%s lane=%u/%u sieve=%u lattice=%u# sweep%s",
                                V10_NAME, V10_VERSION, C.pattern, lo, hi, C.lane, C.lanes, g_eng.sieve_limit,
                                g_eng.lat_max, C.sieve_only ? " sieve-only" : "")
                     : xsprintf("# %s %s pattern=%s bits=%d..%d%s%s sieve=%u lattice=%u# hunt%s", V10_NAME, V10_VERSION,
                                C.pattern, C.bits_min, C.bits_max, C.prefix ? " prefix=" : "",
                                C.prefix ? C.prefix : "", g_eng.sieve_limit, g_eng.lat_max,
                                C.sieve_only ? " sieve-only" : "");
        free(lo);
        free(hi);
        open_output(&ck);
        if (C.checkpoint && !C.resume) {
            /* The first checkpoint, before the header and before any work:
             * from here on a stop at any moment, the first second included,
             * leaves a checkpoint that --resume continues from. */
            tally_t first;
            memset(&first, 0, sizeof first);
            first.end = g_first_unit;
            if (!save_progress(first)) return 3;
        }
        char *hdr = C.resume ? xsprintf("%s started=%ld resumed=%" PRIu64 "\n", g_head, (long)time(NULL), ck.next)
                  : C.sequential ? xsprintf("%s started=%ld\n", g_head, (long)time(NULL))
                                 : xsprintf("%s seed=%" PRIu64 " started=%ld\n", g_head, C.seed, (long)time(NULL));
        out_puts(hdr);
        out_flush();
        free(hdr);
        if (atomic_load(&g_io_failed)) return 3;
    }

    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = on_signal;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);
    signal(SIGPIPE, SIG_IGN);               /* a closed stdout is a write error, not a death */

    if (C.sequential) {
        if (C.resume) {
            g_resume_from = ck.next;
            g_tally_base.pos = ck.pos;
            g_tally_base.surv = ck.surv;
            g_tally_base.prp = ck.prp;
            g_tally_base.cand = ck.cand;
            g_tally_base.hits = ck.hits;
            if (!C.quiet)
                printf("Resuming at unit %" PRIu64 " (units %" PRIu64 "..%" PRIu64 ")\n", g_resume_from,
                       g_first_unit, g_total_units);
        }
        atomic_store(&g_next_unit, g_resume_from);
    }
    double t0 = now_sec();
    bool complete = run_workers();
    const bool ok = finish_run(now_sec() - t0, complete);
    free(ck.out_path);
    free(g_out_path);
    free(g_head);
    teardown_search();
    return ok ? 0 : 3;
}
