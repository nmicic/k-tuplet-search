// SPDX-License-Identifier: Apache-2.0
/* test_v7r.cpp -- Checks for arithmetic, tile boundaries and wheel selection.
 * Build: g++ -O2 -std=c++17 -I. test_v7r.cpp -o test_v7r && ./test_v7r
 * Every check compares the new arithmetic with the v8 logic or brute force. */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <random>
#include "kt_v7r_host.h"

static std::mt19937_64 rng(20261227);
static int g_fail = 0;
#define CHECK(c, ...) do { if (!(c)) { if (g_fail < 20) { printf("FAIL: "); printf(__VA_ARGS__); printf("\n"); } g_fail++; } } while (0)

static std::vector<uint32_t> primes_upto(uint32_t n) {
    std::vector<char> s(n + 1, 1); std::vector<uint32_t> p; s[0] = s[1] = 0;
    for (uint32_t i = 2; i <= n; i++) if (s[i]) { p.push_back(i); for (uint64_t j = (uint64_t)i * i; j <= n; j += i) s[j] = 0; }
    return p;
}

/* ---------- 1. Barrett ---------- */
static void test_barrett() {
    auto P = primes_upto(65535);
    long n = 0;
    for (uint32_t q : P) {
        uint64_t m = kt_bar_m64(q); uint32_t m32 = kt_bar_m32(q);
        uint64_t edge[] = {0, 1, q - 1ull, q, q + 1ull, ~0ull, ~0ull - q, (~0ull / q) * q, (~0ull / q) * q - 1};
        for (uint64_t x : edge) { CHECK(kt_mod_u64_bar(x, q, m) == x % q, "u64 edge q=%u", q); n++; }
        for (int i = 0; i < 300; i++) {
            uint64_t x = rng(); CHECK(kt_mod_u64_bar(x, q, m) == x % q, "u64 q=%u", q);
            uint32_t y = (uint32_t)rng(); CHECK(kt_mod_u32_bar(y, q, m32) == y % q, "u32 q=%u", q); n += 2;
        }
    }
    for (int i = 0; i < 200000; i++) {                 /* arbitrary divisors up to 2^32-1 */
        uint32_t q = 2 + (uint32_t)(rng() % 0xFFFFFFFDull); uint64_t x = rng();
        CHECK(kt_mod_u64_bar(x, q, kt_bar_m64(q)) == x % q, "u64 big q=%u", q); n++;
    }
    printf("[1] Barrett u64/u32 vs %%: %ld cases, %s\n", n, g_fail ? "FAILURES" : "all equal");
}

/* ---------- 2. one shared mask for primes above the diameter ---------- */
static void test_large_prime(const int *H, int k, const char *name) {
    int D = H[k - 1]; uint64_t lo = 0, hi = 0;
    for (int i = 0; i < k; i++) { if (H[i] < 64) lo |= 1ull << H[i]; else hi |= 1ull << (H[i] - 64); }
    auto P = primes_upto(20000); long n = 0; int f0 = g_fail;
    for (uint32_t q : P) {
        if ((int)q <= D) continue;
        uint32_t lim = q < 3000 ? q : 4000;
        for (uint32_t s = 0; s < lim; s++) {
            uint32_t r = q < 3000 ? s : (uint32_t)(rng() % q);
            if (s < 120 && q >= 3000) r = q - s - 1;    /* hit the dangerous end too */
            int brute = 0; for (int i = 0; i < k; i++) if ((r + (uint32_t)H[i]) % q == 0) brute = 1;
            CHECK(brute == kt_large_prime_kills(r, q, lo, hi, (uint32_t)D), "%s q=%u r=%u", name, q, r); n++;
        }
    }
    printf("[2] shared mask for q > %d (%s): %ld cases, %s\n", D, name, n, g_fail == f0 ? "all equal" : "FAILURES");
}

/* ---------- 3. tile sieve strike positions vs brute force ---------- */
static void test_strike(const int *H, int k, uint64_t M, const char *name, int bits) {
    KtTsTables S; CHECK(kt_ts_build_tables(M, 863, &S) == 0, "ts tables");
    uint8_t H8[32]; for (int i = 0; i < k; i++) H8[i] = (uint8_t)H[i];
    const uint32_t T = 1024; long n = 0; int f0 = g_fail;
    for (int trial = 0; trial < 12; trial++) {
        kt_uint128 seg = (((kt_uint128)1 << (bits - 1)) / M + (rng() % 1000000)) * M;
        uint64_t off = rng() % M;
        std::vector<uint32_t> all(T / 32, 0), brute_all(T / 32, 0);
        for (int j = 0; j < S.n; j++) {
            uint32_t q = S.q[j];
            uint32_t r0 = (uint32_t)(seg % q) + kt_mod_u64_bar(off, q, S.m64[j]); if (r0 >= q) r0 -= q;
            std::vector<uint32_t> bm(T / 32, 0);
            kt_strike_prime(bm.data(), 1, T, q, S.m32[j], r0, S.mq_inv[j], H8, k);
            for (uint32_t t = 0; t < T; t++) {
                kt_uint128 nn = seg + (kt_uint128)t * M + off; uint32_t nq = (uint32_t)(nn % q);
                int brute = 0; for (int i = 0; i < k; i++) if ((nq + (uint32_t)H[i]) % q == 0) brute = 1;
                int got = (bm[t >> 5] >> (t & 31)) & 1;
                CHECK(brute == got, "%s strike q=%u t=%u", name, q, t); n++;
                if (brute) brute_all[t >> 5] |= 1u << (t & 31);
            }
            for (uint32_t w = 0; w < T / 32; w++) all[w] |= bm[w];
        }
        CHECK(all == brute_all, "%s combined bitmap", name);
    }
    printf("[3] tile-sieve strikes (%s, %d sieve primes, T=1024): %ld cases, %s\n", name, S.n, n, g_fail == f0 ? "all equal" : "FAILURES");
}

/* ---------- 4. Montgomery vs the bit-serial algorithm of kt_u128.h ---------- */
static kt_uint128 ref_mulmod(kt_uint128 a, kt_uint128 b, kt_uint128 m) {
    a %= m; kt_uint128 r = 0;
    for (int bit = 127; bit >= 0; bit--) { r <<= 1; if (r >= m) r -= m; if ((b >> bit) & 1) { r += a; if (r >= m) r -= m; } }
    return r;
}
static int ref_fermat2(kt_uint128 n) {
    kt_uint128 e = n - 1, r = 1, b = 2 % n;
    for (int bit = 127; bit >= 0; bit--) { r = ref_mulmod(r, r, n); if ((e >> bit) & 1) r = ref_mulmod(r, b, n); }
    return r == 1;
}
static kt_uint128 rand_u128_bits(int lo_bits, int hi_bits) {
    int b = lo_bits + (int)(rng() % (uint64_t)(hi_bits - lo_bits + 1));
    kt_uint128 v = ((kt_uint128)rng() << 64) | rng();
    v &= (((kt_uint128)1) << b) - 1; v |= ((kt_uint128)1) << (b - 1);
    return v;
}
static void test_montgomery() {
    long n = 0; int f0 = g_fail;
    for (int trial = 0; trial < 2000; trial++) {
        kt_uint128 N = rand_u128_bits(66, 126) | 1;
        kt_mont_ctx c = kt_mont_init(N);
        kt_uint128 r2 = 1; for (int i = 0; i < 256; i++) { r2 <<= 1; if (r2 >= N) r2 -= N; }   /* 2^256 mod N */
        for (int i = 0; i < 50; i++) {
            kt_uint128 a = (((kt_uint128)rng() << 64) | rng()) % N, b = (((kt_uint128)rng() << 64) | rng()) % N;
            kt_uint128 got = kt_mont_mul(kt_mont_mul(a, b, &c), r2, &c);       /* = a*b mod N */
            CHECK(got == ref_mulmod(a, b, N), "mont_mul"); n++;
        }
    }
    int primes = 0;
    for (int trial = 0; trial < 20000; trial++) {
        kt_uint128 N = rand_u128_bits(90, 104) | 1;
        int a = kt_fermat2_mont(N), b = ref_fermat2(N); primes += b;
        CHECK(a == b, "fermat mismatch"); n++;
    }
    const kt_uint128 rec = ((kt_uint128)5939475363ull * 1000000000000000000ull) + 571138621950554773ull;  /* 18-tuplet base */
    const int H18[] = {0,4,6,10,16,18,24,28,30,34,40,46,48,54,58,60,66,70};
    for (int h : H18) { CHECK(kt_fermat2_mont(rec + h) == 1, "18-tuplet member +%d", h); n++; }
    const kt_uint128 comp = ((kt_uint128)5883373001ull * 1000000000000000000ull) + 801347940250339983ull;  /* = 900139 * ... */
    CHECK(comp % 900139 == 0 && kt_fermat2_mont(comp) == 0, "known composite"); n++;
    printf("[4] Montgomery mulmod + Fermat vs bit-serial reference: %ld cases (%d base-2 probable primes among random n), %s\n",
           n, primes, g_fail == f0 ? "all equal" : "FAILURES");
}

/* ---------- 5. old v8 cascade vs new arithmetic on random real candidates ---------- */
static const uint32_t OLD_L2[6]  = {41, 43, 47, 53, 59, 61};
static const uint32_t OLD_EXT[7] = {67, 71, 73, 79, 83, 89, 97};

static int fbd(uint32_t r, uint32_t q, const int *H, int k) {           /* n == r (mod q) kills a member? */
    for (int i = 0; i < k; i++) if ((r + (uint32_t)H[i] % q) % q == 0) return 1;
    return 0;
}
/* v8: s_tile = tile_base mod q (u128), off_q = off % q (u64), r = s_tile + off_q; line: cand mod q (u128). */
static int old_stage(kt_uint128 tile_base, uint64_t off, const int *H, int k, const KtV7rTables &T) {
    for (uint32_t q : OLD_L2)  { uint32_t r = (uint32_t)(tile_base % q) + (uint32_t)(off % q); if (r >= q) r -= q; if (fbd(r, q, H, k)) return 0; }
    for (uint32_t q : OLD_EXT) { uint32_t r = (uint32_t)(tile_base % q) + (uint32_t)(off % q); if (r >= q) r -= q; if (fbd(r, q, H, k)) return 1; }
    kt_uint128 cand = tile_base + off;
    for (int j = 0; j < KT_V7R_LINE_COUNT; j++) { uint32_t q = T.line_q[j]; if (fbd((uint32_t)(cand % q), q, H, k)) return 2; }
    return 3;
}
/* v7r: dynamic cheap list, host tile residues, Barrett offset residues, v8 line-kill table. */
static int new_stage(const uint16_t *tres, uint64_t off, const KtV7rTables &T, const uint64_t *line_kill) {
    for (int i = 0; i < T.n_cheap; i++) {
        uint32_t q = T.cheap_q[i], r = tres[i] + kt_mod_u64_bar(off, q, T.cheap_m[i]); if (r >= q) r -= q;
        if (kt_bit128(r, T.cheap_lo[i], T.cheap_hi[i])) return i < T.n_cheap_lt64 ? 0 : 1;
    }
    for (int j = 0; j < KT_V7R_LINE_COUNT; j++) {
        uint32_t q = T.line_q[j], r = tres[KT_V7R_MAX_CHEAP + j] + kt_mod_u64_bar(off, q, T.line_m[j]); if (r >= q) r -= q;
        if ((line_kill[j * KT_V7R_LINE_KILL_WORDS + (r >> 6)] >> (r & 63)) & 1) return 2;
    }
    return 3;
}
static uint64_t random_admissible_offset(const int *H, int k, const std::vector<uint32_t> &wp, uint64_t M) {
    kt_uint128 off = 0;
    for (uint32_t p : wp) {
        uint32_t a; do { a = (uint32_t)(rng() % p); } while (fbd(a, p, H, k));
        uint64_t Mp = M / p; uint32_t inv = kt_inv_mod((uint32_t)(Mp % p), p);
        off = (off + (kt_uint128)Mp * ((uint64_t)a * inv % p)) % M;
    }
    return (uint64_t)off;
}
static void test_cascade(const char *name, const int *H, int k, const std::vector<uint32_t> &wheel, int bits, int samples) {
    uint64_t M = 1; for (uint32_t p : wheel) M *= p;
    std::vector<uint32_t> dropped;
    for (uint32_t p : primes_upto(wheel.back())) if (M % p) dropped.push_back(p);
    KtV7rTables T; CHECK(kt_v7r_build_tables(H, k, M, &T) == 0, "tables %s", name);
    std::vector<uint64_t> lk(KT_V7R_LINE_COUNT * KT_V7R_LINE_KILL_WORDS); kt_v7r_line_kill(H, k, &T, lk.data());
    const unsigned TT = 16; std::vector<uint16_t> tres(TT * KT_V7R_NRES);
    long cnt_old[4] = {0}, cnt_new[4] = {0}, same = 0, extra_true = 0, extra_bad = 0, new_only_pass = 0;
    int f0 = g_fail;
    for (int s = 0; s < samples; s += TT) {
        const kt_uint128 lo = (kt_uint128)1 << (bits - 1);
        const kt_uint128 room = lo / M - TT;
        kt_uint128 cursor = (lo / M + 1 + rng() % (room < 100000000 ? (uint64_t)room : 100000000)) * M;
        kt_v7r_tile_residues(cursor, M, TT, &T, tres.data());
        uint64_t off = random_admissible_offset(H, k, wheel, M);
        for (unsigned t = 0; t < TT; t++) {
            kt_uint128 tb = cursor + (kt_uint128)t * M;
            int a = old_stage(tb, off, H, k, T), b = new_stage(&tres[t * KT_V7R_NRES], off, T, lk.data());
            cnt_old[a]++; cnt_new[b]++;
            if (a == b) { same++; continue; }
            if (b == 3 && a != 3) { new_only_pass++; continue; }          /* must never happen */
            /* new kills earlier: only allowed through a prime the old cascade never checked */
            kt_uint128 n = tb + off; bool real = false;
            for (uint32_t p : dropped) for (int i = 0; i < k; i++) if ((n + H[i]) % p == 0) real = true;
            (real && b == 0 ? extra_true : extra_bad)++;
        }
    }
    CHECK(new_only_pass == 0 && extra_bad == 0, "%s: new_only_pass=%ld extra_bad=%ld", name, new_only_pass, extra_bad);
    printf("[5] %-24s cheap primes:", name);
    for (int i = 0; i < T.n_cheap; i++) printf(" %u", T.cheap_q[i]);
    printf("\n    %ld candidates: identical decision %ld; new kills earlier via a prime the wheel dropped %ld (all real: %s)\n",
           (long)samples, same, extra_true + extra_bad, extra_bad ? "NO" : "yes");
    printf("    old stage counts L2/ext/line/pass = %ld/%ld/%ld/%ld   new = %ld/%ld/%ld/%ld  %s\n",
           cnt_old[0], cnt_old[1], cnt_old[2], cnt_old[3], cnt_new[0], cnt_new[1], cnt_new[2], cnt_new[3],
           g_fail == f0 ? "" : "FAILURES");
}

int main() {
    const int KT18_P0[] = {0,4,6,10,16,18,24,28,30,34,40,46,48,54,58,60,66,70};
    const int KT19_P0[] = {0,4,6,10,12,16,24,30,34,40,42,46,52,54,60,66,70,72,76};
    const int KT22_P3[] = {0,6,8,14,18,20,24,30,36,38,44,48,50,56,60,66,74,78,80,84,86,90};
    const int KT24_P3[] = {0,4,6,10,16,18,24,28,30,34,40,46,48,54,58,60,66,70,76,84,88,94,96,100};
    auto pr = [](uint32_t hi) { return primes_upto(hi); };
    auto drop = [](std::vector<uint32_t> v, std::vector<uint32_t> d) { std::vector<uint32_t> o; for (auto p : v) { bool x = false; for (auto q : d) x |= p == q; if (!x) o.push_back(p); } return o; };

    test_barrett();
    test_large_prime(KT18_P0, 18, "KT18_P0"); test_large_prime(KT24_P3, 24, "KT24_P3");
    test_strike(KT18_P0, 18, 13082761331670030ull, "KT18_P0 @ 43#", 93);
    test_strike(KT22_P3, 22, 614889782588491410ull, "KT22_P3 @ 47#", 100);
    test_montgomery();
    test_cascade("KT18_P0 @ 43#, 93 bits",  KT18_P0, 18, pr(43), 93, 400000);
    test_cascade("KT22_P3 @ 47#, 100 bits", KT22_P3, 22, pr(47), 100, 400000);
    test_cascade("KT24_P3 @ 47#, 80 bits",  KT24_P3, 24, pr(47), 80, 400000);
    test_cascade("KT19_P0 @ 37#, 100 bits", KT19_P0, 19, pr(37), 100, 400000);
    test_cascade("KT19_P0 @ 47#/31",        KT19_P0, 19, drop(pr(47), {31}), 100, 400000);
    test_cascade("KT19_P0 @ 47#/31/17",     KT19_P0, 19, drop(pr(47), {31, 17}), 100, 400000);
    printf("\n%s (%d failures)\n", g_fail ? "SOME CHECKS FAILED" : "ALL CHECKS PASSED", g_fail);
    return g_fail != 0;
}
