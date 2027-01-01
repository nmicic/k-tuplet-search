// SPDX-License-Identifier: Apache-2.0
// Single-thread CPU port of kt_stage0_to_fermat_v7_kernel in kt_filter_v8.cu.
#pragma once

#include <algorithm>
#include <array>
#include <vector>
#include <stdexcept>
#include <gmp.h>
extern "C" {
#include "ktuplet_pattern.h"
}
#include "kt_verify.h"
#include "kt_wheel.h"
#include "tile_sieve.h"

using U128 = kt_uint128;

enum Variant { V8, Primes, Barrett, Reuse, Mont, Tile, Words, Hybrid, Variants };
constexpr const char *names[] = {"v8", "primes", "barrett", "reuse", "mont", "tile", "words", "hybrid"};
static_assert(sizeof(names) / sizeof(*names) == Variants);

// v8 uses three 64-bit remainders for a 128-bit input (kt_u128_mod_u32).
inline uint32_t v8_mod(U128 n, uint32_t q) {
    uint64_t r = uint64_t(n >> 64) % q;
    r = ((r << 32) | uint32_t(n >> 32)) % q;
    return ((r << 32) | uint32_t(n)) % q;
}

// Host equivalent of kt_u128_mulmod/powmod. Inputs are reduced, n < 2^127.
inline int top_bit(U128 x) {
    if (uint64_t hi = x >> 64) return 127 - __builtin_clzll(hi);
    return x ? 63 - __builtin_clzll(uint64_t(x)) : -1;
}

inline U128 v8_mul(U128 a, U128 b, U128 n) {
    U128 r = 0;
    for (int bit = top_bit(b); bit >= 0; --bit) {
        r += r;
        if (r >= n) r -= n;
        if ((b >> bit) & 1) {
            r += a;
            if (r >= n) r -= n;
        }
    }
    return r;
}

inline bool v8_fermat(U128 n) {
    U128 r = 1, e = n - 1;
    for (int bit = top_bit(e); bit >= 0; --bit) {
        r = v8_mul(r, r, n);
        if ((e >> bit) & 1) r = v8_mul(r, 2, n);
    }
    return r == 1;
}

struct Work {
    U128 base;  // multiple of the modulus
    const uint64_t *offsets;
    size_t count;
    unsigned tiles;
    uint64_t size() const { return count * uint64_t(tiles); }
};

enum Stage : uint8_t { L2, Ext, Line, Fermat, Prover, Hit };
struct Result {
    uint64_t rejected[5]{};
    std::vector<U128> hits;
    // Only the untimed differential pass requests one decision byte per candidate.
    std::vector<uint8_t> trace;
    uint64_t passed_line() const { return rejected[Fermat] + rejected[Prover] + hits.size(); }
    void mark(size_t id, Stage stage) {
        if (stage < Hit) ++rejected[stage];
        if (!trace.empty()) trace[id] = stage;
    }
};

class Filter {
    const KTupletPattern &p;
    const uint64_t M;
    KtV7rTables fixed{}, dynamic{};
    uint64_t masks[KT_V7R_LINE_COUNT * KT_V7R_LINE_KILL_WORDS]{};
    TileSieve sieve;
    // Hybrid: one 64-tile kill word for each possible n mod q, q < 100.
    uint64_t kill[KT_V7R_MAX_CHEAP][97]{};
    uint32_t advance[KT_V7R_MAX_CHEAP]{};
    uint32_t line_step[KT_V7R_LINE_COUNT]{};

    template<bool Fast>
    void finish(U128 n, size_t id, Result &out) const {
        for (int i = 0; i < p.k; ++i) {
            U128 member = n + p.offsets[i];
            if (!(Fast ? kt_fermat2_mont(member) : v8_fermat(member))) {
                out.mark(id, Fermat);
                return;
            }
        }
        mpz_t number, scratch;
        mpz_inits(number, scratch, nullptr);
        u128_to_mpz(number, n);
        bool hit = verify_tuplet_gmp(number, &p, scratch);
        mpz_clears(number, scratch, nullptr);
        if (hit) out.hits.push_back(n);
        out.mark(id, hit ? Hit : Prover);
    }

    template<Variant V>
    void cascade(const Work &w, Result &out) const {
        const auto &tab = V == V8 ? fixed : dynamic;
        constexpr unsigned span = V >= Reuse ? 16 : 1;
        uint16_t residues[span * KT_V7R_NRES];
        for (unsigned first = 0; first < w.tiles; first += span) {
            const unsigned nt = std::min(span, w.tiles - first);
            const U128 base = w.base + U128(first) * M;
            if constexpr (V >= Barrett)
                kt_v7r_tile_residues(base, M, nt, &tab, residues);
            else
                for (int i = 0; i < tab.n_cheap; ++i)
                    residues[i] = v8_mod(base, tab.cheap_q[i]);

            for (size_t j = 0; j < w.count; ++j) {
                const uint64_t off = w.offsets[j];
                uint32_t cached[KT_V7R_MAX_CHEAP];
                if constexpr (V >= Reuse)
                    for (int i = 0; i < tab.n_cheap; ++i)
                        cached[i] = kt_mod_u64_bar(off, tab.cheap_q[i], tab.cheap_m[i]);

                for (unsigned t = 0; t < nt; ++t) {
                    const auto *tr = residues + t * KT_V7R_NRES;
                    const size_t id = (first + t) * w.count + j;
                    int i = 0;
                    for (; i < tab.n_cheap; ++i) {
                        uint32_t q = tab.cheap_q[i];
                        uint32_t r;
                        if constexpr (V >= Reuse) r = cached[i];
                        else if constexpr (V >= Barrett) r = kt_mod_u64_bar(off, q, tab.cheap_m[i]);
                        else r = off % q;
                        r += tr[i];
                        if (r >= q) r -= q;
                        if (kt_bit128(r, tab.cheap_lo[i], tab.cheap_hi[i])) break;
                    }
                    if (i < tab.n_cheap) {
                        out.mark(id, i < tab.n_cheap_lt64 ? L2 : Ext);
                        continue;
                    }
                    const U128 n = base + U128(t) * M + off;
                    for (i = 0; i < KT_V7R_LINE_COUNT; ++i) {
                        uint32_t q = tab.line_q[i], r;
                        if constexpr (V >= Barrett) {
                            r = tr[KT_V7R_MAX_CHEAP + i] + kt_mod_u64_bar(off, q, tab.line_m[i]);
                            if (r >= q) r -= q;
                        } else r = v8_mod(n, q);
                        if ((masks[i * KT_V7R_LINE_KILL_WORDS + (r >> 6)] >> (r & 63)) & 1) break;
                    }
                    if (i < KT_V7R_LINE_COUNT) out.mark(id, Line);
                    else finish<(V == Mont)>(n, id, out);
                }
            }
        }
    }

    // CPU adaptation of word patterns. Only sieve the dense primes with
    // bitmaps, then use the line filter on the few remaining set bits.
    void hybrid(const Work &w, Result &out) const {
        const auto &tab = dynamic;
        uint16_t tr[KT_V7R_NRES];
        kt_v7r_tile_residues(w.base, M, 1, &tab, tr);
        for (size_t j = 0; j < w.count; ++j) {
            const uint64_t off = w.offsets[j];
            uint32_t r[KT_V7R_MAX_CHEAP];
            for (int i = 0; i < tab.n_cheap; ++i) {
                uint32_t q = tab.cheap_q[i];
                r[i] = tr[i] + kt_mod_u64_bar(off, q, tab.cheap_m[i]);
                if (r[i] >= q) r[i] -= q;
            }
            for (unsigned t = 0; t < w.tiles; t += 64) {
                unsigned len = std::min(64u, w.tiles - t);
                uint64_t live = UINT64_MAX >> (64 - len), after_l2 = live;
                for (int i = 0; i < tab.n_cheap; ++i) {
                    live &= ~kill[i][r[i]];
                    if (i + 1 == tab.n_cheap_lt64) after_l2 = live;
                    r[i] += advance[i];
                    if (r[i] >= tab.cheap_q[i]) r[i] -= tab.cheap_q[i];
                }
                unsigned pass_l2 = __builtin_popcountll(after_l2);
                out.rejected[L2] += len - pass_l2;
                out.rejected[Ext] += pass_l2 - __builtin_popcountll(live);
                if (!out.trace.empty()) {
                    for (unsigned b = 0; b < len; ++b) {
                        if (!((after_l2 >> b) & 1)) out.trace[(t + b) * w.count + j] = L2;
                        else if (!((live >> b) & 1)) out.trace[(t + b) * w.count + j] = Ext;
                    }
                }
                while (live) {
                    unsigned tile = t + __builtin_ctzll(live);
                    live &= live - 1;
                    const U128 n = w.base + U128(tile) * M + off;
                    int i = 0;
                    for (; i < KT_V7R_LINE_COUNT; ++i) {
                        uint32_t q = tab.line_q[i];
                        // off < 47# and tile * (M mod q) < 2^42, so the sum fits.
                        uint64_t delta = off + uint64_t(tile) * line_step[i];
                        uint32_t s = tr[KT_V7R_MAX_CHEAP + i] + kt_mod_u64_bar(delta, q, tab.line_m[i]);
                        if (s >= q) s -= q;
                        if ((masks[i * KT_V7R_LINE_KILL_WORDS + (s >> 6)] >> (s & 63)) & 1) break;
                    }
                    if (i == KT_V7R_LINE_COUNT) finish<true>(n, tile * w.count + j, out);
                }
            }
        }
    }

    template<bool UseWords>
    void tiles(const Work &w, Result &out) {
        for (unsigned first = 0; first < w.tiles; first += 1024) {
            const unsigned nt = std::min(1024u, w.tiles - first);
            const U128 base = w.base + U128(first) * M;
            sieve.start(base);
            for (size_t j = 0; j < w.count; ++j) {
                uint32_t bitmap[32];
                sieve.strike<UseWords>(w.offsets[j], bitmap, nt);
                for (unsigned t = 0; t < nt; t += 32) {
                    uint32_t live = ~bitmap[t / 32] & (UINT32_MAX >> (32 - std::min(32u, nt - t)));
                    while (live) {
                        unsigned tile = t + __builtin_ctz(live);
                        live &= live - 1;
                        finish<true>(base + U128(tile) * M + w.offsets[j],
                                     (first + tile) * w.count + j, out);
                    }
                }
            }
        }
    }

public:
    Filter(const KTupletPattern &pattern, uint64_t modulus)
        : p(pattern), M(modulus), sieve(p.offsets, p.k, M) {
        // v8 always checks the primes above 37, even on quotient wheels.
        constexpr uint64_t primorial37 = 7420738134810ULL;
        if (kt_v7r_build_tables(p.offsets, p.k, primorial37, &fixed) ||
            kt_v7r_build_tables(p.offsets, p.k, M, &dynamic))
            throw std::runtime_error("prime table capacity exceeded");
        uint32_t h[KT_MAX_K];
        std::copy_n(p.offsets, p.k, h);
        // Build the reference masks independently with the original v8 code.
        uint64_t ext[14];
        for (int i = 0; i < 6; ++i)
            fixed.cheap_lo[i] = kt_forbidden_mask_u64(h, p.k, fixed.cheap_q[i]);
        for (int i = 6; i < 13; ++i) {
            kt_forbidden_mask_u128(h, p.k, fixed.cheap_q[i], &fixed.cheap_lo[i], &fixed.cheap_hi[i]);
            ext[2 * (i - 6)] = fixed.cheap_lo[i];
            ext[2 * (i - 6) + 1] = fixed.cheap_hi[i];
        }
        for (int i = 0; i < KT_V7R_LINE_COUNT; ++i) {
            kt_forbidden_mask_packed(h, p.k, fixed.line_q[i],
                masks + i * KT_V7R_LINE_KILL_WORDS, KT_V7R_LINE_KILL_WORDS);
            line_step[i] = M % fixed.line_q[i];
        }
        if (auto ref = kt_filter_canonical_lookup(p.name)) {
            if (ref->l2_hash != kt_wheel_fnv1a64_u64_array(fixed.cheap_lo, 6) ||
                ref->ext_l2_hash != kt_wheel_fnv1a64_u64_array(ext, 14) ||
                ref->line_hash != kt_wheel_fnv1a64_u64_array(masks, std::size(masks)))
                throw std::runtime_error("v8 canonical mask mismatch");
        }
        for (int i = 0; i < dynamic.n_cheap; ++i) {
            uint32_t q = dynamic.cheap_q[i], step = M % q;
            advance[i] = (64 * step) % q;
            for (uint32_t r = 0; r < q; ++r)
                for (unsigned t = 0; t < 64; ++t)
                    if (kt_bit128((r + t * step) % q, dynamic.cheap_lo[i], dynamic.cheap_hi[i]))
                        kill[i][r] |= uint64_t(1) << t;
        }
    }

    Result run(Variant v, const Work &w, bool trace = false) {
        Result out;
        if (trace) out.trace.resize(w.size(), Line);
        switch (v) {
            case V8:      cascade<V8>(w, out); break;
            case Primes:  cascade<Primes>(w, out); break;
            case Barrett: cascade<Barrett>(w, out); break;
            case Reuse:   cascade<Reuse>(w, out); break;
            case Mont:    cascade<Mont>(w, out); break;
            case Tile:    tiles<false>(w, out); break;
            case Words:   tiles<true>(w, out); break;
            case Hybrid:  hybrid(w, out); break;
            default: throw std::invalid_argument("invalid variant");
        }
        if (v >= Tile)
            out.rejected[Line] = w.size() - out.rejected[L2] - out.rejected[Ext] - out.passed_line();
        std::sort(out.hits.begin(), out.hits.end());
        return out;
    }
};
