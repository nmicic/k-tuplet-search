// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <iterator>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

extern "C" {
#include "ktuplet_pattern.h"
}
#include "kt_wheel.h"
#include "kt_v7r_host.h"

class Wheel {
    struct FullWheel {
        kt_wheel_t value{};
        ~FullWheel() { kt_wheel_free(&value); }
    } full;
    std::vector<uint64_t> sampled;

    // One mixed-radix digit selects an allowed residue modulo q.
    struct Digit {
        uint64_t prefix;  // product of earlier primes
        uint32_t q, inverse;
        std::vector<uint32_t> allowed;
    };

    void sample_offsets(const std::vector<Digit> &digits) {
        // Floyd's algorithm samples ranks without replacement. For dense
        // samples, draw the omitted ranks to keep the auxiliary set small.
        const uint64_t draws = std::min<uint64_t>(count, total - count);
        std::unordered_set<uint64_t> ranks;
        ranks.reserve(draws);
        std::mt19937_64 rng(20261227);
        for (uint64_t j = total - draws; j < total; ++j) {
            // Unbiased draw on [0,j], identical across C++ standard libraries.
            const uint64_t bound = j + 1, threshold = -bound % bound;
            uint64_t x;
            do { x = rng(); } while (x < threshold);
            if (!ranks.insert(x % bound).second) ranks.insert(j);
        }

        sampled.reserve(count);
        auto append = [&](uint64_t rank) {
            uint64_t x = 0;
            for (const auto &d : digits) {
                uint32_t r = d.allowed[rank % d.allowed.size()];
                rank /= d.allowed.size();
                x += d.prefix * (((r + d.q - x % d.q) * d.inverse) % d.q);
            }
            sampled.push_back(x);
        };
        if (draws == count) {
            for (uint64_t rank : ranks) append(rank);
        } else {
            for (uint64_t rank = 0; rank < total; ++rank)
                if (!ranks.count(rank)) append(rank);
        }
        std::sort(sampled.begin(), sampled.end());
        offsets = sampled.data();
    }

public:
    uint64_t modulus = 1, total = 1;
    std::string name;
    std::vector<uint32_t> dropped;
    const uint64_t *offsets = nullptr;
    size_t count = 0;

    Wheel(const Wheel &) = delete;
    Wheel &operator=(const Wheel &) = delete;

    Wheel(const KTupletPattern &p, const std::string &expr, size_t sample,
          size_t max_offsets = SIZE_MAX) {
        constexpr uint32_t catalog[] = {2,3,5,7,11,13,17,19,23,29,31,37,41,43,47};
        constexpr size_t cap = 4ULL << 30;
        uint32_t primes[KT_WHEEL_EXPR_MAX_PRIMES], pat[KT_MAX_K];
        char canon[KT_WHEEL_EXPR_CANON_LEN], err[160];
        int n, ceiling;
        if (kt_wheel_parse_expr(expr.c_str(), catalog, std::size(catalog), primes, &n,
                                &ceiling, canon, sizeof canon, err, sizeof err))
            throw std::runtime_error(err);
        if (catalog[ceiling] < 37 || primes[0] != 2)
            throw std::runtime_error("wheel ceiling must be 37..47 and must retain 2");
        if (25 - n > KT_V7R_MAX_CHEAP)  // 25 primes below 100
            throw std::runtime_error("too many dropped primes for the cheap filter");
        name = canon;
        for (int i = 0; i <= ceiling; ++i)
            if (!std::binary_search(primes, primes + n, catalog[i])) dropped.push_back(catalog[i]);

        if (p.k < 1 || p.k > KT_MAX_K || p.offsets[0] != 0)
            throw std::runtime_error("invalid tuple pattern");
        std::copy_n(p.offsets, p.k, pat);
        std::vector<Digit> digits;
        for (int i = 0; i < n; ++i) {
            uint32_t q = primes[i];
            digits.push_back({modulus, q, kt_inv_mod(uint32_t(modulus % q), q), {}});
            auto &allowed = digits.back().allowed;
            uint64_t mask = kt_forbidden_mask_u64(pat, p.k, q);
            for (uint32_t r = 0; r < q; ++r)
                if (!(mask & (1ULL << r))) allowed.push_back(r);
            if (allowed.empty()) throw std::runtime_error("inadmissible tuple pattern");
            modulus *= q;
            total *= allowed.size();
        }

        const auto *ref = kt_wheel_canonical_lookup(p.name, primes, n);
        if (ref && total != uint64_t(ref->n_admissible))
            throw std::runtime_error("canonical wheel count mismatch");
        count = sample ? std::min<uint64_t>(sample, total) : total;
        if (count > max_offsets)
            throw std::runtime_error("comparison exceeds 134217728 candidates, reduce --sample or --tiles");
        if (sample) {
            if (count > cap / sizeof(uint64_t)) throw std::runtime_error("sample exceeds 4 GiB");
            sample_offsets(digits);
        } else {
            auto &w = full.value;
            size_t peak;
            int rc = kt_wheel_crt_join_streaming(pat, p.k, primes, n, cap, &peak, &w);
            if (rc == -1) throw std::runtime_error("wheel exceeds 4 GiB, use a smaller wheel or sample");
            if (rc) throw std::runtime_error("wheel CRT join failed with code " + std::to_string(rc));
            if (w.primorial != modulus || uint64_t(w.n_admissible) != total)
                throw std::runtime_error("CRT wheel dimensions mismatch");
            offsets = w.offsets;
        }
        if (ref && count == total) {
            uint64_t hash = sample ? kt_wheel_fnv1a64_u64_array(offsets, ref->n_admissible)
                                   : full.value.fnv1a64_hash;
            if (hash != ref->fnv1a64_hash) throw std::runtime_error("canonical wheel hash mismatch");
        }
    }
};
