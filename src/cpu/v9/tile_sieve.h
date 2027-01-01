// SPDX-License-Identifier: Apache-2.0
#ifndef KT_V9_TILE_SIEVE_H
#define KT_V9_TILE_SIEVE_H

#include <algorithm>
#include <stdexcept>
#include "kt_v7r_host.h"

// Bit t marks a rejected candidate
// aligned_base + off + t*M. The caller supplies a wheel-admissible offset.
class TileSieve {
    KtTsTables primes{};
    uint16_t residues[KT_TS_MAX_SIEVE]{};
    uint8_t offsets[32]{};
    int count;

    // A period of q bits plus 32 bits of wraparound fits in five words.
    struct Pattern {
        uint32_t bits[5];
        uint32_t step;
    } patterns[KT_TS_MAX_SIEVE]{};

public:
    TileSieve(const int *H, int k, uint64_t M) : count(k) {
        if (!H || k < 1 || k > 32 || !M || kt_ts_build_tables(M, 863, &primes))
            throw std::invalid_argument("invalid tile sieve parameters");
        for (int i = 0; i < k; ++i) {
            if (H[i] < 0 || H[i] > 255)
                throw std::invalid_argument("tile sieve offset out of range");
            offsets[i] = static_cast<uint8_t>(H[i]);
        }
        for (int j = 0; j < primes.n && primes.q[j] < 128; ++j) {
            const uint32_t q = primes.q[j];
            patterns[j].step = 32 % q;
            kt_strike_prime(patterns[j].bits, 1, q + 32, q, primes.m32[j],
                            0, primes.mq_inv[j], offsets, count);
        }
    }

    void start(kt_uint128 aligned_base) {
        kt_ts_seg_residues(aligned_base, &primes, residues);
    }

    template<bool UseWords>
    void strike(uint64_t off, uint32_t *bitmap, unsigned tiles) const {
        const unsigned words = (tiles + 31) / 32;
        std::fill_n(bitmap, words, 0u);
        for (int j = 0; j < primes.n; ++j) {
            const uint32_t q = primes.q[j];
            uint32_t r0 = residues[j] + kt_mod_u64_bar(off, q, primes.m64[j]);
            if (r0 >= q) r0 -= q;
            if (!UseWords || q >= 128) {
                kt_strike_prime(bitmap, 1, tiles, q, primes.m32[j], r0,
                                primes.mq_inv[j], offsets, count);
                continue;
            }

            // Strikes move by -r0/M, so read the zero-residue pattern
            // at +r0/M (mod q). Advance by 32 mod q even when q < 32.
            const Pattern &p = patterns[j];
            uint32_t pos = kt_mod_u32_bar(r0 * primes.mq_inv[j], q, primes.m32[j]);
            for (unsigned w = 0; w < words; ++w) {
                const unsigned i = pos / 32;
                const uint64_t pair = p.bits[i] | (uint64_t(p.bits[i + 1]) << 32);
                bitmap[w] |= static_cast<uint32_t>(pair >> (pos % 32));
                pos += p.step;
                if (pos >= q) pos -= q;
            }
        }
    }
};

#endif
