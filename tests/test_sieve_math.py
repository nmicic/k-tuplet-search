#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Reproduce the KT18 wheel counts and KT19 warp example in docs/ALGORITHM.md."""

from math import isqrt, prod

KT18 = (0, 4, 6, 10, 16, 18, 24, 28, 30, 34, 40, 46, 48, 54, 58, 60, 66, 70)
KT19 = (0, 4, 6, 10, 12, 16, 24, 30, 34, 40, 42, 46, 52, 54, 60, 66, 70, 72, 76)
KT9 = (0, 2, 6, 8, 12, 18, 20, 26, 30)
KT16 = (0, 2, 6, 12, 14, 20, 26, 30, 32, 36, 42, 44, 50, 54, 56, 60)
PRIMES = [q for q in range(2, 1501) if all(q % j for j in range(2, isqrt(q) + 1))]


def allowed(H, p):
    bad = {-h % p for h in H}
    return [r for r in range(p) if r not in bad]


def wheel(H, top):
    ps = [q for q in PRIMES if q <= top]
    return prod(ps), prod(len(allowed(H, q)) for q in ps)


def test_warp():
    """Recover a task from one base, then test every bit in its warp step."""
    n = 1286525836718182198236532704157
    lo, hi = 0x102 << 92, 0x10A << 92
    assert lo <= n < hi
    ps = [q for q in PRIMES if q <= 67]
    digits = {p: allowed(KT19, p) for p in ps}
    inner = max(ps, key=lambda p: (len(digits[p]), p))
    group, groups = 0, 1
    for p in ps:
        if p != inner:
            group += groups * digits[p].index(n % p)
            groups *= len(digits[p])
    line = digits[inner].index(n % inner)
    lane = ((group + 1) * 65536 - 1) // groups
    assert lane == 59714
    first, end = [groups * i // 65536 for i in (lane, lane + 1)]
    assert first <= group < end
    M = prod(ps)
    zero = lo // M * M
    Q, residue = divmod(n - zero, M)
    span = (hi - 1) // M - lo // M + 1
    entries = (span + 255) // 256
    e, bit = divmod(Q, 256)
    step, thread = divmod(line * entries + e, 32)
    print(f"job lane {lane}, group {group} of {groups}, bounds [{first}, {end})")
    print(f"modulus {M}, interval [{lo}, {hi}), {span} positions per line before clipping")
    print(f"line {line} of {len(digits[inner])}, inner residue {n % inner}, Q={Q}, "
          f"entry {e}, step {step}, thread {thread}, bit {bit}")
    # Construct every line of this group by varying only the inner residue.
    m = M // inner
    basis = m * pow(m, -1, inner)
    values = []
    for t in range(32):
        j, e0 = divmod(step * 32 + t, entries)
        if j >= len(digits[inner]):
            continue
        a = (residue + (digits[inner][j] - n % inner) * basis) % M
        for b in range(256):
            x = zero + a + (256 * e0 + b) * M
            if lo <= x < hi:
                values.append(x)
            if (t, b) == (thread, bit):
                assert x == n
    assert len(set(values)) == len(values)
    print("after clipping", len(values))
    above = [p for p in PRIMES if p > inner]
    assert (group, groups, line, Q, step, thread, bit) == (
        204760552513864,
        224721493032960,
        42,
        1142,
        26,
        12,
        118,
    )
    assert (first, end) == (204757983932040, 204761412909900)
    assert (span, entries, len(values)) == (5042, 20, 8033)
    # Match the kernel's pass boundaries but test residues by division.
    passes = []
    i = 0
    while i < len(above):
        size = 1 if len(values) > 32 else 32 >> (len(values) - 1).bit_length()
        stop = 30 if not i else min(i + 4 * size, 120 if i < 120 else len(above))
        for p in above[i:stop]:
            dead = {-h % p for h in KT19}
            values = [x for x in values if x % p not in dead]
        passes.append((p, len(values)))
        if p == 313:
            assert values.index(n) == 14
        i = stop
    assert passes == [
        (227, 66),
        (241, 52),
        (269, 42),
        (283, 33),
        (313, 28),
        (347, 21),
        (367, 16),
        (419, 11),
        (461, 8),
        (571, 4),
        (773, 1),
        (797, 1),
        (1499, 1),
    ]
    print("Warp pass ends and live counts", passes)
    assert values == [n]
    assert all(pow(2, n + h - 1, n + h) == 1 for h in KT19)


def test_wheels():
    assert allowed((0, 2, 6, 8), 7) == [2, 3, 4]
    assert [i for i in range(7) if (11 + 30 * i) % 7 in (2, 3, 4)] == [0, 3, 6]
    assert [len(allowed(KT18, p)) for p in PRIMES[:9]] == [1, 1, 1, 1, 1, 1, 2, 4, 7]
    n = 1906230835046648293290043
    assert sum((n + h + 2) % 3 == 0 for h in KT18) == 9
    for top, count in [
        (37, 178752),
        (43, 102782400),
        (47, 2980689600),
        (53, 104324136000),
    ]:
        M, A = wheel(KT18, top)
        assert count == A
        print(f"{top}# KT18_P0  M={M:,}  offsets={A:,}  spacing={M / A:,.3f}")
    for H in (KT9, KT16):
        live = 8192 * prod(len(allowed(H, p)) / p for p in PRIMES if 43 < p <= 223)
        print(f"KT{len(H)}_P0 43# through 223: {live:.2f} expected live bits")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so the arithmetic checks are active.")
    test_wheels()
    test_warp()
