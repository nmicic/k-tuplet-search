#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check CUDA v9 KT18_P0 intervals using only Python 3.10+ and public CLI output."""
import argparse
from functools import lru_cache
from math import isqrt
from pathlib import Path
import subprocess

# Published KT18_P0 pattern, https://pzktupel.de/ktpatt_hl.php.
# This reference does not read the generated pattern catalog or sieve tables.
H = (0, 4, 6, 10, 16, 18, 24, 28, 30, 34, 40, 46, 48, 54, 58, 60, 66, 70)
RECORD = 5939475363571138621950554773
PRIMES = [q for q in range(2, 864) if all(q % d for d in range(2, isqrt(q) + 1))]


@lru_cache(maxsize=2)
def wheel(dropped):
    # Lift each allowed residue to all q possibilities and test directly.
    modulus, offsets = 1, [0]
    for q in PRIMES:
        if q > 37:
            break
        if q in dropped:
            continue
        allowed = [all((r + h) % q for h in H) for r in range(q)]
        lifted = (j * modulus + offset for j in range(q) for offset in offsets)
        offsets = [n for n in lifted if allowed[n % q]]
        modulus *= q
    return modulus, offsets


def masks(modulus, tiles, low, high):
    """For each prime and starting residue, one Python int spans the whole window."""
    for q in PRIMES:
        if not low <= q <= high or modulus % q == 0:
            continue
        # Starting at tile j gives the schedule for residue j*M mod q.
        # Repeat a full period enough times for all starting positions.
        cycle = sum(1 << j for j in range(q) if all((j * modulus + h) % q for h in H))
        length = q
        while length < tiles + q:
            cycle |= cycle << length
            length *= 2
        by_residue = [0] * q
        limit = (1 << tiles) - 1
        for j in range(q):
            by_residue[j * modulus % q] = (cycle >> j) & limit
        yield q, by_residue


def probable_prime(n):
    # Fixed-base Miller-Rabin for these large, odd test inputs.
    d = n - 1
    s = 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in PRIMES[:12]:
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def reference(modulus, offsets, lo, hi):
    first = lo // modulus * modulus
    tiles = (hi - first + modulus - 1) // modulus
    stages = [list(masks(modulus, tiles, a, b)) for a, b in [(2, 63), (64, 99), (100, 863)]]
    survivors = [0, 0, 0]
    fermat = 0
    hits = []
    for offset in offsets:
        n = first + offset
        live = (1 << tiles) - 1
        for i, stage in enumerate(stages):
            for q, allowed in stage:
                live &= allowed[n % q]
                if not live:
                    break
            if not live:
                break
            survivors[i] += live.bit_count()
        while live:
            j = live.bit_length() - 1
            live ^= 1 << j
            base = n + j * modulus
            if all(pow(2, base + h - 1, base + h) == 1 for h in H):
                # v9 counts padded boundary tiles in full but clips reported hits.
                fermat += 1
                if lo <= base < hi and all(probable_prime(base + h) for h in H):
                    hits.append(base)
    count = tiles * len(offsets)
    l2, ext, line = survivors
    stats = dict(tiles=tiles, covered=hi-lo, padded_span=tiles*modulus, candidates=count,
                 l2_rej=count-l2, ext_rej=l2-ext, line_in=ext, passed_line=line,
                 passed_fermat=fermat, hits=len(hits))
    return stats, sorted(hits)


def cases():
    m, _ = wheel(())
    yield 94, (), 1 << 93, (1 << 93) + (1 << 45), 6, ["--prefix", bin(1 << 48), "--sequential"]
    # Of 39 padded tiles, lane one owns the last 19, including the record.
    lo = RECORD >> 48 << 48
    yield 93, (), (lo // m + 20) * m, lo + (1 << 48), 19, [
        "--prefix", bin(RECORD >> 48), "--prefix-mode", "sequential",
        "--prefix-lanes", "2", "--prefix-lane-id", "1"]
    lo = ((1 << 64) + m - 1) // m * m
    yield 65, (), lo, lo + 130 * m, 130, ["--tiles", "130"]
    yield 126, (3, 19), (1 << 126) - (1 << 50), 1 << 126, 8650, [
        "--prefix", bin((1 << 76) - 1), "--exhaustive"]


def fields(line):
    return dict(word.split("=", 1) for word in line.split() if "=" in word)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--gpu-device", type=int, default=0)
    source.add_argument("--replay", type=Path, help="check a saved run of this script without CUDA")
    args = parser.parse_args()
    binary = Path(__file__).resolve().parents[1] / "src/cuda/kt_filter_v9"
    saved = args.replay.read_text().splitlines() if args.replay else []
    # Only use the program's output in replay mode. Recompute all expectations.
    replay = iter(x for x in saved if x.startswith(("pattern=", "HIT ", "EXHAUSTED ")))
    for bits, dropped, lo, hi, tiles, options in cases():
        m, offsets = wheel(dropped)
        expr = "37#" + "".join(f"/{q}" for q in dropped)
        if args.replay:
            lines = []
            for line in replay:
                lines.append(line)
                if line.startswith("EXHAUSTED "):
                    break
        else:
            cmd = [binary, "--gpu-device", str(args.gpu_device), "--pattern", "KT18_P0",
                   "--bits", str(bits), "--wheel-expr", expr, *options]
            lines = subprocess.check_output(cmd, text=True, timeout=120).splitlines()[1:]
        if not lines or not lines[0].startswith("pattern=") or not lines[-1].startswith("EXHAUSTED "):
            raise RuntimeError(f"{bits} bits: incomplete search")
        print(*lines, sep="\n", flush=True)
        expected = dict(pattern="KT18_P0", wheel=expr, bits=bits, lo=lo, hi=hi,
                        offsets=len(offsets), first_tile_base=lo//m*m, tiles=tiles)
        stats, hits = reference(m, offsets, lo, hi)
        for actual, wanted in [(fields(lines[0]), expected), (fields(lines[-1]), stats)]:
            for key, value in wanted.items():
                if actual.get(key) != str(value):
                    raise RuntimeError(f"{bits} bits: {key} {actual.get(key)} != {value}")
        if (hits != ([RECORD] if bits == 93 else []) or
                sorted(lines[1:-1]) != sorted(f"HIT pattern=KT18_P0 base={n}" for n in hits)):
            raise RuntimeError(f"{bits} bits: hit mismatch, reference found {hits}")
        print(f"PASS independent KT18_P0 bits={bits} wheel={expr} tiles={tiles}", flush=True)
    if next(replay, None) is not None:
        raise RuntimeError("unexpected extra search output")


if __name__ == "__main__":
    main()
