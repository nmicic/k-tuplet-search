#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Recount kt_filter_v10 sweeps with an independent sieve in Python 3.10+.

For each interval the script walks its own wheel (23#) and finds, with plain
residue tests, the smallest prime above 23 that divides a member of each
base n in [lo, hi). From that it knows how many bases avoid every prime up
to any lattice prime (v10's "positions") and up to any sieve limit
("survivors"). Python's pow() is the base-2 Fermat test on the first member
("prp") and on all members ("candidates"), and a Miller-Rabin test on all
members gives the tuplets ("hits"). The v10 binary must print the same five
counts and the same bases for the same interval, whatever lattice, sieve
limit, kernel options or lanes it used.

Nothing here reads the pattern catalog, the engine's tables or its verifier.
"""
import argparse
from pathlib import Path
import subprocess
import time

root = Path(__file__).resolve().parents[1]

# Published patterns, https://pzktupel.de/ktpatt_hl.php.
PATTERNS = {
    "KT9_P0": (0, 2, 6, 8, 12, 18, 20, 26, 30),
    "KT12_P1": (0, 6, 10, 12, 16, 22, 24, 30, 34, 36, 40, 42),
    "KT18_P0": (0, 4, 6, 10, 16, 18, 24, 28, 30, 34, 40, 46, 48, 54, 58, 60, 66, 70),
    "KT19_P0": (0, 4, 6, 10, 12, 16, 24, 30, 34, 40, 42, 46, 52, 54, 60, 66, 70, 72, 76),
    "KT19_P1": (0, 4, 6, 10, 16, 18, 24, 28, 30, 34, 40, 46, 48, 54, 58, 60, 66, 70, 76),
}
WHEEL = (2, 3, 5, 7, 11, 13, 17, 19, 23)
DEEPEST = 4000          # the largest sieve limit a run below uses
KEEP = 127              # bases whose first divisor is above this are kept (--deep-sieve is at least 128)
MR_BASES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53)


def primes_upto(n):
    return [p for p in range(2, n + 1) if all(p % d for d in range(2, int(p ** 0.5) + 1))]


def is_prime(n):
    """Miller-Rabin with 16 fixed bases (a proof below 3.3e24, a strong test above)."""
    if n < 2:
        return False
    for p in MR_BASES:
        if n % p == 0:
            return n == p
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in MR_BASES:
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


class Recount:
    """All of [lo, hi) for one pattern: the first divisor above 23 of every base on the wheel."""

    @staticmethod
    def wheel(H, primes):
        modulus, offsets = 1, [0]
        for q in primes:
            allowed = {r for r in range(q) if all((r + h) % q for h in H)}
            offsets = [o + modulus * j for o in offsets for j in range(q) if (o + modulus * j) % q in allowed]
            modulus *= q
        return modulus, offsets

    def __init__(self, name, lo, hi):
        H = PATTERNS[name]
        self.H, self.lo, self.hi = H, lo, hi
        modulus, offsets = self.wheel(H, WHEEL)
        sieve = [q for q in primes_upto(DEEPEST) if q > WHEEL[-1]]
        bad = [(q, frozenset(-h % q for h in H)) for q in sieve]
        self.total = 0
        self.first = dict.fromkeys(sieve, 0)    # prime -> bases whose smallest divisor (of a member) it is
        self.kept = []                          # (first divisor or 0, n, Fermat first, Fermat all, tuplet)
        for tile in range(lo // modulus, (hi - 1) // modulus + 1):
            start = tile * modulus
            residues = [(q, start % q, forbidden) for q, forbidden in bad]
            for offset in offsets:
                n = start + offset
                if not lo <= n < hi:
                    continue
                self.total += 1
                divisor = next((q for q, r, forbidden in residues if (r + offset) % q in forbidden), 0)
                if divisor:
                    self.first[divisor] += 1
                if divisor == 0 or divisor > KEEP:
                    fermat1 = pow(2, n - 1, n) == 1
                    fermat = fermat1 and all(pow(2, n + h - 1, n + h) == 1 for h in H[1:])
                    self.kept.append((divisor, n, fermat1, fermat, fermat and all(is_prime(n + h) for h in H)))

    def counts(self, lattice, sieve):
        """What v10 must report with lattice prime `lattice` and sieve limit `sieve`."""
        if lattice >= WHEEL[-1]:
            positions = self.total - sum(c for q, c in self.first.items() if q <= lattice)
        else:
            # A lattice below this script's wheel: count its residue classes in [lo, hi) directly.
            modulus, offsets = self.wheel(self.H, [q for q in WHEEL if q <= lattice])
            positions = sum((self.hi - 1 - o) // modulus - (self.lo - 1 - o) // modulus for o in offsets)
        alive = [k for k in self.kept if k[0] == 0 or k[0] > sieve]
        if len(alive) != self.total - sum(c for q, c in self.first.items() if q <= sieve):
            raise RuntimeError("internal: the kept list does not cover this sieve limit")
        hits = sorted(k[1] for k in alive if k[4])
        return {"positions": positions, "survivors": len(alive), "prp": sum(k[2] for k in alive),
                "candidates": sum(k[3] for k in alive), "hits": len(hits)}, hits


def fields(line):
    return dict(word.split("=", 1) for word in line.split() if "=" in word)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gpu-device", type=int, default=0)
    parser.add_argument("--kt19-example", action="store_true",
                        help="recount the December KT19 example in Python without CUDA")
    args = parser.parse_args()
    if args.kt19_example:
        base = 1286525836718182198236532704157
        ref = Recount("KT19_P0", base - (1 << 44), base + (1 << 44))
        for lattice, positions in [(29, 5742878), (31, 2593568)]:
            counts, hits = ref.counts(lattice, 863)
            expected = dict(positions=positions, survivors=9, prp=2, candidates=1, hits=1)
            if counts != expected or hits != [base]:
                raise RuntimeError(f"KT19_P0 at {lattice}#: {counts} {hits}")
            print(f"PASS KT19_P0 at {lattice}#: {counts} {hits}")
        return
    binary = root / "src/cuda/kt_filter_v10"

    def sweep(name, lo, hi, *options):
        command = [binary, "--gpu-device", str(args.gpu_device), "--pattern", name, "--lo", str(lo), "--hi", str(hi),
                   "--sequential", "--quiet", *options]
        out = subprocess.run(command, cwd=root, stdout=subprocess.PIPE, text=True, check=True).stdout.splitlines()
        if not out or not out[-1].startswith("EXHAUSTED "):
            raise RuntimeError(f"no EXHAUSTED line from {' '.join(map(str, command))}")
        stats = fields(out[-1])
        if int(stats["lo"]) != lo or int(stats["hi"]) != hi:
            raise RuntimeError("the run reports another interval")
        return stats, [int(fields(line)["base"]) for line in out if line.startswith("HIT ")]

    record = 5939475363571138621950554773                       # KT18_P0, 28 November
    nine = 36893488861275180131                                 # a KT9_P0 tuplet (checked below like any other)
    cases = [
        ("KT18_P0", record - (1 << 44), record + (1 << 44), 1),
        ("KT18_P0", 9935556848709713593939907340, 9935556848709713593939907340 + (1 << 45), None),
        ("KT9_P0", nine - 10 ** 11, nine + 10 ** 11, 1),
        ("KT12_P1", (1 << 71) + 12345, (1 << 71) + 12345 + (1 << 39), None),
        ("KT19_P1", (1 << 125) + 987654321, (1 << 125) + 987654321 + (1 << 45), None),
    ]
    variants = [
        (),
        ("--deep-sieve", "863"),
        ("--deep-sieve", str(DEEPEST), "--min-line-bits", "12", "--hot-limit", "0"),
        ("--deep-sieve", "2000", "--stamp-limit", "0", "--min-line-bits", "16"),
        ("--deep-sieve", "1200", "--lattice-max-prime", "29", "--seg-words", "64", "--batch-units", "7"),
    ]
    keys = ("positions", "survivors", "prp", "candidates", "hits")
    for name, lo, hi, at_least in cases:
        t0 = time.time()
        ref = Recount(name, lo, hi)
        t1 = time.time()
        seen = set()
        for options in variants:
            stats, hits = sweep(name, lo, hi, *options)
            lattice, sieve = int(stats["lattice"].rstrip("#")), int(stats["sieve"])
            want, want_hits = ref.counts(lattice, sieve)
            got = {key: int(stats[key]) for key in keys}
            if got != want or sorted(hits) != want_hits:
                raise RuntimeError(f"{name} [{lo}, {hi}) {' '.join(options)}: v10 {got} {sorted(hits)}, "
                                   f"independent {want} {want_hits}")
            seen.add((lattice, sieve))
        # Lanes split the units, not the interval: together they must give the same counts.
        total, lane_hits, covered = dict.fromkeys(keys, 0), [], 0
        for lane in range(3):
            stats, hits = sweep(name, lo, hi, "--prefix-lanes", "3", "--prefix-lane-id", str(lane))
            for key in keys:
                total[key] += int(stats[key])
            lane_hits += hits
            covered += int(stats["covered"])
            lattice, sieve = int(stats["lattice"].rstrip("#")), int(stats["sieve"])
        want, want_hits = ref.counts(lattice, sieve)
        if total != want or sorted(lane_hits) != want_hits or covered != hi - lo:
            raise RuntimeError(f"{name} [{lo}, {hi}) as 3 lanes: v10 {total}, independent {want}")
        if at_least is not None and want["hits"] < at_least:
            raise RuntimeError(f"{name}: the interval was chosen to hold a tuplet")
        print(f"PASS {name} [{lo}, {hi}): {len(variants)} runs and 3 lanes equal the independent count; "
              f"(lattice, sieve) = {sorted(seen)}; with defaults {want}; Python {t1 - t0:.1f}s", flush=True)
    print("PASS independent recount of kt_filter_v10")


if __name__ == "__main__":
    main()
