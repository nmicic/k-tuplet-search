# v9 CPU filter

CPU v9 compares eight ways to filter the same set of candidate starts
on one CPU thread. Use `--variant hybrid` for a bounded search. The
default, `--variant v8`, reproduces the filter decisions in the legacy
[CUDA v8 kernel](../../cuda/kt_filter_v8.cu). Both paths use the same
[CRT wheel](../../cuda/kt_wheel.c), [pattern catalogue](../../common/ktuplet_pattern.c)
and [GMP verifier](../../common/kt_verify.c). Searches run to the end of
the requested tiles and have no checkpoint file.

## Replay the December KT19

Run from the root of this repository with GNU Make, GCC or Clang with
C++17 and unsigned 128-bit integer support, and GMP development headers.
On macOS, the Makefile looks up Homebrew GMP. Set `GMP_PREFIX` to
override that path. The CPU build needs no CUDA toolkit.

```sh
make -C src/cpu/v9
bin=src/cpu/v9/kt_filter_v9
"$bin" --pattern KT19_P0 --wheel-expr '37#' --tiles 64 \
    --tile-at 1286525836718182198236532704157 --variant hybrid
```

This checks all 266,112 admissible offsets in each of 64 tiles. The CSV
on stdout should show 17,031,168 candidates, 131,032 entering the line
sieve, 69 reaching Fermat and one hit. On stderr, look for

```text
HIT KT19_P0 1286525836718182198236532704157
```

Repeat with `--variant v8` to compare the counts. A hit means every
listed member passed GMP’s probable-prime check. A record claim also
needs a primality proof and a check for intervening primes.
Use [the campaign verifier](../../../results/2026-12/README.md) for all
40 finds. Of these, 32 starts fit the 65–126 bit range accepted by
`--validate-known`. The other eight exceed 126 bits.

## Tests

```sh
make -C src/cpu/v9 test
bin=src/cpu/v9/kt_filter_v9
"$bin" --help
"$bin" --test
"$bin" --validate-known tools/records_manifest.tsv
"$bin" --validate-known src/cpu/v9/largest_extra.tsv
# Optional deeper replay of every offset in the containing tile.
python3 src/cpu/v9/full_replay.py > full_replay.csv
```

The test target checks arithmetic against reference functions, verifies the
`KT19_P0` wheel at `37#` against the canonical hash and a second enumeration, and
compares the variants on 45 combinations of wheel and segment length.
The replay tests place each known offset in a 1,031-tile segment and require
the expected start in every variant. They include hits in the final
partial word. The supplemental fixture contains ten pattern/base pairs
absent from the repository manifest, taken from [Norman Luhn’s largest
tuplets table](https://pzktupel.de/largest.php) on 27 December 2026.
The TSV credits the discoverers. Primorial and power expressions are
expanded to decimal. Replay accepts a header row followed by whitespace-
separated k, pattern name and decimal base, with optional trailing columns.

The optional Python 3 replay searches a whole `37#` tile for each record
using both `v8` and `hybrid`. It requires the exact record to appear
and compares all stage counts between the two runs.

## Search and compare

```sh
# Scan all 178,752 wheel offsets in each of 64 tiles around a known KT18 hit.
"$bin" --pattern KT18_P0 --wheel-expr '37#' --tiles 64 \
    --tile-at 5939475363571138621950554773 --variant hybrid

# Compare all variants with one deterministic sample on a much larger wheel.
"$bin" --pattern KT22_P3 --bits 76 --wheel-expr '47#' \
    --tiles 1024 --sample 16384 --bench 8 > kt22.csv

# Run the seven-case comparison. This driver uses Python 3.
python3 src/cpu/v9/benchmark.py > runs.csv
```

For a wheel of modulus M, each tile covers the candidates `base + t*M + off`.
With `--bits B` the base is the first multiple of M at or above 2^(B−1).
All tiles must fit within that band, with B from 65 to 126. With
`--tile-at N` the base is the multiple of M at or below N. To match
CUDA v8's initial downward alignment, pass 2^(B−1) in decimal. This scans the
entire containing tile, starting before N if necessary. The reported
interval is half-open and applies to tuplet bases. Hits go to stderr.
The program defaults to KT19_P0, 100 bits, 37#, 16 tiles and variant v8.

Full searches enumerate the wheel with a 4 GiB limit on predicted CRT
buffer space. Sorting can use additional memory. Wheel ceilings 37, 41,
43 and 47 correspond to v8 `--primorial` indices 11 through 14. Quotient
expressions must retain 2 and leave at most 16 primes below 100 to filter.
`--sample N` selects up to N unique admissible offsets by mixed-radix
CRT rank with seed 20261227. Samples cover only those offsets in each tile.
Use a full wheel for complete interval coverage.

## Variants

| Name | Operation |
|---|---|
| `v8` | Fixed 41–61 and 67–97 masks, per-tile residues, offset remainders, 125 line primes with three-step 128-bit reduction and bit-serial Fermat-2 |
| `primes` | Check exactly the primes below 100 absent from the wheel |
| `barrett` | Also use Barrett offset reduction and precomputed tile residues for the line sieve |
| `reuse` | Also reuse offset residues for up to 16 consecutive tiles |
| `mont` | Also use two-limb Montgomery Fermat-2 |
| `tile` | Strike all non-wheel primes through 863 in bitmaps spanning up to 1,024 tiles, then use Montgomery Fermat-2 |
| `words` | Apply precomputed repeating 32-bit windows below 128 in the tile sieve |
| `hybrid` | Filter 64 tiles at once using small-prime masks, then run the line sieve and Montgomery Fermat-2 on surviving bits |

### Why the hybrid filter helps

Legacy CUDA v5 probes each integer for membership in the wheel.
For the KT19 example, each period of `37#` contains 7,420,738,134,810
integers but only 266,112 admissible offsets. CUDA v8 enumerates those
offsets directly. Its fixed filter still checks 41 and 43 even when
both primes already divide a larger wheel such as `43#`.

In [`Filter::hybrid`](filter.h), bit `t` represents the same wheel offset
in tile `t` of a 64-tile group. For each prime below 100 outside the
wheel, the starting residue selects a mask of rejected tiles. Clearing
those bits leaves just 131,032 of the original 17,031,168 candidates in
the example. Only those set bits need the 125-prime line sieve. Applying
all 125 primes to every tile would spend most of the effort on candidates
already excluded by the first masks.

[CUDA v9](../../cuda/kt_filter_v9.cu) shares the integer arithmetic in
[`kt_v7r_math.h`](kt_v7r_math.h) and tables in
[`kt_v7r_host.h`](kt_v7r_host.h). Its kernels redistribute surviving
positions among threads. A CPU comparison measures the filtering
algorithm and excludes CUDA scheduling costs.

## Reading the CSV

`--bench N` runs an untimed differential pass before N timed passes per
variant. The first variant rotates on each repetition. Comparison needs
two decision bytes per candidate and is limited to 134,217,728 candidates.
Single-variant runs omit this trace. The timer includes tile preparation,
filtering, Fermat and GMP. Wheel and reusable table construction are
reported separately as `setup_s` on stderr.

`Mcand_s` counts millions of **wheel candidates** per second. Multiply
the number of tiles by M only for a full wheel to obtain raw interval
width. The driver reports median elapsed times converted to candidate
rates and ratios against the v8 CPU port.

For plain wheels, the comparison requires identical per-candidate stages
and exact hit sets. On quotient wheels it checks divisibility by each
omitted prime below 41 before allowing extra L2 rejections. The two
whole-sieve variants (`tile` and `words`) report only a combined sieve
decision, leaving the early-stage columns empty. Each timed run checks
its counts and hits against its own untimed result.
