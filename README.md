# k-Tuplet Prime Search

**Zenodo** · v0.2.0 · [DOI 10.5281/zenodo.25879205](https://doi.org/10.5281/zenodo.25879205) · [All versions](https://doi.org/10.5281/zenodo.25879204)

**[Open the interactive k-tuplet visualization on GitHub Pages](https://nmicic.github.io/k-tuplet-search/visualizations/k-tuplet-analyzer/index.html)** · [Examples and controls](visualizations/README.md)

Search for a starting prime `n` such that every `n + h` in a given pattern is
prime. The [catalogue](src/common/ktuplet_pattern.c) contains 97 patterns
from 3 to 28 primes, including reflections. **CUDA v10.1** is the default
engine. **CPU v9** provides a way to reproduce the search on small intervals
and compare eight filtering algorithms without a GPU.

[Run CUDA v10.1](src/cuda/V10.md) · [Run CPU v9](src/cpu/v9/README.md) · [How the sieve works](docs/ALGORITHM.md) · [Tests](TESTING.md)

## December 2026 results

[Download the 40 finds (CSV)](results/2026-12/KT-2026-12.csv) · [Patterns (CSV)](results/2026-12/patterns.csv) · [Earlier highs, minima and verification](results/2026-12/README.md)

From 27 to 31 December I found 40 prime tuples with v10.1. Eight starts
exceeded the earlier published highs across KT13 through KT19. The search
also established 24 minima for specific patterns and digit counts, including
four across all patterns of the same size, diameter and digit count.

The larger KT19 starts at `1286525836718182198236532704157`. Its 19
consecutive primes have diameter 76.
[Explore the 19 primes in the analyzer](https://nmicic.github.io/k-tuplet-search/visualizations/k-tuplet-analyzer/index.html?n=1286525836718182198236532704157&offsets=0%2C4%2C6%2C10%2C12%2C16%2C24%2C30%2C34%2C40%2C42%2C46%2C52%2C54%2C60%2C66%2C70%2C72%2C76&fmt=dec).

## Reproduce the KT19

Run the commands from the repository root. Both builds need GNU Make, a
C++17 compiler and GMP development headers. On Debian or Ubuntu, install
`build-essential libgmp-dev python3`. The optional proof step uses `pari-gp`.

### CPU

```sh
make -C src/cpu/v9
src/cpu/v9/kt_filter_v9 --pattern KT19_P0 --wheel-expr '37#' --tiles 64 \
    --tile-at 1286525836718182198236532704157 --variant hybrid
```

This scans 17,031,168 wheel positions. The CPU writes the hit to standard
error. Change `hybrid` to `v8` to compare the scalar baseline on the same input.

### CUDA

Use Linux with a CUDA toolkit for the target device. The default target is
`sm_120`. Set `NVCC_ARCH` for a different GPU, for example `sm_89`.
The following sweep tests every start in a window of 2⁴⁵ integers.

```sh
make -C src/cuda
src/cuda/kt_filter_v10 --pattern KT19_P0 --sequential \
    --lo 1286525836718182180644346659741 --hi 1286525836718182215828718748573 \
    --deep-sieve 863 --lattice-max-prime 31 --min-line-bits 6
```

Expect the following line, then a final `EXHAUSTED` summary and exit status 0.

```text
HIT pattern=KT19_P0 base=1286525836718182198236532704157
```

A `HIT` passes GMP probable-prime checks. To prove the 596 prime terms and
check every intervening gap in the December CSV, run

```sh
python3 results/2026-12/verify.py --prove
```

## Why the engine changed

About eight months before the December campaign, I used v8 to search for
KT19, KT20 and KT21 in parts of the 99-, 100- and 101-bit ranges. Those
runs yielded no new finds. They predated the first public release of
this repository in May 2026.

I kept **v5 and v8 as legacy examples** because they show two expensive
ways to organize a sieve. v5 spends most of its work asking whether an
integer belongs to the wheel. v8 generates admissible offsets directly,
then repeats work for each tile and leaves few active threads for the
expensive Fermat test.

![How one CUDA thread handles a start in v5, a wheel offset in v8, 64 positions in v9 and 256 in v10.1](docs/figures/kt-work.svg)

| Version | What to use it for |
|---|---|
| [CUDA v10.1](src/cuda/V10.md) | Resumable sweeps or random sampling. Generate residue classes as needed and sieve long lines in parallel. |
| [CUDA v9](src/cuda/V9.md) | Bounded searches with explicit wheels. Apply a mask to 64 tiles and compact the survivors before Fermat testing. |
| [CPU v9](src/cpu/v9/README.md) | Replay records, compare filter stages and test the same arithmetic on a CPU. |
| [Experimental v10.2](experiments/v10.2/README.md) | Test changes to output handling, failure recovery and wide counters in a separate build. |
| [Legacy CUDA v5 and v8](HOWTO.md) | Reproduce the earlier searches and compare the old kernels. |

On a fixed KT18 interval, v10.1 processed 59% fewer positions than v9.
At the same sieve depth both found exactly 13,146,574,326 survivors.
The end-to-end speedup was **13.99×**. The [algorithm guide](docs/ALGORITHM.md)
explains the comparison, the earlier v8 measurements and the limits of each.

## Reference material

- [Builds and source layout](src/README.md) and [test suites](TESTING.md)
- [Pattern enumeration](docs/PATTERN_TOOLS.md) and [PARI/GP library](gp/HOWTO_kt_lib_v1.md)
- [Historical replay corpus](known/README.md) and [ten additional controls](src/cpu/v9/largest_extra.tsv), separate from the December finds
- [Analyzer source](visualizations/k-tuplet-analyzer/index.html) and [record import tools](tools/README.md)
- Norman Luhn’s [tuple history tables](https://pzktupel.de/KTHIST/) and [patterns and Hardy–Littlewood constants](https://pzktupel.de/ktpatt_hl.php)

Nenad Mićić <nenad@micic.be>, Belgium · [Apache License 2.0](LICENSE) · [Notice](NOTICE)
