# CUDA search engines

From the repository root, `make -C src/cuda` builds **v10.1**.
The binary keeps the major version in its name, `kt_filter_v10`.
Use `src/cuda/kt_filter_v10 --version` to identify the build.

| Engine | Build target | Search unit | Resume |
|---|---|---|---|
| [v10.1](V10.md) | `kt_filter_v10` | A group of residue lines in one segment | Sequential sweeps |
| [v9](V9.md) | `kt_filter_v9` | A wheel offset across up to 64 tiles | Run the bounded interval again |
| [Legacy v8](../../HOWTO.md) | `kt_filter_v8` | An offset in a single tile | v8 checkpoint format |
| [Legacy v5](kt_filter_v5.cu) | `kt_filter_v5` | A raw starting integer | None |

All four engines use the [pattern catalogue](../common/ktuplet_pattern.c)
and [GMP verifier](../common/kt_verify.c). Each has its own command line.
Use [CPU v9](../cpu/v9/README.md) to compare the scalar and hybrid filters
on the same data. The [algorithm guide](../../docs/ALGORITHM.md) explains
why the older approaches do extra work.

## Build and test

For v9 and v10 use Linux, GNU Make, a C++17 host compiler, GMP headers
and a CUDA toolkit targeting SM 8.0 or newer. Both use warp reductions.
The Makefile looks for `nvcc` on PATH, then in `/usr/local/cuda-13.2/bin`.
The default target is `sm_120`. Override `NVCC` and `NVCC_ARCH` as needed.
Run `make -C src/cuda clean` before changing architectures or compiler flags.

```sh
make -C src/cuda kt_filter_v9 kt_filter_v10 NVCC=nvcc NVCC_ARCH=sm_120
make -C src/cuda test-v9
make -C src/cuda test-v10
```

`make -C src/cuda test` runs the v10 suite. Building v9 first enables
additional comparisons on identical intervals. See [Testing](../../TESTING.md)
for independent checks and [v10.2](../../experiments/v10.2/README.md) for
the experimental output and recovery changes.

## Reproducing legacy runs

```sh
make -C src/cuda kt_filter_v5 kt_filter_v8
make -C src/cuda test-v8
```

The v5 streams and v8 wheel launches are useful for historical comparisons.
The [v8 reference](../../docs/CUDA_CLI_REFERENCE.md) describes the flags
used by the older benchmark and longevity scripts. Neither the checkpoint
files nor the lane numbers can be used to resume a v8 search in v10.
