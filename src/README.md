# Search engines

Build from the repository root. The CPU and CUDA v9 executables have the
same name in different directories.

| Command | Result |
|---|---|
| `make -C src/cuda` | [CUDA v10.1](cuda/V10.md), the default lattice sieve |
| `make -C src/cuda kt_filter_v9` | [CUDA v9](cuda/V9.md), 64-tile hybrid sieve |
| `make -C src/cpu/v9` | [CPU v9](cpu/v9/README.md), C++17 reference and benchmark |
| `make -C src/cuda kt_filter_v5 kt_filter_v8` | [Legacy CUDA engines](cuda/README.md) |
| `make -C src/cpu` | [Original C engine](cpu/HOWTO_RUN.md) |

The engines share the [pattern catalogue](common/ktuplet_pattern.c) and
[GMP checks](common/kt_verify.c). CPU and CUDA v9 also share
[wheel construction](cuda/kt_wheel.c) and [arithmetic](cpu/v9/kt_v7r_math.h).
The v10.1 lattice sieve builds its own residue tables.

See [the algorithm guide](../docs/ALGORITHM.md) for the engineering
tradeoffs and [Testing](../TESTING.md) for the replay commands.
