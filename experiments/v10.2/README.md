# Experimental CUDA v10.2

The [patch](host.patch) applies to this release of [v10.1](../../src/cuda/V10.md).
It contains the host changes and their regression tests. The sieve and
Fermat kernels are unchanged. The December finds came from v10.1.

Use v10.2 to test recovery when a process loses its output file or a log
reader stops consuming data. Version 10.2 checks that the output path still
names the open file, handles broken pipes, bounds stalls during shutdown
and gives recovered output files unique names. It keeps all five sweep
totals in 128 bits. The regression suite exercises these cases.

## Build in a separate directory

From the repository root, export the committed sources and apply the patch
there. Both versions use the executable name `kt_filter_v10`. A separate
directory keeps the v10.1 binary and tests intact.

```sh
(
    set -eu
    work=$(mktemp -d)
    echo "Experimental build in $work"
    git archive HEAD | tar -x -C "$work"
    cd "$work"
    git apply --check experiments/v10.2/host.patch
    git apply experiments/v10.2/host.patch
    make -C src/cuda kt_filter_v10
    src/cuda/kt_filter_v10 --version
    make -C src/cuda test-v10 V10_TEST_FLAGS="--long"
)
```

For a source archive without Git history, unpack a fresh copy, run the two
`git apply` commands inside it, then build there. The expected version
string is `kt_filter_v10 10.2`.

The experimental suite passed on an RTX PRO 4000 Blackwell. The RTX 5090
measurements in the [algorithm guide](../../docs/ALGORITHM.md) apply to
v10.1. Tests also covered resuming a v10.1 sweep with v10.2 and vice versa
for counts that fit both versions. Always copy the checkpoint and its
matching output together before trying a different executable. Once a
counter exceeds the v10.1 range, stay on v10.2.
