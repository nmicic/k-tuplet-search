# Testing the search

Run from the repository root with Python 3.10 or later. The Python
checks use only the standard library. See the [CPU requirements](src/cpu/v9/README.md)
and [CUDA requirements](src/cuda/README.md) for the compiled tests.

## Offline tests

These commands exercise the catalogue, arithmetic, CPU filters, campaign
data and saved CUDA v9 output without an NVIDIA device or a network connection.

```sh
python3 tools/patterns/validate_pattern.py --self-test
python3 tools/patterns/test_pattern_tools.py --quiet
make -C src/cpu/v9 test
python3 tests/test_sieve_math.py
python3 tests/test_v9_independent.py --replay tests/fixtures/v9-kt18.txt
python3 tests/test_v10_independent.py --kt19-example
python3 tests/replay_campaign.py --cpu-v9
python3 results/2026-12/verify.py
```

The CPU tests place known offsets at different positions in a segment,
including the final partial word. They check all eight variants against
the [227 original records](tools/records_manifest.tsv) and
[ten additional controls](src/cpu/v9/largest_extra.tsv). To search the
entire containing tile for each control with both the scalar and hybrid
filters, run `python3 src/cpu/v9/full_replay.py > full_replay.csv`.

The December replay uses the same eight variants for the 32 finds that
fit v9’s 65–126 bit range. For all 40 finds, install PARI/GP and run

```sh
python3 results/2026-12/verify.py --prove
```

That step determines primality for every integer in each reported span.
It checks each offset list and every intervening gap. Demonstrating a
minimum additionally requires [search coverage](results/2026-12/README.md#minimum-starts).

## CUDA

```sh
make -C src/cuda kt_filter_v9 kt_filter_v10
make -C src/cuda test-v9 V9_TEST_FLAGS="--gpu-device 0 --full43"
make -C src/cuda test-v9-independent GPU_ID=0
make -C src/cuda test-v10 V10_TEST_FLAGS="--gpu-device 0"
python3 tests/replay_campaign.py --cuda-v10 0
```

- [v9](src/cuda/V9.md) compares stage decisions with the CPU reference,
  tests queue overflow and retries, and checks that splitting a prefix
  preserves the answer. The independent sieve recounts four KT18 cases,
  including a quotient wheel and the upper boundary of the 126-bit band.
- [v10.1](src/cuda/V10.md) runs its self-tests and historical controls.
  It compares triplet counts with an Eratosthenes sieve, checks known
  quadruplet counts, injects faults and resumes interrupted sweeps.
  A separate Python sieve compares five intervals using several kernel
  settings and a three-lane split. Building CUDA v9 first also enables
  six matched-interval comparisons.
- The [December replay](tests/replay_campaign.py) runs each v10 search
  in a fresh process. Only the high bits of the start reach the solver.
  It must search the remaining 44 bits, return the recorded hit once and
  report the full interval as complete. These windows test the solver.
  They do not reproduce the original campaign coverage.

For longer runs, add `--external-suffix 48` to either test flag variable.
This replays 237 independent prefixes, each missing 48 low bits.
For a smaller window choose 30. The v10 suite also supports `--long`
and `--second-device 1` for device selection checks when available.
The [experimental suite](experiments/v10.2/README.md) runs in its own tree.

## Legacy engines

The original CPU test target is `make -C src/cpu test`. For v8 use
`make -C src/cuda test-v8`. It includes the embedded tests and external
feature checks. The remaining scripts and benchmark flags below are for
the legacy filters.

Release validation snapshot, 2026-05-18:

```text
Host: RTX 5090, CUDA 13.2, target arch sm_120
Command: cd src/cuda && ./kt_filter_v8 --test
Result: All 52 tests passed
```

That suite includes known-record replay, wheel parity, 47# wheel oracle checks,
checkpoint/resume, prefix-lane alignment, generated pattern-list coverage, and
observability-output schema checks.

### Legacy record replay

CPU replay is the easiest correctness smoke test:

```bash
make -C src/cpu
src/cpu/kt_search --validate-known --k 17
```

GPU replay uses the generated manifest in `tools/records_manifest.tsv`:

```bash
cd src/cuda
make kt_filter_v8
./kt_filter_v8 --validate-known --k 19 --max-time 60
```

After v8 changes, also exercise the CLI on a real GPU
server. This covers `--prefix-mode sequential` and `--prefix-mode random`,
which can differ from the internal `--test` and `--validate-known` paths:

```bash
SSH_HOST=root@<gpu-host> SSH_PORT=<port> \
  bash longevity_gpu/scripts/validate_records_external.sh
```

Any selected known record that fails to print the expected `FOUND` base is a
correctness regression.

### Legacy remote soak tests

Remote scripts require explicit connection details; there are no public default
hosts or ports.

```bash
SSH_HOST=root@<gpu-host> SSH_PORT=<port> \
  bash longevity_gpu/scripts/build_remote.sh

SSH_HOST=root@<gpu-host> SSH_PORT=<port> \
  bash tests/test_e2e_runner_soak.sh
```

Runtime output belongs in ignored paths:

```text
tests/soak_artifacts/
scripts/longevity_gpu/runs/
bench/
tmp/
```

Do not commit soak logs, copied remote journals, benchmark histories, or local
engine binaries.

### Legacy benchmarks

Use benchmarks as local regression signals, not portable performance claims.
Throughput depends on pattern, wheel, bit range, GPU model, clocks, batch size,
stream count, and host load.

```bash
python3 tools/bench_record.py
python3 tools/bench_gpu_record.py --remote-host <gpu-host> --remote-port <port> \
  --pattern KT19_P0 --bits 100 --max-time 30
python3 tools/bench_compare.py --leaderboard
```

Gate convention:

```text
cand/s drop >= 20%   REGRESSION
cand/s drop 10-20%   WARN
cand/s rise >= 10%   IMPROVED
otherwise            OK
```

For GPU comparisons, only compare saturated rows (`gpu_util_pct_min >= 95`).
For production-style comparisons, prefer Time-To-Record via `tools/kpi_run.py`;
the current KPI suite is a sparse known-record replay suite, not a proof of
record-search coverage in 100-bit-plus ranges.
