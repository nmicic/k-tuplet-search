# Test suites

See [Testing](../TESTING.md) for commands, requirements and the December
campaign replay. These Python tests run locally with no network access.

| File | Checks |
|---|---|
| [test_cuda_v10.py](test_cuda_v10.py) | v10.1 record replay, counts, split intervals, faults, resume and comparison with v9 |
| [test_v10_independent.py](test_v10_independent.py) | Independent Python sieve, Fermat and Miller–Rabin checks |
| [test_cuda_v9.py](test_cuda_v9.py) | CUDA v9 prefix boundaries, known starts, lanes and the full 43# control |
| [test_v9_independent.py](test_v9_independent.py) | Recount KT18 using CUDA or [saved output](fixtures/v9-kt18.txt) |
| [test_sieve_math.py](test_sieve_math.py) | Reconstruct the wheel counts and one KT19 warp step on a CPU |
| [replay_campaign.py](replay_campaign.py) | Replay December data on CPU v9 or sweep each prefix with CUDA v10.1 |

## Legacy v8 tests

| File | Purpose |
|---|---|
| `test_features_actually_run.sh` | External smoke tests for CUDA feature flags |
| `test_ckpt_identity_mismatch.sh` | Checkpoint identity mismatch behavior |
| `test_sigkill_resume_idempotent.sh` | SIGKILL/resume idempotence regression |
| `test_misalignment_regression.sh` | Remote GPU misalignment regression cases |
| `test_e2e_runner_soak.sh` | Remote end-to-end soak harness |
| `parse_runner_telemetry.py` | Parses runner logs into structured telemetry |
| `select_records_by_bit_bucket.py` | Selects records for benchmark/test buckets |
| `wheel_parity_KT19_P0_37.txt` | Canonical wheel-offset fixture used by CUDA tests |

## Running Tests

Most local coverage is reached through engine targets:

```bash
make -C src/cpu test
make -C src/cuda test-v8
```

Remote GPU tests require explicit `SSH_HOST`, `SSH_PORT`, and related
environment variables. They are intended for operator use, not for default CI.

## Runtime Artifacts

`tests/soak_artifacts/` is ignored and should contain only local run output.
Do not commit new soak logs or remote host captures.
