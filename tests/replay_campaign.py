#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Exercise either CPU v9's variant checks or CUDA v10's prefix search on the December finds."""
import argparse
import csv
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/2026-12/KT-2026-12.csv"


def records():
    with DATA.open(encoding="utf-8", newline="") as stream:
        return [(r["pattern_id"], int(r["starting_prime"])) for r in csv.DictReader(stream)]


def cpu_v9(rows):
    selected = [(name, n) for name, n in rows if 65 <= n.bit_length() <= 126]
    with tempfile.TemporaryDirectory() as tmp:
        manifest = Path(tmp) / "december.tsv"
        with manifest.open("w", encoding="ascii") as f:
            print("k", "pattern", "base_dec", sep="\t", file=f)
            for name, n in selected:
                print(name.split("_")[0][2:], name, n, sep="\t", file=f)
        subprocess.run([ROOT / "src/cpu/v9/kt_filter_v9", "--validate-known", manifest],
                       check=True, timeout=180)
    print(f"CPU v9 checked {len(selected)} of {len(rows)} starts. "
          f"{len(rows) - len(selected)} are outside its 65–126 bit range.")


def check_sweep(lines, name, n, suffix):
    lo = (n >> suffix) << suffix
    width = 1 << suffix
    expected = {"pattern": name, "lo": str(lo), "hi": str(lo + width), "lane": "0/1",
                "covered": str(width), "first_unit": "0", "resumed_units": "0"}
    ends = [s for s in lines if s.startswith("EXHAUSTED ")]
    if len(ends) != 1 or ends[0] != lines[-1]:
        raise RuntimeError(f"{name} {n}: missing or repeated completion line")
    fields = dict(word.split("=", 1) for word in ends[0].split() if "=" in word)
    units = int(fields["total_units"])
    if (units <= 0 or int(fields["end_unit"]) != units or int(fields["units"]) != units
            or any(fields.get(k) != v for k, v in expected.items())):
        raise RuntimeError(f"{name} {n}: incomplete or wrong interval")
    hits = [s for s in lines if s.startswith("HIT ")]
    if len(hits) != int(fields["hits"]) or hits.count(f"HIT pattern={name} base={n}") != 1:
        raise RuntimeError(f"{name} {n}: expected the recorded hit exactly once")


def cuda_v10(rows, device):
    # The binary receives only the high bits. Leave 44 bits for it to search.
    suffix = 44
    for name, n in rows:
        cmd = [ROOT / "src/cuda/kt_filter_v10", "--gpu-device", str(device), "--pattern", name,
               "--bits", str(n.bit_length()), "--prefix", bin(n >> suffix), "--sequential", "--quiet"]
        run = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, text=True, timeout=180)
        check_sweep(run.stdout.splitlines(), name, n, suffix)
        print(f"PASS {name} {n}", flush=True)
    print(f"CUDA v10 checked {len(rows)} starts in sequential prefixes.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cpu-v9", action="store_true", help="check the known offset with all CPU variants")
    mode.add_argument("--cuda-v10", metavar="DEVICE", type=int, help="search each prefix on this GPU")
    args = parser.parse_args()
    rows = records()
    if len(rows) != 40 or len(set(rows)) != len(rows):
        raise SystemExit("Expected 40 distinct December finds")
    if args.cpu_v9:
        cpu_v9(rows)
    else:
        cuda_v10(rows, args.cuda_v10)
