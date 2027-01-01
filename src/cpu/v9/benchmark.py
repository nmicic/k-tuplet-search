#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run the v9 CPU comparison. CSV on stdout, rates on stderr."""
import csv
from pathlib import Path
from statistics import median
import subprocess
import sys

binary = Path(__file__).resolve().with_name("kt_filter_v9")
# Same sample size on each wheel. A final full 37# case includes a published hit.
cases = [
    ("KT18_P0", 93, "43#"),
    ("KT22_P3", 76, "47#"),
    ("KT24_P3", 80, "47#"),
    ("KT19_P0", 100, "37#"),
    ("KT19_P0", 100, "47#/31"),
    ("KT19_P0", 100, "47#/31/17"),
]
commands = [
    ["--pattern", p, "--bits", str(bits), "--wheel-expr", wheel,
     "--sample", "16384", "--tiles", "1024"] for p, bits, wheel in cases
]
commands.append(["--pattern", "KT18_P0", "--tile-at", "5939475363571138621950554773",
                 "--wheel-expr", "37#", "--tiles", "64"])

for i, command in enumerate(commands):
    data = subprocess.check_output([binary, *command, "--bench", "8"], text=True)
    rows = list(csv.DictReader(data.splitlines()))
    if i == 0:
        print(data.splitlines()[0])
    print(*data.splitlines()[1:], sep="\n", flush=True)
    times = {}
    for row in rows:
        times.setdefault(row["variant"], []).append(float(row["seconds"]))
    if len(times) != 8 or any(len(values) != 8 for values in times.values()):
        raise RuntimeError("incomplete benchmark")
    if "--tile-at" in command and any(int(row["hits"]) < 1 for row in rows):
        raise RuntimeError("no known hit")
    for name, values in times.items():
        seconds = median(values)
        rate = int(rows[0]["candidates"]) / seconds / 1e6
        print(f"  {name:8} {rate:8.1f} M/s  {median(times['v8']) / seconds:6.2f}x", file=sys.stderr)
