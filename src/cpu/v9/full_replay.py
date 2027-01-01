#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Search a complete 37# tile around each known record with v8 and hybrid."""
import csv
from pathlib import Path
import subprocess
import sys

here = Path(__file__).resolve().parent
manifests = (here.parents[2] / "tools/records_manifest.tsv", here / "largest_extra.tsv")
fields = ("offsets", "l2_rej", "ext_rej", "line_in", "passed_line", "passed_fermat", "hits")


def search(pattern, base, variant):
    cmd = [here / "kt_filter_v9", "--pattern", pattern, "--tile-at", base, "--wheel-expr", "37#",
           "--tiles", "1", "--variant", variant]
    proc = subprocess.run(cmd, text=True, capture_output=True, check=True)
    row, = csv.DictReader(proc.stdout.splitlines())
    if not row["offsets"] == row["total_offsets"] == row["candidates"]:
        raise RuntimeError(f"incomplete wheel for {pattern} {variant}")
    if f"HIT {pattern} {base}" not in proc.stderr.splitlines():
        raise RuntimeError(f"{variant} missed {pattern} {base}")
    return tuple(row[key] for key in fields)


writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow(("pattern", "base", *fields))
records = candidates = 0
for path in manifests:
    with path.open(encoding="utf-8") as manifest:
        for record in csv.DictReader(manifest, delimiter="\t"):
            pattern, base = record["pattern"], record["base_dec"]
            expected = search(pattern, base, "v8")
            if search(pattern, base, "hybrid") != expected:
                raise RuntimeError(f"stage counts differ for {pattern} {base}")
            writer.writerow((pattern, base, *expected))
            records += 1
            candidates += int(expected[0])
print(f"PASS {records} full-wheel replays, {candidates} candidates per variant", file=sys.stderr)
