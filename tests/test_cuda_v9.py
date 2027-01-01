#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run the v9 CUDA checks on a selected GPU. No network access required."""
import argparse
import csv
from pathlib import Path
import subprocess

root = Path(__file__).resolve().parents[1]


def fields(line):
    return dict(word.split("=", 1) for word in line.split() if "=" in word)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-device", type=int, default=0)
    parser.add_argument("--full43", action="store_true", help="also compare 64 tiles of the full 43# wheel")
    parser.add_argument("--external-suffix", type=int, choices=[30, 48],
                        help="also launch one sequential prefix search per record with N free low bits")
    args = parser.parse_args()

    def run(*options):
        command = [root / "src/cuda/kt_filter_v9", "--gpu-device", str(args.gpu_device), *options]
        proc = subprocess.run(command, cwd=root, stdout=subprocess.PIPE, text=True, check=True)
        print(proc.stdout, end="")
        return proc.stdout.splitlines()

    run("--test")
    records = []
    for manifest in ["tools/records_manifest.tsv", "src/cpu/v9/largest_extra.tsv"]:
        with (root / manifest).open(encoding="utf-8") as f:
            for record in csv.DictReader(f, delimiter="\t"):
                records.append((record["pattern"], record["base_dec"]))

    output = run("--validate-known")
    found = [(line.split()[1], fields(line)["base"]) for line in output if line.startswith("PASS KT")]
    if sorted(found) != sorted(records) or "gate=PASS" not in output[-1]:
        raise RuntimeError("record replay differs from manifests")

    if args.external_suffix:
        # As in validate_records_external.sh, give the actual CLI only the high
        # bits. A fresh process has no access to the expected base via argv.
        shift = args.external_suffix
        for pattern, expected in records:
            base = int(expected)
            prefix = base >> shift
            out = run("--pattern", pattern, "--bits", str(base.bit_length()),
                      "--primorial", "11", "--prefix", bin(prefix), "--prefix-mode", "sequential")
            window = fields(out[1])
            if (not out[-1].startswith("EXHAUSTED ")
                    or int(window["lo"]) != prefix << shift or int(window["hi"]) != (prefix + 1) << shift
                    or out.count(f"HIT pattern={pattern} base={expected}") != 1):
                raise RuntimeError(f"sequential prefix failed for {pattern} {expected}")
        print(f"PASS {len(records)} external sequential prefixes, suffix={shift}")

    # Repeat v8's 28 November prefix and a 4 November control independent of
    # the manifests. Both spellings must search the same whole wheel tiles.
    for target in [5939475363571138621950554773, 5873226952993754762331570583]:
        options = ["--pattern", "KT18_P0", "--bits", "93", "--prefix", bin(target)[:47],
                   "--primorial", "11"]
        for lanes, mode in [(1, "--exhaustive"), (2, "--sequential")]:
            ranges, hits = [], []
            totals = dict.fromkeys(("tiles", "covered", "padded_span", "candidates", "l2_rej",
                                    "ext_rej", "line_in", "passed_line", "passed_fermat", "hits"), 0)
            for i in range(lanes):
                output = run(*options, mode, "--prefix-lanes", str(lanes), "--prefix-lane-id", str(i))
                if not output[-1].startswith("EXHAUSTED "):
                    raise RuntimeError("incomplete search")
                params, stats = fields(output[1]), fields(output[-1])
                ranges.append((int(params["lo"]), int(params["hi"])))
                hits.extend(int(fields(line)["base"]) for line in output if line.startswith("HIT "))
                for key in totals:
                    totals[key] += int(stats[key])
            if (ranges[0][0] != (target >> 48) << 48 or ranges[-1][1] != ((target >> 48) + 1) << 48
                    or any(a[1] != b[0] for a, b in zip(ranges, ranges[1:])) or hits != [target]
                    or totals["covered"] != 1 << 48 or totals["hits"] != 1):
                raise RuntimeError("prefix boundary or known hit mismatch")
            if lanes == 1:
                reference = totals
            elif totals != reference:
                raise RuntimeError("split prefix counts differ from the single-lane search")

    if args.full43:
        # Full 64-tile reference from the CPU v9 hybrid filter.
        out = run("--pattern", "KT18_P0", "--bits", "93", "--primorial", "13",
                  "--start", "5939475363565131497822122410", "--tiles", "64")
        expected = dict(candidates=6578073600, l2_rej=5265088896, ext_rej=1100816901,
                        line_in=212167803, passed_line=182339, passed_fermat=1, hits=1)
        if ("HIT pattern=KT18_P0 base=5939475363571138621950554773" not in out
                or not out[-1].startswith("EXHAUSTED ")
                or any(int(fields(out[-1])[k]) != v for k, v in expected.items())):
            raise RuntimeError("full 43# CPU regression mismatch")
    print(f"PASS GPU {args.gpu_device}, {len(records)} manifest controls, sequential prefix and split lanes")


if __name__ == "__main__":
    main()
