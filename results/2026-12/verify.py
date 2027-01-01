# SPDX-License-Identifier: Apache-2.0
"""Check the December 2026 k-tuples and optionally prove each span with PARI/GP."""
import argparse
import csv
import json
import subprocess
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Tuple size -> (diameter, number of patterns including reflections, direct finds)
SIZES = {13: (48, 6, 15), 14: (50, 2, 4), 15: (56, 4, 6), 16: (60, 2, 6),
         17: (66, 4, 5), 18: (70, 2, 2), 19: (76, 4, 2)}


def require(ok, message):
    if not ok:
        raise SystemExit(message)


def rows(name, header):
    with (HERE / name).open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        require(next(reader, []) == header.split(","), f"{name}: wrong header")
        for line, row in enumerate(reader, 2):
            yield f"{name}:{line}", row


def catalogue():
    expected = {f"KT{k}_P{i}": (k, width) for k, (width, count, _) in SIZES.items()
                for i in range(count)}
    patterns, mirrors = {}, {}
    header = "pattern_id,diameter,reflection_id,sm_column,offsets"
    for loc, (pid, width, mirror, column, field) in rows("patterns.csv", header):
        ds = tuple(map(int, field.split(",")))
        k = len(ds)
        require(expected.pop(pid, None) == (k, int(width)), f"{loc}: unknown or repeated pattern")
        require(ds[0] == 0 and ds[-1] == int(width) and tuple(sorted(set(ds))) == ds
                and ds not in patterns.values(), f"{loc}: invalid or duplicate offsets")
        i = int(pid.split("_P")[1])
        sm = (1, 5, 6, 3, 4, 2)[i] if k == 13 else i + 1
        require(column == (f"P{sm}" if k <= 15 else ""), f"{loc}: wrong SM column")
        patterns[pid], mirrors[pid] = ds, mirror
    require(not expected, f"Missing patterns: {sorted(expected)}")
    for pid, ds in patterns.items():
        reflected = tuple(ds[-1] - d for d in reversed(ds))
        require(patterns.get(mirrors[pid]) == reflected, f"{pid}: wrong reflection")
    return patterns


def check():
    patterns = catalogue()
    spans, smallest, minima, overall = {}, {}, {}, {}
    header = "ktuple,starting_prime,digits,found_utc,diameter,pattern_id,offsets,minimum_scope,checked_to_exclusive"
    dates = {f"2026-12-{day}" for day in range(27, 32)}
    for loc, (label, text, digits, day, width, pid, field, scope, end) in rows("KT-2026-12.csv", header):
        require(pid in patterns and label == pid.split("_")[0], f"{loc}: wrong pattern")
        ds = patterns[pid]
        require(int(width) == ds[-1] and field == ",".join(map(str, ds)), f"{loc}: wrong offsets")
        p, size = int(text), int(digits)
        require(p >= 2 and str(p) == text and len(text) == size and day in dates, f"{loc}: bad start or date")
        require((p, pid) not in spans, f"{loc}: duplicate find")
        spans[p, pid] = ds
        key = pid, size
        smallest[key] = min(p, smallest.get(key, p))
        require(scope in ("", "pattern", "overall") and bool(scope) == bool(end), f"{loc}: invalid scope")
        if scope:
            require(key not in minima and p < int(end) <= 10**size, f"{loc}: invalid minimum or boundary")
            minima[key] = p
            if scope == "overall":
                require((label, size) not in overall, f"{loc}: duplicate overall minimum")
                overall[label, size] = p

    counts = Counter(map(len, spans.values()))
    require(counts == {k: vals[2] for k, vals in SIZES.items()}, "Unexpected tuple counts")
    require(len(minima) == 24 and len(overall) == 4, "Unexpected minimum counts")
    for key, p in minima.items():
        require(p == smallest[key], f"{key}: smaller start in CSV")
    for (label, size), p in overall.items():
        keys = [(pid, size) for pid in patterns if pid.startswith(label + "_")]
        require(all(key in minima for key in keys) and p == min(minima[key] for key in keys),
                f"{label}: inconsistent {size}-digit overall minimum")
    print(f"{len(patterns)} patterns, {len(spans)} tuples, {len(minima)} minima including {len(overall)} overall")
    return spans


def prove(spans):
    # Reconstruct the complete offset list from each start and diameter alone.
    program = "default(nbthreads,1);\n" + "".join(
        f"print(select(d -> isprime({p}+d, 2), [0..{ds[-1]}]))\n"
        for (p, _), ds in spans.items())
    gp = subprocess.run(["gp", "-fq"], input=program, text=True, capture_output=True, timeout=120)
    output = gp.stdout.splitlines()
    require(gp.returncode == 0 and not gp.stderr and len(output) == len(spans),
            gp.stderr or "PARI/GP returned incomplete output")
    for ((p, pid), ds), result in zip(spans.items(), output):
        require(json.loads(result) == list(ds), f"{pid} at {p}: GP returned {result}")
    print(f"PARI/GP verified {sum(map(len, spans.values()))} primes and all intervening gaps")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prove", action="store_true", help="run PARI/GP on every integer in each span")
    args = parser.parse_args()
    try:
        data = check()
        if args.prove:
            prove(data)
    except (ValueError, OSError, csv.Error, subprocess.TimeoutExpired) as exc:
        raise SystemExit(str(exc)) from exc
