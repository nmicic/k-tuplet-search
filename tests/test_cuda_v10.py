#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run the v10 CUDA checks on a selected GPU. No network access required.

Default checks (three to four minutes on an RTX 50 card):
  1. the binary's self-test;
  2. --validate-known: a window around every published record of the manifests;
  3. counts from outside: the published number of prime quadruplets between 10^10 and
     10^11, and the prime triplets between 10^6 and 501*10^6 against a sieve of
     Eratosthenes in this script; both make the GPU lists grow on the selected device;
  4. the 28 November and 4 November KT18_P0 prefixes, as one run and as lanes;
  5. sweeps stopped by --time, SIGINT and SIGKILL, killed before the first periodic
     checkpoint, failed and stalled on purpose, and resumed; refused restarts;
  6. a hunt, its finds checked by a Miller-Rabin test in Python;
  7. command lines that must be refused, stdout that cannot be written;
  8. the independent recount in Python (tests/test_v10_independent.py);
  9. v9 and v10 on the same intervals, when src/cuda/kt_filter_v9 is built.

On a host with several GPUs run it once with a device other than 0 (--gpu-device N, or
--second-device N for the two device checks alone): a thread bound to the wrong device
only shows there.
"""
import argparse
import csv
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import time

root = Path(__file__).resolve().parents[1]
BINARY = root / "src/cuda/kt_filter_v10"
V9 = root / "src/cuda/kt_filter_v9"
COUNTS = ("positions", "survivors", "prp", "candidates", "hits")
MR_BASES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53)


def fields(line):
    return dict(word.split("=", 1) for word in line.split() if "=" in word)


def catalog():
    """Pattern name -> offsets, read from the catalog the binaries are built from."""
    text = (root / "src/common/ktuplet_pattern.c").read_text(encoding="utf-8")
    found = re.findall(r'\{\s*(\d+)\s*,\s*\d+\s*,\s*\{([^}]*)\}\s*,\s*"(KT\d+_P\d+)"\s*\}', text)
    return {name: tuple(int(x) for x in offsets.split(","))[:int(k)] for k, offsets, name in found}


def is_prime(n):
    """Miller-Rabin with 16 fixed bases (a proof below 3.3e24, a strong test above)."""
    if n < 2:
        return False
    for p in MR_BASES:
        if n % p == 0:
            return n == p
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in MR_BASES:
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def fnv1a(data):
    """FNV-1a, 64 bits: the check line of a v10 checkpoint."""
    h = 0xcbf29ce484222325
    for byte in data:
        h = ((h ^ byte) * 0x100000001b3) & 0xffffffffffffffff
    return h


def triplets(lo, hi):
    """Prime triplets (p, p+2, p+6) with lo <= p < hi: an odd-only sieve of Eratosthenes,
    then the AND of three shifted copies, counted through big integers."""
    size = (hi + 8) // 2 + 1                        # sieve[i] stands for 2i+1
    sieve = bytearray([1]) * size
    sieve[0] = 0
    i = 1
    while (2 * i + 1) ** 2 <= 2 * size:
        if sieve[i]:
            p = 2 * i + 1
            sieve[p * p // 2::p] = bytes(len(range(p * p // 2, size, p)))
        i += 1
    count, chunk = 0, 1 << 22
    for a in range(lo // 2, (hi - 1) // 2 + 1, chunk):
        b = min(a + chunk, (hi - 1) // 2 + 1)
        both = (int.from_bytes(sieve[a:b], "little") & int.from_bytes(sieve[a + 1:b + 1], "little")
                & int.from_bytes(sieve[a + 3:b + 3], "little"))
        count += bin(both).count("1")
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gpu-device", type=int, default=0)
    parser.add_argument("--long", action="store_true",
                        help="also the long self-test and the quadruplets between 10^11 and 10^12")
    parser.add_argument("--external-suffix", type=int, choices=[30, 48],
                        help="also launch one sequential prefix search per record with N free low bits")
    parser.add_argument("--no-v9", action="store_true", help="skip the comparison with kt_filter_v9")
    parser.add_argument("--second-device", type=int,
                        help="repeat the record control and the list-growth check on this device too")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)     # keep the order when stdout is a pipe
    device = ["--gpu-device", str(args.gpu_device)]
    offsets = catalog()

    def run(*options, binary=BINARY, show=False):
        proc = subprocess.run([binary, *device, *options], cwd=root, stdout=subprocess.PIPE, text=True, check=True)
        if show:
            print(proc.stdout, end="")
        return proc.stdout.splitlines()

    def sweep(*options):
        """A complete sweep: (fields of its EXHAUSTED line, bases in the order printed)."""
        out = run(*options, "--sequential", "--quiet")
        if not out or not out[-1].startswith("EXHAUSTED "):
            raise RuntimeError(f"incomplete sweep: {' '.join(options)}")
        return fields(out[-1]), [int(fields(line)["base"]) for line in out if line.startswith("HIT ")]

    def is_tuplet(pattern, base):
        return all(is_prime(base + h) for h in offsets[pattern])

    # 1. Self-test: residues, verifier, CPU sieve, GPU Fermat, GPU sieve against the CPU sieve
    #    (single units and whole sweeps in many batches), sweeps against brute force.
    out = run("--test", *(["long"] if args.long else []), show=True)
    if not out[-1].startswith("ALL TESTS PASSED"):
        raise RuntimeError("self-test failed")

    # 2. Every record of the manifests, through the whole pipeline.
    records = []
    for manifest in ["tools/records_manifest.tsv", "src/cpu/v9/largest_extra.tsv"]:
        with (root / manifest).open(encoding="utf-8") as f:
            for record in csv.DictReader(f, delimiter="\t"):
                records.append((record["pattern"], record["base_dec"]))
    out = run("--validate-known")
    found = [(line.split()[1], fields(line)["base"]) for line in out if line.startswith("PASS KT")]
    if sorted(found) != sorted(records) or "gate=PASS" not in out[-1]:
        raise RuntimeError("record replay differs from manifests")
    if not all(is_tuplet(pattern, int(base)) for pattern, base in records):
        raise RuntimeError("a manifest record fails the Python primality test")
    print(out[-1])

    if args.external_suffix:
        # A fresh process per record gets only the high bits, never the base.
        shift = args.external_suffix
        for pattern, expected in records:
            base = int(expected)
            prefix = base >> shift
            stats, hits = sweep("--pattern", pattern, "--bits", str(base.bit_length()), "--prefix", bin(prefix))
            if (int(stats["lo"]) != prefix << shift or int(stats["hi"]) != (prefix + 1) << shift
                    or int(stats["covered"]) != 1 << shift or hits.count(base) != 1
                    or not all(is_tuplet(pattern, hit) for hit in hits)):
                raise RuntimeError(f"sequential prefix failed for {pattern} {expected}")
        print(f"PASS {len(records)} external sequential prefixes, suffix={shift}")

    # 3. Counts from outside this repository. Published (T. R. Nicely; OEIS A050258): prime
    #    quadruplets below 10^10, 10^11 and 10^12 number 180529, 1209318 and 8398278. Both
    #    sweeps return more candidates per batch than the lists first hold, so the driver
    #    thread must grow them on the selected device.
    def grown(*options, dev=device):
        """As sweep(), not quiet: also how many batches ran again with larger lists."""
        proc = subprocess.run([BINARY, *dev, *options, "--sequential", "--report", "0"], cwd=root,
                              stdout=subprocess.PIPE, text=True, check=True)
        out = proc.stdout.splitlines()
        again = [line for line in out if line.startswith("GPU: busy")]
        if not out[-1].startswith("EXHAUSTED ") or len(again) != 1:
            raise RuntimeError(f"incomplete sweep: {' '.join(options)}")
        return (fields(out[-1]), [int(fields(line)["base"]) for line in out if line.startswith("HIT ")],
                int(re.search(r"\| (\d+) batch", again[0]).group(1)))

    decades = [(10 ** 10, 10 ** 11, 1209318 - 180529)]
    if args.long:
        decades.append((10 ** 11, 10 ** 12, 8398278 - 1209318))
    for lo, hi, count in decades:
        stats, hits, again = grown("--pattern", "KT4_P0", "--lo", str(lo), "--hi", str(hi))
        if (len(hits) != count or int(stats["hits"]) != count or len(set(hits)) != count or again < 1
                or not all(lo <= hit < hi for hit in hits) or not all(is_tuplet("KT4_P0", hit) for hit in hits[::97])):
            raise RuntimeError(f"KT4_P0 in [{lo}, {hi}): {len(hits)} quadruplets, published {count}")
        print(f"PASS KT4_P0 [{lo}, {hi}): {count} quadruplets, the published count "
              f"({int(stats['candidates']) - count} base-2 pseudoprime candidates rejected, "
              f"{again} batch(es) run again with larger lists)")
    lo, hi = 10 ** 6, 501 * 10 ** 6
    count = triplets(lo, hi)
    for dev in [device] + ([["--gpu-device", str(args.second_device)]] if args.second_device is not None else []):
        stats, hits, again = grown("--pattern", "KT3_P0", "--lo", str(lo), "--hi", str(hi), dev=dev)
        if len(hits) != count or len(set(hits)) != count or int(stats["hits"]) != count or again < 1:
            raise RuntimeError(f"KT3_P0 in [{lo}, {hi}) on device {dev[1]}: {len(hits)} triplets, sieve {count}")
        if args.second_device is not None:
            target = 5939475363571138621950554773
            proc = subprocess.run([BINARY, *dev, "--pattern", "KT18_P0", "--bits", "93", "--prefix", bin(target)[:47],
                                   "--sequential", "--quiet"], cwd=root, stdout=subprocess.PIPE, text=True, check=True)
            if f"base={target}" not in proc.stdout or f"EXHAUSTED device={dev[1]} " not in proc.stdout:
                raise RuntimeError(f"record control on device {dev[1]}")
        print(f"PASS KT3_P0 [{lo}, {hi}) on device {dev[1]}: {count} triplets, as the sieve of Eratosthenes "
              f"({again} batch(es) run again with larger lists)")

    # 4. v8's 28 November prefix and a 4 November control: 2^48 bases each, as one run and as lanes.
    #    Lanes split the units (residue classes), so each prints the whole window as lo and hi.
    for target in [5939475363571138621950554773, 5873226952993754762331570583]:
        options = ["--pattern", "KT18_P0", "--bits", "93", "--prefix", bin(target)[:47]]
        whole = None
        for lanes in (1, 2, 5):
            total, hits, covered, next_unit, lattice = dict.fromkeys(COUNTS, 0), [], 0, 0, None
            for i in range(lanes):
                stats, lane_hits = sweep(*options, "--prefix-lanes", str(lanes), "--prefix-lane-id", str(i))
                if int(stats["lo"]) != (target >> 48) << 48 or int(stats["hi"]) != ((target >> 48) + 1) << 48:
                    raise RuntimeError("prefix boundary mismatch")
                # The lanes tile the units of one lattice: each starts where the last one ended.
                first, end = int(stats["first_unit"]), int(stats["end_unit"])
                if (first != next_unit or int(stats["units"]) != end - first or stats["lattice"] != (lattice or stats["lattice"])
                        or (i == lanes - 1 and end != int(stats["total_units"]))):
                    raise RuntimeError("the lanes do not tile the units")
                next_unit, lattice = end, stats["lattice"]
                hits += lane_hits
                covered += int(stats["covered"])
                for key in COUNTS:
                    total[key] += int(stats[key])
            whole = whole or total
            if hits != [target] or covered != 1 << 48 or total != whole or total["hits"] != 1:
                raise RuntimeError("known hit or lane totals mismatch")
    print("PASS 28 November and 4 November prefixes as 1, 2 and 5 lanes")

    # 5. Stopped and resumed sweeps. The file of a sweep and the counts of its last line must
    #    not depend on how often and how it was stopped.
    with tempfile.TemporaryDirectory(prefix="kt_v10_") as tmp:
        tmp = Path(tmp)
        lo, width = 36893488212478227330, 10 ** 16
        while True:
            common = ["--pattern", "KT9_P0", "--lo", str(lo), "--hi", str(lo + width), "--sequential", "--quiet"]
            (tmp / "ref.txt").unlink(missing_ok=True)
            t0 = time.time()
            ref = fields(run(*common, "-o", str(tmp / "ref.txt"))[-1])
            seconds = time.time() - t0
            if seconds >= 4 or width >= 10 ** 18:
                break
            width *= 3              # a fast GPU: take a window that leaves time to interrupt
        ref_hits = [line for line in (tmp / "ref.txt").read_text().splitlines() if line.startswith("HIT ")]
        if len(ref_hits) != int(ref["hits"]) or len(ref_hits) < 100:
            raise RuntimeError("reference sweep")

        def hit_lines(path):
            """The HIT lines of a sweep's file. Anything but them and the run's own comment
            lines (headers and footers, which carry times) is an error."""
            lines = path.read_text(encoding="utf-8").splitlines()
            if any(not (line.startswith("HIT pattern=") or line.startswith("# kt_filter_v10 ")) for line in lines):
                raise RuntimeError(f"{path.name}: a line that is neither a find nor a run header")
            return [line for line in lines if line.startswith("HIT ")]

        def launch(name, args_, stop=None, sweep_args=None):
            """One run of the sweep into <name>.txt with <name>.ckpt. stop(process, checkpoint)
            may end it and returns the exit status it then expects. Returns (status, stdout
            lines, stderr text, seconds)."""
            output, checkpoint = tmp / f"{name}.txt", tmp / f"{name}.ckpt"
            command = [BINARY, *device, *(sweep_args or common), "-o", str(output), "--checkpoint", str(checkpoint),
                       *(["--resume"] if checkpoint.exists() else []), *args_]
            t0 = time.time()
            # stdout goes to a file: nobody reads a pipe while this script waits for the
            # checkpoint, and a full pipe would hold the run at its first HIT lines.
            with open(tmp / f"{name}.log", "w", encoding="utf-8") as log, \
                    open(tmp / f"{name}.err", "w", encoding="utf-8") as err:
                with subprocess.Popen(command, cwd=root, stdout=log, stderr=err) as proc:
                    expect = stop(proc, checkpoint) if stop else None
                    status = proc.wait()
            if expect is not None and status != expect:
                raise RuntimeError(f"{name}: exit status {status} after a stop that gives {expect}")
            return (status, (tmp / f"{name}.log").read_text(encoding="utf-8").splitlines(),
                    (tmp / f"{name}.err").read_text(encoding="utf-8"), time.time() - t0)

        def finish(name, sweep_args=None, want=None, want_hits=None, from_start=False):
            """Resumes <name> to its end and compares the file and the last line with the
            uninterrupted sweep. from_start: the checkpoint is the one written at the start,
            so the finds the dead run left in the file must have been set aside."""
            status, out, err, _ = launch(name, [], sweep_args=sweep_args)
            if status != 0 or not out or not out[-1].startswith("EXHAUSTED "):
                raise RuntimeError(f"{name}: the resumed sweep did not complete (status {status}): {err[-300:]}")
            last, want, want_hits = fields(out[-1]), want or ref, ref_hits if want_hits is None else want_hits
            aside = list(tmp.glob(f"{name}.txt.after-checkpoint-*"))
            if from_start and (int(last["resumed_units"]) != 0 or len(aside) != 1
                               or b"HIT pattern=" not in aside[0].read_bytes()):
                raise RuntimeError(f"{name}: the finds of the killed run were not set aside")
            if not from_start and int(last["resumed_units"]) == 0:
                raise RuntimeError(f"{name}: the sweep was never resumed; the test proves nothing")
            if hit_lines(tmp / f"{name}.txt") != want_hits or any(last[key] != want[key]
                                                               for key in (*COUNTS, "covered", "lo", "hi", "sieve")):
                raise RuntimeError(f"{name}: a resumed sweep differs from the uninterrupted one")

        def resumed(name, stop, limit=()):
            """The sweep, stopped three times by stop() or by the options `limit`, then finished."""
            for _ in range(3):
                status, out, err, _ = launch(name, ["--ckpt-interval", "0.2", *limit], stop)
                if any(line.startswith("EXHAUSTED") for line in out):
                    raise RuntimeError(f"{name}: the sweep finished before it was stopped; take a wider window")
                if stop is None and status != 0:        # launch() checked the status after a signal
                    raise RuntimeError(f"{name}: exit status {status} after a stop by --time")
            finish(name)

        def after_checkpoint(proc, checkpoint, sig, minimum=0):
            """Sends sig once the checkpoint is new and the output has `minimum` bytes."""
            deadline = time.time() + 60
            output = checkpoint.with_suffix(".txt")
            before = checkpoint.stat().st_mtime_ns if checkpoint.exists() else None
            while proc.poll() is None and time.time() < deadline:
                now = checkpoint.stat().st_mtime_ns if checkpoint.exists() else None
                if now is not None and now != before and output.exists() and output.stat().st_size >= minimum:
                    time.sleep(0 if minimum else seconds / 8)
                    if proc.poll() is None:
                        proc.send_signal(sig)
                        return -sig if sig == signal.SIGKILL else 0
                    break
                time.sleep(0.01)
            if proc.poll() is None:
                proc.kill()
            raise RuntimeError("the run ended, or wrote no checkpoint, before it could be stopped")

        resumed("time", None, ("--time", f"{seconds / 4:.2f}"))
        resumed("sigint", lambda proc, checkpoint: after_checkpoint(proc, checkpoint, signal.SIGINT))
        resumed("sigkill", lambda proc, checkpoint: after_checkpoint(proc, checkpoint, signal.SIGKILL))

        # A failure in the GPU driver thread, and a GPU call that never returns: the process
        # must end by itself with status 4, certify nothing and leave a checkpoint to resume.
        small = ["--ckpt-interval", "0.2", "--batch-units", str(max(1, int(ref["total_units"]) // 400))]
        status, out, err, took = launch("fault", [*small, "--test-fault", "die@60"])
        if status != 4 or took > 30 or "test fault" not in err or any(line.startswith("EXHAUSTED") for line in out):
            raise RuntimeError(f"an injected failure gave status {status} after {took:.0f} s")
        status, out, err, took = launch("fault", [*small, "--test-fault", "stall@60", "--stall-timeout", "2"])
        if status != 4 or took > 30 or "no progress" not in err or any(line.startswith("EXHAUSTED") for line in out):
            raise RuntimeError(f"an injected stall gave status {status} after {took:.0f} s")
        finish("fault")

        # Killed before the first periodic checkpoint (60 s by default), with finds already in
        # the file: the checkpoint written at the start lets --resume continue, and a new
        # start on the same files is refused, with and without the checkpoint.
        early = ["--pattern", "KT4_P0", "--lo", "10000000000", "--hi", "12000000000", "--sequential", "--quiet"]
        early_ref = fields(run(*early, "-o", str(tmp / "early_ref.txt"))[-1])
        launch("early", ["--batch-units", "1"], sweep_args=early,
               stop=lambda proc, checkpoint: after_checkpoint(proc, checkpoint, signal.SIGKILL, minimum=10000))
        for keep_checkpoint in (True, False):
            saved = (tmp / "early.ckpt").read_bytes()
            if not keep_checkpoint:
                (tmp / "early.ckpt").unlink()
            proc = subprocess.run([BINARY, *device, *early, "-o", str(tmp / "early.txt"), "--checkpoint",
                                   str(tmp / "early.ckpt")], cwd=root, capture_output=True, text=True)
            if proc.returncode != 2 or ("--resume" if keep_checkpoint else "not empty") not in proc.stderr:
                raise RuntimeError("a new start over the files of a killed sweep was not refused")
            (tmp / "early.ckpt").write_bytes(saved)
        finish("early", sweep_args=early, want=early_ref, want_hits=hit_lines(tmp / "early_ref.txt"), from_start=True)

        # Positions are counted in 128 bits: a checkpoint that holds more than 2^64 of them,
        # as one lane of a 95-bit band would, is read and reported exactly.
        body = (tmp / "sigint.ckpt").read_text(encoding="utf-8").rsplit("check ", 1)[0]
        many = (1 << 64) + 12345
        body = re.sub(r"^positions \d+$", f"positions {many}", body, flags=re.M)
        (tmp / "sigint.ckpt").write_text(f"{body}check {fnv1a(body.encode()):016x}\n", encoding="utf-8")
        status, out, err, _ = launch("sigint", [])
        if status != 0 or not out or fields(out[-1]).get("positions") != str(many):
            raise RuntimeError("a position count above 2^64 was not carried through a checkpoint")

        def refused(name, *more, sweep_args=None):
            return subprocess.run([BINARY, *device, *(sweep_args or common), "-o", str(tmp / f"{name}.txt"),
                                   "--checkpoint", str(tmp / f"{name}.ckpt"), *more], cwd=root, capture_output=True,
                                  text=True)

        # A second run on a checkpoint that exists, without --resume, must be refused.
        proc = refused("time")
        if proc.returncode != 2 or "--resume" not in proc.stderr:
            raise RuntimeError("a fresh start over an existing checkpoint was not refused")
        # The counts of a sweep belong to one sieve limit: no resume with another.
        proc = refused("time", "--resume", "--deep-sieve", str(int(ref["sieve"]) + 500))
        if proc.returncode != 2 or "different parameters" not in proc.stderr:
            raise RuntimeError("a resume with another sieve limit was not refused")
        # A resume must refuse an output file whose recorded part was changed, and leave it alone.
        data = bytearray((tmp / "time.txt").read_bytes())
        at = data.index(b"HIT ") + 20
        data[at] = ord("7") if data[at] != ord("7") else ord("3")
        (tmp / "time.txt").write_bytes(data)
        proc = refused("time", "--resume")
        if proc.returncode != 2 or "do not match" not in proc.stderr or (tmp / "time.txt").read_bytes() != data:
            raise RuntimeError("a resume into a changed output file was not refused")
        print(f"PASS stopped sweeps resume to the uninterrupted result ({len(ref_hits)} tuplets, the same HIT "
              "lines in the same order, the same counts): 3 stops each by --time, SIGINT and SIGKILL; an injected "
              "failure and a stall (status 4); a kill before the first periodic checkpoint; refused restarts")

    # 6. A hunt: every find is a tuplet of the band by this script's own test.    # 6. A hunt: every find is a tuplet of the band by this script's own test.
    out = run("--pattern", "KT9_P0", "--bits", "66", "--hunt", "--time", "3", "--seed", "7", "--quiet")
    hits = [int(fields(line)["base"]) for line in out if line.startswith("HIT ")]
    if len(hits) < 100 or not all(1 << 65 <= hit < 1 << 66 and is_tuplet("KT9_P0", hit) for hit in hits):
        raise RuntimeError("hunt")
    bands = run("--pattern", "KT9_P0", "--bits-min", "65", "--bits-max", "67", "--hunt", "--time", "3", "--quiet")
    wide = [int(fields(line)["base"]) for line in bands if line.startswith("HIT ")]
    if ({hit.bit_length() for hit in wide} != {65, 66, 67}
            or not all(is_tuplet("KT9_P0", hit) for hit in wide)):
        raise RuntimeError("hunt over several bands")
    print(f"PASS hunt: {len(hits)} KT9_P0 tuplets of 66 bits and {len(wide)} of 65 to 67 bits, "
          "all confirmed in Python")

    # 7. Command lines that must stop with an error before any search.
    for options in [
        ["--pattern", "KT18_P0", "--bits", "94"],
        ["--pattern", "KT18_P9", "--bits", "94", "--sequential"],
        ["--pattern", "KT18_P0", "--bits", "94", "--sequential", "--hunt"],
        ["--pattern", "KT18_P0", "--bits", "94", "--prefix", "0b0101", "--sequential"],
        ["--pattern", "KT18_P0", "--bits", "94", "--prefix", "0b1", "--sequential", "--prefix-lanes", "4",
         "--prefix-lane-id", "4"],
        ["--pattern", "KT18_P0", "--bits", "94", "--prefix", "0b1", "--hunt", "--prefix-lanes", "4",
         "--prefix-lane-id", "1"],
        ["--pattern", "KT18_P0", "--lo", "100", "--hi", "50", "--sequential"],
        ["--pattern", "KT18_P0", "--lo", "5", "--hi", "500000", "--sequential"],
        ["--pattern", "KT18_P0", "--bits", "400", "--sequential"],
        ["--pattern", "KT18_P0", "--bits", "94", "--prefix", "0b1", "--sequential", "--checkpoint", "x.ckpt"],
        ["--pattern", "KT18_P0", "--bits", "94", "--prefix", "0b1", "--sequential", "--resume"],
        ["--pattern", "KT18_P0", "--bits", "94", "--prefix", "0b1", "--hunt", "--checkpoint", "x.ckpt", "-o",
         "x.txt"],
        ["--pattern", "KT18_P0", "--bits", "94", "--prefix", "0b1", "--sequential", "--deep-sieve", "5"],
        ["--pattern", "KT18_P0", "--bits", "94", "--prefix", "0b1", "--sequential", "--gpu-device", "99"],
        ["--pattern", "KT18_P0", "--bits", "94", "--prefix", "0b1", "--sequential", "--no-such-option"],
        # A lane, a device or a time must be plain decimal: nothing is guessed from '' or 0x.
        ["--pattern", "KT18_P0", "--bits", "94", "--prefix", "0b1", "--sequential", "--prefix-lanes", "16",
         "--prefix-lane-id", ""],
        ["--pattern", "KT18_P0", "--bits", "94", "--prefix", "0b1", "--sequential", "--prefix-lanes", "0x10",
         "--prefix-lane-id", "1"],
        ["--pattern", "KT18_P0", "--bits", "94", "--prefix", "0b1", "--sequential", "--gpu-device", ""],
        ["--pattern", "KT18_P0", "--bits", "94", "--prefix", "0b1", "--sequential", "--time", ""],
    ]:
        with tempfile.TemporaryDirectory(prefix="kt_v10_") as tmp:
            proc = subprocess.run([BINARY, *device, *options], cwd=tmp, capture_output=True, text=True)
            if proc.returncode != 2 or "error:" not in proc.stderr or os.listdir(tmp):
                raise RuntimeError(f"not refused cleanly: {' '.join(options)}")
    control = ["--pattern", "KT18_P0", "--bits", "93", "--prefix", bin(5939475363571138621950554773)[:47]]
    stats, _ = sweep(*control, "--prefix-lanes", "16", "--prefix-lane-id", "010")
    if stats["lane"] != "10/16":
        raise RuntimeError("lane 010 of 16 is lane 10, in decimal")
    print("PASS misuse is refused with exit status 2 and no files")

    # stdout may be the only record of the finds: a run that cannot write it must not succeed.
    if os.path.exists("/dev/full"):
        empty = ["--pattern", "KT18_P0", "--bits", "94", "--prefix", "0b1" + "0" * 46]       # no tuplet there
        for options in (control, [*control, "--quiet"], empty, [*empty, "--quiet"]):
            with open("/dev/full", "w") as full:
                proc = subprocess.run([BINARY, *device, *options, "--sequential"], cwd=root, stdout=full,
                                      stderr=subprocess.PIPE, text=True)
            if proc.returncode != 3:
                raise RuntimeError(f"status {proc.returncode} with a stdout that cannot be written")
        print("PASS a full stdout gives exit status 3")

    # 8. Counts and bases against a sieve written in Python.
    subprocess.run([sys.executable, root / "tests/test_v10_independent.py", *device], cwd=root, check=True)

    # 9. v9 and v10 on the same intervals: the survivors of the sieve to 863, the bases whose
    #    members all pass the base-2 Fermat test, and the tuplets.
    if not args.no_v9 and V9.exists():
        for pattern, options in [
            ("KT18_P0", ["--bits", "94", "--primorial", "13", "--tiles", "6400"]),
            ("KT18_P0", ["--bits", "93", "--primorial", "13", "--start", "5939475363565131497822122410",
                         "--tiles", "64"]),
            ("KT9_P0", ["--wheel-expr", "37#/29/31", "--bits", "66", "--start", "36893488212478227330",
                        "--tiles", "185600"]),
            ("KT12_P1", ["--wheel-expr", "37#", "--bits", "72", "--tiles", "20000"]),
            ("KT19_P1", ["--wheel-expr", "41#", "--bits", "126", "--tiles", "3000"]),
            ("KT16_P0", ["--wheel-expr", "37#", "--bits", "65", "--tiles", "4000"]),
        ]:
            old = run("--pattern", pattern, *options, binary=V9)
            window, last = fields(old[1]), fields(old[-1])
            old_hits = sorted(int(fields(line)["base"]) for line in old if line.startswith("HIT "))
            for extra in ([], ["--stamp-limit", "0"], ["--hot-limit", "0", "--min-line-bits", "12"]):
                stats, hits = sweep("--pattern", pattern, "--lo", window["lo"], "--hi", window["hi"],
                                    "--deep-sieve", "863", *extra)
                if (stats["survivors"] != last["passed_line"] or stats["candidates"] != last["passed_fermat"]
                        or sorted(hits) != old_hits or stats["covered"] != last["covered"]):
                    raise RuntimeError(f"v9 and v10 differ on {pattern} {' '.join(options)}")
            print(f"PASS v9 = v10 on {pattern} [{window['lo']}, {window['hi']}): "
                  f"{last['passed_line']} survivors, {last['passed_fermat']} candidates, {len(old_hits)} tuplets")
    else:
        print("SKIP comparison with kt_filter_v9 (not built, or --no-v9)")

    print("PASS kt_filter_v10")


if __name__ == "__main__":
    main()
