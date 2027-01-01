# From individual starts to a lattice sieve

[Project](../README.md) · [CPU reference](../src/cpu/v9/README.md) · [CUDA v9](../src/cuda/V9.md) · [CUDA v10.1](../src/cuda/V10.md) · [Reproduce the arithmetic](../tests/test_sieve_math.py)

For a fixed set of offsets $H$, find starts $n$ such that every $n+h$ is
prime. The important choice for a CUDA implementation is what one thread
owns. The same divisibility test can reject a single integer, a whole
residue class or a word of consecutive positions on a line.

## Two views of the same rejection

[Open this `KT18_P0` example in the interactive analyzer](https://nmicic.github.io/k-tuplet-search/visualizations/k-tuplet-analyzer/index.html?n=1906230835046648293290043&offsets=0%2C4%2C6%2C10%2C16%2C18%2C24%2C28%2C30%2C34%2C40%2C46%2C48%2C54%2C58%2C60%2C66%2C70&fmt=dec) or follow the two grids below.

```text
n = 1906230835046648293290043
H = 0 4 6 10 16 18 24 28 30 34 40 46 48 54 58 60 66 70
```

Each row below follows one member. Each column translates the entire
tuple by the amount at the top. Read down the outlined column at shift
+2. The member at offset 4 moves to offset 6, another prime, but the
first member moves to a multiple of 3. That alone rules out the start
$n+2$. Nine members in that column share the factor 3.

![Each cell marks a prime or the smallest prime factor after a shift. Moving two places to the right rules out this start.](figures/kt-proximity.svg)

For each prime $q$, the forbidden residues and their count are

$$
F_q=\{-h\bmod q:h\in H\},\qquad \nu_q=|F_q|.
$$

The nine failures become a single crossed-out residue, 0 modulo 3. The
original start has residue 1. Modulo 5, only 3 survives. Modulo 17, both
9 and 12 survive. This rule assumes every member exceeds the sieve prime.
A small-number search must handle equality separately.

![Allowed starting residues through 23. Filled circles follow the example start, open circles mark other choices and crosses mark forbidden residues.](figures/kt-crt.svg)

Let $M=P\#$ be the product of primes through $P$. The Chinese remainder
theorem gives one residue modulo $M$ for each combination of allowed
residues. For the grid above there are 56 choices, including the single
allowed residue modulo 2. In general the number of choices is

$$
A(P)=\prod_{q\le P,\ q\ \mathrm{prime}}(q-\nu_q).
$$

## Why v5 and v8 are legacy engines

![The input to a CUDA thread changes from one integer to one offset, then to a word and finally to eight words.](figures/kt-work.svg)

[**v5**](../src/cuda/kt_filter_v5.cu) visits each starting integer in its
sequential kernel. It reduces the integer modulo $37\#$ and binary-searches
the offset table. For this pattern only 178,752 of the 7,420,738,134,810
integers in one period belong to the wheel. That works out to **41.5 million
lookups per admitted start**. This figure counts operations. It gives no
measured speed ratio for v5.

[**v8**](../src/cuda/kt_filter_v8.cu) fixes the largest source of waste in
v5. A tile spans one period. Each thread takes an allowed offset and
adds the tile base. Threads in the block share residues of the base. The
remaining costs are easier to see once the raw integer scan is gone.

- The next tile loads the same offsets and repeats the early residue tests.
- Early rejection leaves a few active threads in a warp. Those threads
  execute the long Fermat loop while the other threads wait.
- A deeper wheel admits a smaller *fraction* of starts, yet its table can
  be much larger. Adding 47 multiplies the number of offsets by 29.

| KT18_P0 wheel | Allowed offsets | Bytes for eight-byte offsets |
|---|---:|---:|
| 37# | 178,752 | 1,430,016 |
| 43# | 102,782,400 | 822,259,200 |
| 47# | 2,980,689,600 | 23,845,516,800 |

The final row is a projected allocation. It already exceeds v8’s signed
32-bit count. Also check the wheel in the startup banner when comparing
legacy executables. The v5 GPU path uses 37#. The v8 and v9 option
`--primorial 11` selects 37# and `--primorial 13` selects 43#.

## v9 tests a word of tiles

Fix the offset $a$ and change the tile number $Q$. With $P_0$ a multiple
of $M$, every start on the line has the form $n=P_0+a+QM$. For a prime
$q$ outside the wheel, the forbidden indices satisfy

$$
Q\equiv -(P_0+a+h)M^{-1}\pmod q,\qquad h\in H.
$$

For a small example take `KT4_P0` with offsets 0, 2, 6, 8. The wheel
through 5 leaves only 11 modulo 30. The line is $11+30Q$. At 7, starts
with residues 2, 3 or 4 survive, so the first seven positions keep indices
0, 3 and 6. The seven-bit keep mask is 73. The rejection mask is 54.

```python
live = 127 & ~54
starts = []
while live:
    bit = (live & -live).bit_length() - 1
    starts.append(11 + 30 * bit)
    live &= live - 1
assert starts == [11, 101, 191]
```

The [CPU implementation](../src/cpu/v9/filter.h) compares this idea with
the v8 decisions. In the 64-tile KT18 control at 43#, both paths processed
6,578,073,600 wheel candidates. Just 212,167,803 reached the longer sieve,
182,339 reached Fermat and one passed all checks. Applying masks at every
prime wasted work on positions that had already died. The hybrid filter
uses masks for the cheap primes, then enumerates the remaining bits.

In [CUDA v9](../src/cuda/kt_v9_kernel.cuh) each thread handles a fixed
offset for up to 64 tiles. The block queues surviving offset and tile
pairs in shared memory and redistributes the longer sieve work. On queue
overflow the producing thread handles the excess directly. A compact
global list feeds a separate Fermat kernel. If this list overflows, the
host retries disjoint halves before accepting the counts.

## v10.1 generates the lattice as it goes

The [lattice sieve](../src/cuda/kt_filter_v10.cu) stores allowed residues
and their contributions to the CRT sum. For each prime $p$ in the lattice,
write $m_p=M/p$ and $B_p=m_p(m_p^{-1}\bmod p)$. For allowed digits $r_p$,

$$
a=\left(\sum_{p\mid M,\ p\ \mathrm{prime}}r_p B_p\right)\bmod M.
$$

Storage for these digit tables grows with the sum of the allowed counts.
The number of possible lines grows with their product. For KT18 at 53#
there are 104,324,136,000 combinations. Holding the outer digits fixed
and varying the digit for 53 gives a group of 35 lines. The kernel can
derive a requested group directly, without allocating the full array.

There is a limit to the benefit of a larger lattice. Adding prime $p$
reduces the typical length of each line by a factor of $p$. With too few
positions per line the setup cost dominates. The sweep planner normally
keeps at least 1,024 positions on average. Splitting a wide sweep into
lanes preserves that choice. Cutting it into narrower integer intervals
can force a smaller lattice.

## Follow one KT19 into a CUDA warp

Take the [larger December KT19](../results/2026-12/README.md). Its start
was `1286525836718182198236532704157`. In the original interval
$[258\cdot2^{92},266\cdot2^{92})$ the lattice was 67#. The residue 54
modulo 67 selects line 42 of 48, counting from zero. The other residues
select group 204,760,552,513,864. Index $Q=1142$ falls in entry 4 of
that line, at bit 118. Each line occupies 20 entries.

```text
1142 = 4 × 256 + 118
42 × 20 + 4 = 844 = 26 × 32 + 12
118 = 3 × 32 + 22
```

That places the start in **step 26, warp lane 12, word 3, bit 22**.
This is a reconstruction of a logical task. The scheduler can assign it
to different physical warps on different runs.

![Step 26 covers parts of three lines. The KT19 position becomes entry 14 in the first compact list.](figures/kt-warp.svg)

A warp normally processes 32 entries of 256 positions each. After
clipping to the interval, this step has 8,033 real positions. The first
30 sieve primes use periodic masks in shared memory. Two 128-bit loads
per prime supply each thread with masks for its eight 32-bit words.

| Last prime processed | Live starts | Work assigned next |
|---:|---:|---|
| 227 | 66 | Test nonempty words |
| 283 | 33 | One more pass on words |
| 313 | 28 | Pack positions into a list |
| 367 | 16 | Two threads per position |
| 461 | 8 | Four threads per position |
| 773 | 1 | Share the remaining primes across the warp |
| 1,499 | 1 | Emit the coordinate |

A warp reduction counts live bits. Once they fit in 32 slots, a prefix
sum assigns distinct list indices. The KT19 position lands at index 14.
As the list shrinks, more threads cooperate on each position. The
sieve emits a coordinate. Only the next kernel needs to reconstruct the
large integer for the base-2 Fermat test. A further kernel checks the
other members before the host verifies survivors with GMP.

Run `python3 tests/test_sieve_math.py` to reconstruct this step with
ordinary integer division. The script checks the wheel counts, the
position of the hit and every intermediate population in the example.

## What the measurements show

I rented GPU capacity privately for a fraction of the price of a new
GeForce RTX 5090. To measure the gains from the algorithm, I compared
the kernels on the same GPU architecture (RTX 5090) with the same
94-bit `KT18_P0` interval within each test. The first comparison used
a shorter interval than the other two.

| Change | Input | Search speedup | Launch to exit |
|---|---|---:|---:|
| v8 to v9 | Fixed 2⁶⁵-integer prefix at 43# | 47.13× | 2.81× |
| v9 to v10.1 | 4,620,301 complete 43# periods, sieve through 863 | 13.85× | 13.99× |
| v9 to v10.1 | Same periods, v10.1 default sieve through 1,500 | 14.40× | 14.54× |

The first run was short enough that building and uploading the wheel
dominated v9’s elapsed time. To repeat that comparison, build both
executables and give them identical high bits and wheel settings.

```sh
make -C src/cuda kt_filter_v8 kt_filter_v9
set -- --pattern KT18_P0 --bits 94 --primorial 13 \
    --prefix 0b10000000000000000001000000000 --exhaustive
time src/cuda/kt_filter_v8 "$@" --gpu-batch-size 2097152 --gpu-streams 3 --max-time 60
time src/cuda/kt_filter_v9 "$@"
```

Check for full completion. Raise the v8 time limit if needed. Each run
should cover 2,821 tiles and 289,949,150,400 wheel candidates. Compare
v8’s `wall_time_ms` with v9’s `elapsed_s` after converting units. Adding
overlapping stream times would count some work twice.

The two later comparisons used the same half-open interval. Reproduce
the matched-depth comparison with

```sh
make -C src/cuda kt_filter_v9 kt_filter_v10
src/cuda/kt_filter_v9 --pattern KT18_P0 --bits 94 --primorial 13 \
    --start 9935556848709713593939907340 --tiles 4620301
src/cuda/kt_filter_v10 --pattern KT18_P0 --sequential --deep-sieve 863 \
    --lo 9935556848709713593939907340 --hi 9935617295004977070311186370
```

At depth 863, `passed_line` in v9 and `survivors` in v10.1 both equal
**13,146,574,326**. The 53# lattice reduced the number of positions by a
factor of 2.454. Processing the remaining positions was 5.644 times as
fast. Together these changes explain the 13.85× search speedup. The
deeper default sieve left 3,262,907,714 survivors. No tuple was found in
this benchmark.

Compare counts before comparing speeds. Multiplying the ratios across
different windows would give a misleading v8 to v10 estimate. A search
with no hits can still expose a sieve error if the survivor counts differ.
For a positive control use the [short KT19 sweep](../src/cuda/V10.md#a-small-sweep-with-a-known-answer).
