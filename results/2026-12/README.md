# Prime k-tuples found in December 2026

[40 direct finds](KT-2026-12.csv) · [24 patterns](patterns.csv) · [Verification script](verify.py)

Nenad Mićić found these tuples with CUDA v10.1 from 27 to 31 December 2026 UTC. Each row represents one starting prime and one pattern. Shorter tuples contained in a longer find are counted only if found separately.

## Starting primes above the earlier highs

Eight starts exceeded the highest value listed before the search for the same tuple size and diameter. Gain is `100 × (start / earlier high − 1)`, rounded to two decimal places. Both KT18 rows use the same earlier high. The tuple labels link to Norman Luhn’s history tables. Select a starting prime to open its pattern in the [interactive analyzer](../../visualizations/README.md). In the last two rows, `q#` means the product of all primes up to q.

| History | Starting prime | Earlier high | Gain |
|:---|:---|:---|---:|
| [KT19](https://pzktupel.de/KTHIST/kt019.php) | [`1286525836718182198236532704157`][view-1] | `622803914376064301858782434517` | +106.57% |
| [KT18](https://pzktupel.de/KTHIST/kt018.php) | [`15025762660535465750506051393`][view-2] | `5939475363571138621950554773` | +152.98% |
| [KT18](https://pzktupel.de/KTHIST/kt018.php) | [`14961100722440050717186845133`][view-3] | `5939475363571138621950554773` | +151.89% |
| [KT17](https://pzktupel.de/KTHIST/kt017.php) | [`160029823159700138408694119666413`][view-4] | `150048143328514263089612453401301` | +6.65% |
| [KT16](https://pzktupel.de/KTHIST/kt016.php) | [`14000006237360625237916538784633163`][view-5] | `13125343221510995631897017912127497` | +6.66% |
| [KT15](https://pzktupel.de/KTHIST/kt015.php) | [`4000000000005140999287668874362305331767`][view-6] | `3935528834264082715676344453070223651377` | +1.64% |
| [KT14](https://pzktupel.de/KTHIST/kt014.php) | [`50000000000000000000002224830659631174931688697411`][view-7] | `14815550 × 107# + 4385574275277311` | +31.50% |
| [KT13](https://pzktupel.de/KTHIST/kt013.php) | [`110000000000000000000000000000000000007645604199588049800376286241`][view-8] | `9985637467 × 139# + 3629868888791261` | +10.00% |

[view-1]: https://nmicic.github.io/k-tuplet-search/visualizations/k-tuplet-analyzer/index.html?n=1286525836718182198236532704157&offsets=0%2C4%2C6%2C10%2C12%2C16%2C24%2C30%2C34%2C40%2C42%2C46%2C52%2C54%2C60%2C66%2C70%2C72%2C76&fmt=dec
[view-2]: https://nmicic.github.io/k-tuplet-search/visualizations/k-tuplet-analyzer/index.html?n=15025762660535465750506051393&offsets=0%2C4%2C6%2C10%2C16%2C18%2C24%2C28%2C30%2C34%2C40%2C46%2C48%2C54%2C58%2C60%2C66%2C70&fmt=dec
[view-3]: https://nmicic.github.io/k-tuplet-search/visualizations/k-tuplet-analyzer/index.html?n=14961100722440050717186845133&offsets=0%2C4%2C6%2C10%2C16%2C18%2C24%2C28%2C30%2C34%2C40%2C46%2C48%2C54%2C58%2C60%2C66%2C70&fmt=dec
[view-4]: https://nmicic.github.io/k-tuplet-search/visualizations/k-tuplet-analyzer/index.html?n=160029823159700138408694119666413&offsets=0%2C4%2C6%2C10%2C16%2C18%2C24%2C28%2C30%2C34%2C40%2C46%2C48%2C54%2C58%2C60%2C66&fmt=dec
[view-5]: https://nmicic.github.io/k-tuplet-search/visualizations/k-tuplet-analyzer/index.html?n=14000006237360625237916538784633163&offsets=0%2C4%2C6%2C10%2C16%2C18%2C24%2C28%2C30%2C34%2C40%2C46%2C48%2C54%2C58%2C60&fmt=dec
[view-6]: https://nmicic.github.io/k-tuplet-search/visualizations/k-tuplet-analyzer/index.html?n=4000000000005140999287668874362305331767&offsets=0%2C2%2C6%2C12%2C14%2C20%2C26%2C30%2C32%2C36%2C42%2C44%2C50%2C54%2C56&fmt=dec
[view-7]: https://nmicic.github.io/k-tuplet-search/visualizations/k-tuplet-analyzer/index.html?n=50000000000000000000002224830659631174931688697411&offsets=0%2C2%2C6%2C8%2C12%2C18%2C20%2C26%2C30%2C32%2C36%2C42%2C48%2C50&fmt=dec
[view-8]: https://nmicic.github.io/k-tuplet-search/visualizations/k-tuplet-analyzer/index.html?n=110000000000000000000000000000000000007645604199588049800376286241&offsets=0%2C2%2C6%2C8%2C12%2C18%2C20%2C26%2C30%2C32%2C36%2C42%2C48&fmt=dec

`found_utc` gives the UTC date of the first report from the search. The history tables date both KT18s and the smaller KT19 to 28 December, one day after the UTC reports. The larger KT19 was reported on 30 December UTC and listed under 31 December.

## Reading the CSVs

For a row with `starting_prime` p, the consecutive primes are p + d for every d in `offsets`. The first offset is zero and the last is the `diameter`. `digits` counts decimal digits in p. Import `starting_prime` and `checked_to_exclusive` as text in spreadsheets to preserve every digit.

`pattern_id` joins the files. The pattern named by `reflection_id` has the offsets in reverse order, each subtracted from the diameter. `sm_column` names the corresponding column of [SM13](https://pzktupel.de/SMPHP/SM13.php), [SM14](https://pzktupel.de/SMPHP/SM14.php) or [SM15](https://pzktupel.de/SMPHP/SM15.php). For example, the 50-digit `KT13_P5` minimum equals 10⁴⁹ + `37383645873817086328311`. Its SM13 column is P2.

## Minimum starts

For a D-digit minimum, completed search windows cover every start in `[10^(D−1), checked_to_exclusive)` for that pattern. A blank `minimum_scope` makes no minimum claim. The 24 minima cover 18 distinct patterns, counting each digit length separately.

| Scope | Meaning |
|:---|:---|
| `pattern` | Smallest starting prime for that offset list and digit length |
| `overall` | Smallest across all patterns of the same size, diameter and digit length, including reflections |

Four of the 24 qualify as overall minima.

| Tuple | Digits | Smallest starting prime | Pattern |
|:---|---:|:---|:---|
| KT17 | 30 | `100000186787414552550831916937` | KT17_P0 |
| KT16 | 35 | `10000000000217430114677059210579667` | KT16_P0 |
| KT16 | 30 | `100000098106792559718364935617` | KT16_P0 |
| KT15 | 35 | `10000000000018672442318993990276777` | KT15_P1 |

## Verification

Run these commands from this directory. The first uses only Python 3. The second requires PARI/GP (`gp` on PATH) and checks every integer in each span, including the gaps between the 596 primes.

```sh
python3 verify.py
python3 verify.py --prove
```

To reproduce the larger KT19 in GP, compare the returned offsets with `KT19_P0` in [patterns.csv](patterns.csv).

```gp
p = 1286525836718182198236532704157
select(d -> isprime(p + d, 2), [0..76])
```

The script checks catalogue consistency, minimum labels and bounds against the supplied rows. The minimum claims rely on completed search windows. The CSVs record the bounds, so verifying full coverage independently requires rerunning those intervals.

For a solver replay from the repository root, see the [CPU and CUDA checks](../../TESTING.md).
