# Interactive k-tuplet analyzer

**[Open the analyzer on GitHub Pages](https://nmicic.github.io/k-tuplet-search/visualizations/k-tuplet-analyzer/index.html)**

Enter a starting integer and select a matching pattern, or open a worked example.

| Example | What to look for |
|---|---|
| [December KT19](https://nmicic.github.io/k-tuplet-search/visualizations/k-tuplet-analyzer/index.html?n=1286525836718182198236532704157&offsets=0%2C4%2C6%2C10%2C12%2C16%2C24%2C30%2C34%2C40%2C42%2C46%2C52%2C54%2C60%2C66%2C70%2C72%2C76&fmt=dec) | The 19 primes run from the starting prime through offset 76. The CRT grid highlights the starting residue for each small prime. |
| [KT18 from the sieve guide](https://nmicic.github.io/k-tuplet-search/visualizations/k-tuplet-analyzer/index.html?n=1906230835046648293290043&offsets=0%2C4%2C6%2C10%2C16%2C18%2C24%2C28%2C30%2C34%2C40%2C46%2C48%2C54%2C58%2C60%2C66%2C70&fmt=dec) | In Composite Proximity, follow the +2 column. Nine members become multiples of 3. The CRT grid combines those failures into one forbidden starting residue. |

Use **Share** to copy a link with the starting value, offsets and number format.
The [December results](../results/2026-12/README.md) link each of the eight
starts above the earlier highs to its own view. The [sieve guide](../docs/ALGORITHM.md)
explains how the two grids relate to the CUDA kernels.

## Run locally

Open [index.html](k-tuplet-analyzer/index.html) in a browser. The page loads
React, React DOM and Babel from cdnjs and runs the calculations in the browser.
No local web server or CUDA installation is required.

For independent proof of the campaign results, use the
[PARI/GP verification script](../results/2026-12/verify.py).
