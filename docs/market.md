# How close are interpolated calls to historical quotes?

On the 15:45 snapshot of SPXW options from August 25, 2023, **536 of 549**
held-out call prices lay inside the quoted bid and ask, including endpoints.
The mean absolute difference from the midpoint was **0.094516 index points**.
The median was 0.050000 and the largest miss was 1.325000.

| Expirations | Fitting calls | Bracketed test calls | Rejected brackets | Outside spread |
| ---: | ---: | ---: | ---: | ---: |
| 24 | 573 | 549 | 0 | 13 |

This checks how well local interpolation fills holes in a chain on one day.
It says little about other dates, illiquid wings, the execution price of a
trade or forecasts of tomorrow's market. It does not validate Heston
calibration or the American exercise model.

## Run the benchmark

Read the [Cboe DataShop sample terms and field definitions](https://datashop.cboe.com/option-eod-summary)
before use. The data stays local. The [benchmark](../benchmarks/market.py)
checks the ZIP digest before it opens the sample. If the provider replaces
the file, review the new snapshot and expected results separately.

```sh
uv sync --locked --all-extras --python 3.11
mkdir -p local
curl -fsSL https://datashop.cboe.com/download/sample/217 -o local/spxw.zip
uv run --locked python benchmarks/market.py local/spxw.zip
```

## Method

1. Keep positive, uncrossed paired calls and puts within 3% of the 15:45
   underlying value. Use expiries 7 to 90 calendar days away with ACT/365
   year fractions. Require at least five pairs in each expiry.
2. Sort strikes by price level and reserve positions 1, 3, 5 and so on
   (zero-based) for testing. Omit an unbracketed last strike from the
   test count. No extrapolation is allowed.
3. Use fitting midpoints only. For strike $K_i$ let $s_i=C_i-P_i$.
   Estimate the discount factor $D$ by the median of
   $(s_i-s_j)/(K_j-K_i)$ over all $K_i<K_j$. Estimate the forward $F$ by
   the median of $K_i+s_i/D$. This uses European put-call parity. The
   pairwise median limits the effect of isolated midpoint errors.
4. Check the two fitting calls bracketing each test strike and count any
   rejected pairs. Interpolate their normalized call prices with the
   [surface algorithm](surface.md), then compare the result to the
   withheld bid, ask and midpoint. Each scored contract has equal weight.

## Inconsistent prices

The screen flagged **38 butterfly violations** in the combined fitting grid.
Two bracketing prices can pass the local checks while adjacent triples
violate convexity. The exercise prices from each pair separately to measure
local interpolation error. A single global fit would require reviewing
the flagged inputs first. Midpoint violations can arise from spreads,
rounding and stale quotes. They do not establish a tradable arbitrage.
