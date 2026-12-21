# Falak Options

[![Checks](https://github.com/mohamadtarabulsi/falak-options/actions/workflows/checks.yml/badge.svg?branch=main)](https://github.com/mohamadtarabulsi/falak-options/actions/workflows/checks.yml)
[![PyPI](https://img.shields.io/pypi/v/falak-options)](https://pypi.org/project/falak-options/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](https://github.com/mohamadtarabulsi/falak-options/blob/main/pyproject.toml)
[![Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-287745)](https://github.com/mohamadtarabulsi/falak-options/blob/main/LICENSE)

**Turn option quotes into implied volatility, Greeks and portfolio risk in
Python.** Price European and American contracts, check quotes for inconsistent
prices and see how a portfolio changes when spot or volatility moves.

[Quickstart](#quickstart) · [Use your CSV](#price-your-own-csv) · [Pricing and risk](#explore-pricing-and-risk) · [Results](#how-accurate-are-the-prices) · [Documentation](https://github.com/mohamadtarabulsi/falak-options/blob/main/docs/README.md)

On a [Cboe SPXW sample](https://github.com/mohamadtarabulsi/falak-options/blob/main/docs/market.md), **536 of 549** call prices
interpolated from neighboring strikes fell within the held-out bid and ask.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mohamadtarabulsi/falak-options/blob/main/examples/chain.ipynb)
[Preview the option chain notebook](https://github.com/mohamadtarabulsi/falak-options/blob/main/examples/chain.ipynb) · [CSV format](https://github.com/mohamadtarabulsi/falak-options/blob/main/docs/pricing.md#price-your-own-csv) · [Pricing models](https://github.com/mohamadtarabulsi/falak-options/blob/main/docs/algorithms.md)

## From bid and ask to Greeks

Run the notebook with the sample chain or load your own CSV. It takes the
midpoint of each European quote and finds the volatility that reproduces it.

| Contract | Bid | Ask | Midpoint IV | Delta | Result |
| --- | ---: | ---: | ---: | ---: | --- |
| P100 | 4.62 | 4.68 | 20.0111% | −0.4160 | Priced |
| C105 | 4.07 | 4.13 | 19.0084% | 0.4416 | Priced |
| C115 | 1.40 | 1.30 | — | — | Bid exceeds ask |

The notebook keeps the original quote IDs so you can find the rows to fix.
It also reports gamma, daily theta, vega and rho.

## Installation

Use Python 3.11 or later.

```sh
python -m pip install falak-options
```

For batch pricing, vectorized IV or Heston, install `"falak-options[vector]"`.

## Quickstart

**How much does early exercise add to the value of a put?** Compare two
six-month contracts with a spot price and strike of 100, a 4% annual
risk-free rate, 20% volatility and no dividends.

```python
import decimal
from falak_options import black_scholes, crr_american

put = black_scholes.PricingInputs(
    spot=decimal.Decimal(100),
    strike=decimal.Decimal(100),
    time_to_expiry_years=decimal.Decimal("0.5"),
    risk_free_rate=decimal.Decimal("0.04"),
    volatility=decimal.Decimal("0.20"),
    right=black_scholes.OptionRight.PUT,
)
price = crr_american.CrrAmericanPricer().price(put)
print(f"European {price.european_price:.4f}   American {price.theo_price:.4f}")
```

```text
European 4.6469   American 4.8222
```

The default 128-step tree values the American put about **0.1752** per
unit above the Black–Scholes benchmark. Use `price.early_exercise_premium`
to get the difference before rounding the displayed prices.

## Price your own CSV

Already have volatility estimates? Use the CLI to flag model prices outside
the spread. In an empty directory, try the [sample quotes](https://github.com/mohamadtarabulsi/falak-options/blob/main/examples/market.csv) first.

```sh
curl --no-clobber -fsSLO https://raw.githubusercontent.com/mohamadtarabulsi/falak-options/main/examples/market.csv
falak-options market.csv --market --price-tolerance 0.01
```

| Quote | Model price | Bid–ask | Position | Gap per unit |
| --- | ---: | ---: | --- | ---: |
| put-eu | 4.64695 | 4.64–4.65 | inside | 0 |
| put-us | 4.82497 | 4.69–4.75 | above_ask | +0.07497 |
| call-eu | 10.45058 | 10.46–10.47 | below_bid | −0.00942 |

The `--price-tolerance 0.01` flag refined the tree from 128 to 256 steps,
which explains why the American put costs 4.82497 here and 4.8222 in the
[Quickstart](#quickstart).

Replace the sample rows with your own contracts. Use annual rates and
volatilities as decimals, and quote prices per unit. For contracts without
a bid and ask, use [this template](https://github.com/mohamadtarabulsi/falak-options/blob/main/examples/quotes.csv) and omit `--market`.
See the [column guide](https://github.com/mohamadtarabulsi/falak-options/blob/main/docs/pricing.md) for cash dividends, units and tree settings.

## Analyze an option chain in pandas

To calculate IV and Greeks from quotes, install the pandas extra from
GitHub. This feature is newer than the 0.4.1 release on PyPI.

```sh
python -m pip install "falak-options[pandas] @ git+https://github.com/mohamadtarabulsi/falak-options.git@main"
```

Use the `market.csv` file above. The European rows get midpoint IV and
Greeks. The American put stays in the table with an explanation in `reason`.

```python
import pandas as pd

from falak_options.chain import analyze_chain

quotes = pd.read_csv("market.csv")
result = analyze_chain(quotes)
print(result[["quote_id", "status", "iv", "delta", "reason"]])
```

[Map your column names and interpret the results](https://github.com/mohamadtarabulsi/falak-options/blob/main/docs/pricing.md#analyze-a-dataframe).

## Explore pricing and risk

| Task | Guide |
| --- | --- |
| Check a volatility surface and interpolate between strikes | [Volatility surfaces](https://github.com/mohamadtarabulsi/falak-options/blob/main/docs/surface.md) |
| Reprice a portfolio after a market move | [Portfolio scenarios](https://github.com/mohamadtarabulsi/falak-options/blob/main/docs/portfolio.md) |
| Price European options with stochastic volatility | [Heston pricing](https://github.com/mohamadtarabulsi/falak-options/blob/main/docs/heston.md) |
| Choose a solver and inspect convergence | [Algorithms](https://github.com/mohamadtarabulsi/falak-options/blob/main/docs/algorithms.md) · [Benchmarks](https://github.com/mohamadtarabulsi/falak-options/blob/main/docs/performance.md) |

## How accurate are the prices?

**Interpolating market quotes.** We used 573 calls across 24 expirations
from the August 25, 2023 SPXW snapshot and held out 549 more. Falak filled in
each missing strike using calls from the same expiration. **536 prices fell
inside the spread and 13 fell outside.** The mean absolute difference from
the quoted midpoint was **0.0945 index points**.

[Reproduce the market comparison](https://github.com/mohamadtarabulsi/falak-options/blob/main/docs/market.md) · [See how interpolation works](https://github.com/mohamadtarabulsi/falak-options/blob/main/docs/surface.md)

**Checking numerical accuracy.** On a separate grid of contracts, we compared
Falak with QuantLib 1.44.1. The table shows the largest absolute difference
in each check.

| Calculation | Contracts | Maximum difference |
| --- | ---: | ---: |
| European price | 4,410 | 2.274 × 10⁻¹³ |
| European implied volatility, in decimal units | 1,268 | 9.5 × 10⁻¹¹ |
| American price | 26 | 0.00809 |

[Run the reference checks and inspect the grids](https://github.com/mohamadtarabulsi/falak-options/blob/main/docs/reference.md)

[Contributing](https://github.com/mohamadtarabulsi/falak-options/blob/main/CONTRIBUTING.md) · [Changelog](https://github.com/mohamadtarabulsi/falak-options/blob/main/CHANGELOG.md) · [License](https://github.com/mohamadtarabulsi/falak-options/blob/main/LICENSE)
