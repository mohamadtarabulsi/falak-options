# falak-options

[![Checks](https://github.com/mohamadtarabulsi/falak-options/actions/workflows/checks.yml/badge.svg?branch=main)](https://github.com/mohamadtarabulsi/falak-options/actions/workflows/checks.yml)
[![PyPI](https://img.shields.io/pypi/v/falak-options)](https://pypi.org/project/falak-options/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](https://github.com/mohamadtarabulsi/falak-options/blob/main/pyproject.toml)
[![Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-287745)](https://github.com/mohamadtarabulsi/falak-options/blob/main/LICENSE)

Compare European and American option prices, calculate European Greeks,
and recover implied volatility from a quote. Use `Decimal` for individual
contracts or the optional NumPy and SciPy solver for batches of European
quotes. The mathematical formulas require no machine learning training
and do not predict future market movements.

[Installation](#installation) · [Quickstart](#quickstart) · [Price your own CSV](#price-your-own-csv) · [Pricing conventions](#pricing-conventions) · [Methods](#methods) · [Algorithms](https://github.com/mohamadtarabulsi/falak-options/blob/main/docs/algorithms.md) · [Contributing](https://github.com/mohamadtarabulsi/falak-options/blob/main/CONTRIBUTING.md)

## Explore pricing and risk

- [Check and interpolate a volatility surface](https://github.com/mohamadtarabulsi/falak-options/blob/main/docs/surface.md) across
  strikes and expirations. The screen flags potential arbitrage for review.
- [Price a book and apply market shocks](https://github.com/mohamadtarabulsi/falak-options/blob/main/docs/portfolio.md) or run batches
  in parallel. [Price European options under Heston](https://github.com/mohamadtarabulsi/falak-options/blob/main/docs/heston.md) with
  your own variance parameters.
- [Reproduce the Cboe comparison](https://github.com/mohamadtarabulsi/falak-options/blob/main/docs/market.md). On one historical SPXW
  chain, **536 of 549** held-out call estimates fell inside the spread.
  This measures interpolation within one snapshot.

Open [the interactive guide](https://github.com/mohamadtarabulsi/falak-options/blob/main/docs/index.html) in a browser from a local
checkout. All calculations run on your device.

## Installation

Install [falak-options from PyPI](https://pypi.org/project/falak-options/)
in a virtual environment with Python 3.11 or later.

```sh
python -m pip install falak-options
falak-options --help
```

The base package uses mpmath for scalar pricing. For batch pricing,
vectorized implied volatility or Heston pricing, add NumPy and SciPy
with the `vector` extra.

```sh
python -m pip install "falak-options[vector]"
```

You can run the Quickstart and price your own CSV files without Git.
To get the sample files used below, clone the repository.

```sh
git clone --depth 1 https://github.com/mohamadtarabulsi/falak-options.git
cd falak-options
```

## Quickstart

**How much does early exercise add to the value of a put?** Compare two
six-month contracts with a spot price and strike of 100, a 4% annual
risk-free rate, 20% volatility and no dividends.

```python
import decimal
from falak_options import black_scholes, crr_american

put = black_scholes.PricingInputs(
    spot=decimal.Decimal(100), strike=decimal.Decimal(100),
    time_to_expiry_years=decimal.Decimal("0.5"),
    risk_free_rate=decimal.Decimal("0.04"), volatility=decimal.Decimal("0.20"),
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

From the repository root, try the [synthetic template](https://github.com/mohamadtarabulsi/falak-options/blob/main/examples/quotes.csv).
Its first two rows reproduce the put comparison above.

```sh
falak-options examples/quotes.csv
```

```csv
line,price_per_unit
2,4.6469
3,4.8222
4,10.4506
5,8.6525
```

Copy the template to `my_quotes.csv` and replace the sample data with
one contract per row. Save it as a comma-separated UTF-8 file. Include
all eight columns in any order. Column names must be unique. You can
keep extra columns such as a symbol or contract ID. The reader ignores
them and accepts mixed case for the headers, style and right.

| Column | What to enter |
| --- | --- |
| `style` | `European` for Black–Scholes or `American` for the adaptive binomial tree |
| `right` | `call` or `put`, also accepted as `C` or `P` |
| `spot`, `strike` | Positive amounts per unit in the same currency |
| `time_to_expiry_years` | Remaining years, such as `0.5` for six months or `0` at expiry |
| `risk_free_rate` | Continuously compounded annual rate, such as `0.04` for 4% |
| `volatility` | Nonnegative annualized volatility, such as `0.20` for 20% |
| `dividend_yield` | Continuous annual yield as a fraction, or `0` for no dividends |

Use a decimal point and omit currency symbols, thousands separators and
percent signs. To save prices, choose a new output file. The module and
installed command accept the same arguments.

```sh
python -m falak_options my_quotes.csv --output prices.csv
```

`line` identifies the first physical line of each input record, counting
the header as line 1. The command rounds prices to four decimal places.
It holds the results in memory until every row succeeds and refuses to
overwrite existing files. The `--output` option requires a filesystem
that supports hard links so the file appears only after the full CSV has
been written. If a contract fails, fix the indicated row and rerun the
command. American pricing errors stop the run.

For the full `Decimal` prices in Python, use the same file directly.

```python
from falak_options import quote_csv

for result in quote_csv.price_csv("my_quotes.csv"):
    print(result.line, result.price_per_unit)
```

## Compare prices with your quotes

Add `bid` and `ask` in the same currency and per-unit scale as the model
price. Both are required with `--market` and must satisfy
`0 ≤ bid ≤ ask`. To trace the results back to your data, include an
optional `quote_id` column. Supply unique, printable IDs after trimming
spaces. IDs beginning with `=`, `+`, `-` or `@` are rejected.

Try the [three synthetic quotes](https://github.com/mohamadtarabulsi/falak-options/blob/main/examples/market.csv).

```sh
python -m falak_options examples/market.csv --market --price-tolerance 0.01
```

| Quote | Model price | Bid–ask | Position | Gap per unit |
| --- | ---: | ---: | --- | ---: |
| put-eu | 4.64695 | 4.64–4.65 | inside | 0 |
| put-us | 4.82497 | 4.69–4.75 | above_ask | +0.07497 |
| call-eu | 10.45058 | 10.46–10.47 | below_bid | −0.00942 |

The `--price-tolerance 0.01` flag refined the tree from 128 to 256 steps,
which explains why the American put costs 4.82497 here and 4.8222 in the
[Quickstart](#quickstart).

The table rounds for display. The command compares unrounded prices.
`gap_per_unit` is zero on either boundary or inside the spread.
Outside, it is the model price minus the nearest boundary. The command
rejects gaps that need more than 4,096 significant digits. Use a gap to
investigate inputs, quote timing and model assumptions. A gap alone
does not establish a trading opportunity.

Use `--audit` without market prices to inspect the European reference,
early exercise premium, tree depth and last refinement change. Missing
diagnostics are blank. In Python, call
`quote_csv.audit_csv("examples/market.csv", market=True)` for the same
comparison with default tree settings.

## Pricing conventions

Amounts are per unit of the underlying. Time is in years. Supply annualized
volatility and continuously compounded rates and yields as fractions. Use
decimal strings to avoid carrying binary rounding into the inputs. Theta and
charm measure the passage of one year. Divide vega and rho by 100 for a
one-percentage-point change.

## Methods

See the [algorithm notes](https://github.com/mohamadtarabulsi/falak-options/blob/main/docs/algorithms.md) for pseudocode and worked
examples of American exercise and implied volatility.

| Module | Purpose and reference |
| --- | --- |
| [`quote_csv`](https://github.com/mohamadtarabulsi/falak-options/blob/main/src/falak_options/quote_csv.py) | Read contracts from a CSV and return the model price and source line for each record. |
| [`black_scholes`](https://github.com/mohamadtarabulsi/falak-options/blob/main/src/falak_options/black_scholes.py) | [Black and Scholes](https://doi.org/10.1086/260062) prices with [Merton's dividend adjustment](https://finance.martinsewell.com/option-pricing/Merton1973.pdf). Computes delta, gamma, theta, vega, rho, vanna, vomma and charm. |
| [`crr_american`](https://github.com/mohamadtarabulsi/falak-options/blob/main/src/falak_options/crr_american.py) | [Cox, Ross and Rubinstein](https://www.sciencedirect.com/science/article/pii/0304405X79900151) binomial tree. At each step, compare exercise with discounted continuation. Returns the price, European benchmark and early exercise premium. |
| [`iv_solver`](https://github.com/mohamadtarabulsi/falak-options/blob/main/src/falak_options/iv_solver.py) | Invert the European price with safeguarded Halley updates and a bracketed [Brent search](https://maths-people.anu.edu.au/~brent/pub/pub005.html). |
| [`crr_iv_solver`](https://github.com/mohamadtarabulsi/falak-options/blob/main/src/falak_options/crr_iv_solver.py) | Find a root of the American price error within the region of valid tree probabilities. Each trial uses the same American model. |
| [`iv_vec`](https://github.com/mohamadtarabulsi/falak-options/blob/main/src/falak_options/iv_vec.py) | Optional European batch inversion using Newton steps and bisection. Inspect the returned diagnostics before using results. |
| [`spread_greeks`](https://github.com/mohamadtarabulsi/falak-options/blob/main/src/falak_options/spread_greeks.py) | Aggregate signed leg exposures and classify common spreads from their rights, strikes, maturities and quantities. |
| [`style_router`](https://github.com/mohamadtarabulsi/falak-options/blob/main/src/falak_options/style_router.py) | Select a model from supplied exercise terms or a symbol heuristic. Pass the exercise style explicitly when known. |
| [`settings`](https://github.com/mohamadtarabulsi/falak-options/blob/main/src/falak_options/settings.py), [`datetime_coerce`](https://github.com/mohamadtarabulsi/falak-options/blob/main/src/falak_options/datetime_coerce.py) | Frozen precision and convergence controls, and validation of timezone-aware event times. |

## How accurate are the prices?

[QuantLib comparisons](https://github.com/mohamadtarabulsi/falak-options/blob/main/docs/reference.md) cover 4,410 European prices,
1,268 implied volatilities, European sensitivities and 26 American prices.
The largest American difference in the reference run was 0.00809 per unit.
Most of those cases start at 1,024 steps. These measurements apply only
to the published grid and settings.

A tree starts at 128 steps by default and retries invalid branch
probabilities up to 2,000 steps. To require agreement between successive
trees as well, set an absolute tolerance per unit.

```sh
falak-options examples/quotes.csv --steps 128 --max-steps 2000 --price-tolerance 0.01
```

In Python, set `GreeksSettings.crr_price_tolerance` to a positive Decimal.
Inspect `CrrResult.steps` and `price_change`. The latter reports the larger
change in the American and European prices. An unset value means no
successive-price check was recorded. Agreement can occur by chance,
particularly if a dividend moves between grid points.

See [runtime measurements](https://github.com/mohamadtarabulsi/falak-options/blob/main/docs/performance.md), [release checks](https://github.com/mohamadtarabulsi/falak-options/blob/main/docs/operations.md)
and [migration notes](https://github.com/mohamadtarabulsi/falak-options/blob/main/CHANGELOG.md).

## Limits

- The American path returns prices and diagnostics only. All Greeks are
  European. At expiry and zero volatility, singular derivatives use explicit
  conventions. They may be discontinuous at the strike.
- A finite tree approximates exercise times. Cash payments use pairs of
  time in years and amount, snapped to tree steps with interpolated
  continuation values. Supply either a continuous yield or a cash schedule.
  Check convergence at more than one step count, especially near dividends.
- A quote may have no identifiable volatility near intrinsic value, at
  expiry or outside the search interval. Decimal precision cannot recover
  information a quote lacks. The batch solver has float64 precision.
  A cash dividend capped at the remaining stock value can give a put
  multiple implied volatilities. A successful inversion finds one root.
  Reprice on more than one mesh before relying on the result.
- Routers raise on a failed tree by default. Only explicit
  `allow_european_fallback=True` can enable a warned substitution after
  degeneracy. Cash schedules and failed convergence checks preclude it.
  A European estimate cannot represent an early exercise right.
- The models assume constant rates and volatility. No market data,
  contract master, yield curve, transaction costs or execution logic is
  included.

## Testing and contributing

From the repository root, install the test dependencies and run the
[test suite](https://github.com/mohamadtarabulsi/falak-options/tree/main/tests).

```sh
python -m pip install -e '.[test]'
python -m pytest
```

The suite
checks Hull and Haug reference examples, put-call parity, finite differences,
tree convergence, price-to-volatility round trips, scalar and vector
agreement, and generated inputs. Regressions exercise degenerate trees,
negative rates, spread signs and concurrent precision settings. See
[CONTRIBUTING.md](https://github.com/mohamadtarabulsi/falak-options/blob/main/CONTRIBUTING.md) for formatting and lint checks.

## Project background

Extracted from Falak, a research and engineering project I built. It never traded real money, and this repo makes no performance claims.

## License

Licensed under the [Apache License 2.0](https://github.com/mohamadtarabulsi/falak-options/blob/main/LICENSE).
