# falak-options

Price European and American options, measure European sensitivities, and
infer implied volatility from a quote. The scalar API uses Decimal amounts,
rates and times. A separate float64 solver processes arrays of European
quotes.

Extracted from Falak, a research and engineering project I built. It never traded real money, and this repo makes no performance claims.

## Install

From a checkout with Python 3.11 or newer, run

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -e .
```

The scalar code needs only mpmath for the normal distribution. Install
`python -m pip install -e '.[vector]'` for the NumPy and SciPy batch solver.

## Price a synthetic put

A put with spot and strike both at 100 expires in six months. Compare
immediate exercise rights with exercise at maturity.

```python
import decimal
from falak_options import black_scholes, crr_american
D = decimal.Decimal
terms = black_scholes.PricingInputs(
    D("100"), D("100"), D("0.5"), D("0.04"), D("0.20"),
    black_scholes.OptionRight.PUT)
european = black_scholes.BlackScholesPricer().price(terms)
american = crr_american.CrrAmericanPricer().price(terms)
print(european.theo_price, european.delta)
print(american.theo_price, american.early_exercise_premium)
```

Amounts are per unit of the underlying. Time is in years. Supply annualized
volatility and continuously compounded rates and yields as fractions. Use
decimal strings to avoid carrying binary rounding into the inputs. Theta and
charm measure the passage of one year. Divide vega and rho by 100 for a
one-percentage-point change.

## Methods

See the [algorithm notes](docs/algorithms.md) for pseudocode and worked
examples of American exercise and implied volatility.

| Module | Purpose and reference |
| --- | --- |
| `black_scholes` | [Black and Scholes](https://doi.org/10.1086/260062) prices with [Merton's dividend adjustment](https://finance.martinsewell.com/option-pricing/Merton1973.pdf). Computes delta, gamma, theta, vega, rho, vanna, vomma and charm. |
| `crr_american` | [Cox, Ross and Rubinstein](https://www.sciencedirect.com/science/article/pii/0304405X79900151) binomial tree. At each step, compare exercise with discounted continuation. Returns the price, European benchmark and early exercise premium. |
| `iv_solver` | Invert the European price with safeguarded Halley updates and a bracketed [Brent search](https://maths-people.anu.edu.au/~brent/pub/pub005.html). |
| `crr_iv_solver` | Find a root of the American price error within the region of valid tree probabilities. Each trial uses the same American model. |
| `iv_vec` | Optional European batch inversion using Newton steps and bisection. Inspect the returned diagnostics before using results. |
| `spread_greeks` | Aggregate signed leg exposures and classify common spreads from their rights, strikes, maturities and quantities. |
| `style_router` | Select a model from supplied exercise terms or a symbol heuristic. Pass the exercise style explicitly when known. |
| `settings`, `datetime_coerce` | Frozen precision and convergence controls, and validation of timezone-aware event times. |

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
- If a tree degenerates, the style router can warn and retry a complete
  European calculation when there are no cash payments. Use the direct
  American classes when a model substitution would be unacceptable.
- The models assume constant rates and volatility. No market data,
  contract master, yield curve, transaction costs or execution logic is
  included.

## Tests

Run `python -m pip install -e '.[test]'` followed by `pytest`. The suite
checks Hull and Haug reference examples, put-call parity, finite differences,
tree convergence, price-to-volatility round trips, scalar and vector
agreement, and generated inputs. Regressions exercise degenerate trees,
negative rates, spread signs and concurrent precision settings. See
[CONTRIBUTING.md](CONTRIBUTING.md) for formatting and lint checks.

Licensed under [Apache-2.0](LICENSE).
