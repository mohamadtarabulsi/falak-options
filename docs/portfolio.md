# European portfolio risk and batch pricing

Use [portfolio](../src/falak_options/portfolio.py) to value long and short
European options on multiple underlyings in one currency. Use
[batch](../src/falak_options/batch.py) for large arrays of individual prices.
Both implement Black-Scholes-Merton with continuous dividends.

## Reprice a portfolio

The base package suffices for this example. The book holds two calls on A
and is short three puts on B. Each position specifies its contract multiplier.

```python
from decimal import Decimal as D

from falak_options import black_scholes, portfolio

call = black_scholes.PricingInputs(
    spot=D("100"), strike=D("105"), time_to_expiry_years=D("0.5"),
    risk_free_rate=D("0.03"), volatility=D("0.25"),
    right=black_scholes.OptionRight.CALL,
)
put = black_scholes.PricingInputs(
    spot=D("60"), strike=D("55"), time_to_expiry_years=D("1"),
    risk_free_rate=D("0.03"), volatility=D("0.35"),
    right=black_scholes.OptionRight.PUT,
)
book = [
    portfolio.Position("A", call, quantity=2, multiplier=100),
    portfolio.Position("B", put, quantity=-3, multiplier=50),
]
report = portfolio.evaluate(
    book,
    scenarios=[
        portfolio.Scenario(
            "selloff",
            spot_return={"A": D("-0.1"), "B": D("-0.2")},
            volatility_shift=D("0.05"),
        ),
        portfolio.Scenario(
            "rates and time", rate_shift=D("0.01"), elapsed_years=D("0.1")
        ),
    ],
)
print(f"Base value {report.base.net_price:.2f}")
print(f"A delta {report.base.by_underlying['A'].net_delta:.2f}")
for name, outcome in report.scenarios.items():
    print(f"{name} P&L {outcome.pnl:.2f}")
```

Supply a common valuation date and currency. The library does no FX conversion
or quote synchronization. Each symbol must have one spot. Every scenario
starts from the original terms. The first scenario drops A by 10% and B
by 20% and raises both volatilities by five percentage points. The second
adds one percentage point to all rates and reduces all maturities by 0.1 years.
The optional `event_time` stays as source metadata.

- Both spot returns and volatility shifts accept a single Decimal or a mapping.
  Omitted symbols in a mapping have zero shift. Unknown symbols are errors.
- A scenario may bring the shortest option to expiry. A roll past that point
  would require settlement and reinvestment assumptions, so the call fails.
  Negative volatility and nonpositive shocked spot also fail the entire call.
- P&L is the change in theoretical value with positions held fixed.
  It excludes commissions, funding, hedges and realized cash flows.
  The model leaves unshocked inputs fixed, including implied volatility at
  each strike when spot moves. It has no smile dynamics or exercise policy.

### Interpret the risk

Spread totals use signed quantity times multiplier. The result for each
underlying gives all seven [sensitivities](algorithms.md). Each
`outcome.greeks` also contains the stressed totals. Portfolio value, theta,
vega and rho are sums across symbols. Theta uses a year of calendar time.
Vega and rho use a unit parallel shift. Multiply by 0.01 for a percentage point.

The two portfolio spot sensitivities measure a **common proportional move**.
For symbol `i` with spot `S_i`, sum `S_i * delta_i` for `cash_delta` and
`S_i**2 * gamma_i` for `cash_gamma`. A small return `r` then gives approximate
P&L of `r * cash_delta + 0.5 * r**2 * cash_gamma`. The scenario engine uses
full repricing. It does not rely on that approximation.

The scalar engine uses the configured precision for each leg and 60 digits
for spread and portfolio aggregation. Each scenario stores leg results.
Runtime and memory grow with positions times the number of valuations.

## Price batches with optional threads

Install the vector extra with `python -m pip install 'falak-options[vector]'`
or use `python -m pip install '.[vector]'` in a checkout.

```python
import numpy as np

from falak_options import batch

prices = batch.european_prices(
    spot=100.0, strike=np.linspace(80, 120, 200_000),
    time_to_expiry_years=0.5, risk_free_rate=0.03,
    volatility=0.25, is_call=True, workers=4, chunk_size=32_768,
)
assert prices.shape == (200_000,)
assert np.isfinite(prices).all()
```

Use equal-length, one-dimensional numeric arrays for varying market terms
and booleans for `is_call`. Scalars broadcast across rows. Keep inputs fixed
throughout the call. The result is a float64 price per underlying unit in
input order. Workers process disjoint chunks. One worker is the default.
For small batches thread startup can cost more than the arithmetic.

The implementation computes the cheaper right and adds discounted intrinsic
value for the other right. It integrates the normal density near the midpoint
for very narrow intervals near the money. The default scalar time and
volatility cutoffs apply. In double precision, deep tail premiums can vanish,
and cancellation can affect small differences. Use the Decimal pricer when
small residual values matter. Array validation and range errors fail the
whole call.

## Reproduce the stress test

Run [the benchmark](../benchmarks/portfolio_stress.py) from a checkout with
the vector extra installed.

```sh
python -Werror benchmarks/portfolio_stress.py --size 5000000 --workers 4
```

Seed 85031 generates synthetic contracts with spots from 0.0001 to
1,000,000, maturities through 100 years, annual rates from −10% to 25%
and volatilities through 1,000%. The sample includes exact cutoff values,
zero time or volatility, near-forward strikes, ordinary contracts and tails.

The script checks serial and threaded equality and both rights' bounds
and put-call parity on every row. It samples up to 1,200 distinct rows
across the twelve input groups and compares each with the Decimal pricer.
The error limit is `1e-13` times the larger discounted spot or strike.
This tests absolute accuracy on the scale of the underlying. It provides
no relative error guarantee for tiny premiums.

A five-million-row run on Linux x86-64, AMD EPYC 9V74, Python 3.11.18,
NumPy 2.4.6 and SciPy 1.17.1 passed with maximum scaled error
`8.321e-16`. One worker took 0.466 s and four took 0.169 s for the primary
price vector. These are single-run wall times excluding data generation
and verification. Measure throughput on your own workload and hardware.
