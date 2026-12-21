# Independent pricing checks

Run the [comparison script](../benchmarks/reference.py) from the repository
root in a fresh Python environment.

```sh
python -m pip install -e '.[audit]'
python benchmarks/reference.py
```

The script requires QuantLib 1.44.1. It prints the count, maximum absolute
error and limit for each check. A nonfinite result, a discrepancy above the
limit or an empty check causes a nonzero exit. The first discrepancy includes
the contract so it can be reproduced. No market data or random draws are
needed.

## Results for version 0.3.0

The largest absolute differences on Python 3.11 with QuantLib 1.44.1
were as follows. The last row compares two QuantLib grids.

| Comparison | Contracts | Maximum absolute difference |
| --- | ---: | ---: |
| European price | 4,410 | 2.274e-13 |
| European implied volatility | 1,268 | 9.5e-11 |
| European price at recovered volatility | 1,268 | 5.802e-9 |
| American price | 26 | 0.00809 |
| American reference grid change | 26 | 0.0007398 |

## European prices and Greeks

QuantLib's `blackFormula` prices a forward with discount factor
`exp(-rT)`, forward `S exp((r-q)T)` and standard deviation `σ sqrt(T)`.
Each of the 4,410 calls and puts uses spot 100 and one combination from the
full grid below. Rates and volatilities are annual fractions.

| Input | Values |
| --- | --- |
| Strike | 10, 50, 80, 95, 100, 105, 120, 200, 1,000 |
| Expiry | Now, 1 minute, 1 day, 30 days, 1 year, 5 years, 20 years |
| Volatility | 0, 0.004, 0.05, 0.2, 0.5, 1, 3 |
| Rate and yield | (0, 0), (0.05, 0), (0.02, 0.1), (-0.02, 0), (-0.03, -0.02) |

For the 3,240 contracts with positive time and volatility, compare six
sensitivities with QuantLib's `BlackCalculator`. At expiry and zero
volatility, payoff kinks make derivative conventions significant, so the
suite checks only prices there. Theta is per year. Vega and rho are per
unit change in annual volatility and interest rate, respectively.

| Quantity | Absolute limit |
| --- | ---: |
| Price per underlying unit, delta, vega, rho | 1e-10 |
| Gamma | 1e-9 |
| Vanna | 1e-8 |
| Theta | 1e-7 |
| Charm | 1e-6 |

The limits allow for binary64 rounding in the reference and in conversion
from Decimal. In the one-minute cases the smallest positive standard
deviation is about 0.0000055. Dividing by small standard deviations amplifies
rounding in gamma and vanna. Annualizing theta over a short remaining
lifetime can also amplify cancellation. Absolute errors avoid dividing by
nearly zero prices or sensitivities in the tails.

For charm, approximate the change in QuantLib delta per year of elapsed
calendar time with a centered five-point difference. Each step shortens
remaining life by 0.1% of its original value. Differencing adds truncation
error and amplifies rounding, so this check uses a wider limit and only the
2,700 contracts with at least one day left and positive volatility.

## European implied volatility

Feed each independent premium to `IVSolver` without supplying the generating
volatility. Require convergence, recover the original volatility and reprice
the estimate with QuantLib. Both the absolute volatility error and the
absolute repricing error must be at most 1.1e-8.

The test includes 1,268 contracts with QuantLib vega of at least 1. A local
price error of 1e-8 at that sensitivity corresponds to a volatility error
of about 1e-8 or less. The extra 10% allows for curvature and numerical
rounding. Below the cutoff, a tiny premium change can move the implied
volatility materially. Those cases remain in the price checks.

## American prices

Each of 13 markets has both a call and a put. QuantLib solves the exercise
problem by finite differences with `FdBlackScholesVanillaEngine`, two
damping steps and the spot model for cash dividends. Valuation is on
2 January 2025 with Actual/365 Fixed, flat continuously compounded rates
and constant volatility. The sample covers 1 to 730 days, negative rates,
continuous yields, early exercise and one or two cash payments.

The reference price must move by at most 0.001 when the time and log-spot
grid sizes both increase from 800 to 1,600. The absolute gap between the
fine grid and the American lattice must be at most **0.01 per underlying
unit**. This sets a one-cent comparison budget with one tenth of that
amount as the reference stability threshold. Successive grids can share a
bias, so this check cannot establish an absolute error bound.

The lattice starts at 1,024 steps except in the low-volatility case. Two
particularly sensitive cases are worth inspecting when changing the tree.

- A one-year put with spot 90, strike 110, rate 5%, zero yield and volatility
  0.4% starts at 128 steps. The initial transition probability exceeds one.
  Refinement should recover the immediate exercise value of 20.
- With spot and strike 100, zero rates, 20% volatility and one year left, a
  cash payment of 2 on day one leaves few tree nodes before the payment.
  This stresses interpolation near the root. The fine grid gives about
  8.92643 for the put and 6.92644 for the call.

These checks exercise specific scalar models and meshes. They do not
establish one-cent accuracy at the default lattice depth, validate
American implied volatility or cover arbitrary dividend schedules.
