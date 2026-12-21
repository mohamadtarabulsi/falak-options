# Interpolate European call prices and implied volatility

Use `falak_options.surface` to check a cross-section of calls and estimate a
premium between observed strikes and expiries. Prices, year fractions, forwards
and discount factors use `Decimal`. Keep one underlying, valuation instant,
currency, day-count convention and settlement convention per surface.

## Price a nine-month call

These example rows give years to expiry, strike, premium per unit, forward
and discount factor, in that order. Replace the rows with your own data.
Pass the forward and discount factor from your curves at the query expiry.

```python
from decimal import Decimal as D

from falak_options.surface import CallQuote, VolatilitySurface, screen_quotes

rows = [
    ("0.5", "80", "22", "100", "1"),
    ("0.5", "100", "6", "100", "1"),
    ("0.5", "120", "1", "100", "1"),
    ("1", "88", "26.125", "110", "0.95"),
    ("1", "110", "10.45", "110", "0.95"),
    ("1", "132", "3.135", "110", "0.95"),
]
quotes = [CallQuote(*map(D, row)) for row in rows]
issues = screen_quotes(quotes)
if issues:
    raise ValueError(issues)

grid = VolatilitySurface(quotes)
time = D("0.75")
premium = grid.call_price(
    time, strike=D("105"), forward=D("105"), discount_factor=D("0.975")
)
sigma = grid.volatility(time, strike=D("105"), forward=D("105"))
print(f"{premium:.2f} per unit at {sigma:.4%} annualized volatility")
```

At the forward strike the two normalized prices are 0.06 and 0.10. Halfway
between expiries the normalized price is 0.08. Multiplying by 0.975 and 105
gives **8.19 per unit**.

## What the screen checks

Let $T$ denote years to expiry, $K$ strike, $C$ call premium, $F(T)$ the
forward and $D(T)$ the present value of one unit payable at expiry. Write
$x=K/F(T)$ and $c=C/(D(T)F(T))$. For a nonnegative underlying with deterministic
interest rates and proportional dividend yield, $S_T/F(T)$ is a martingale and
$c$ equals the expected positive part of $S_T/F(T)-x$. Convexity of the payoff
then implies that $c$ cannot decrease with time at fixed $x$. See
[Gatheral and Jacquier, section 2](https://arxiv.org/pdf/1204.0646).

`screen_quotes` returns a tuple of `Violation` records. Each gives the rule,
expiry in years, normalized strike and, for calendars, the earlier expiry.
The calculation uses exact fractions with no tolerance for quote rounding.
The reported strike ratio uses 30 significant digits.

| Rule | Condition that triggers a finding |
| --- | --- |
| `bounds` | $c < \max(1-x,0)$ or $c \geq 1$ at a positive strike |
| `vertical` | Slope between successive knots falls outside $[-1,0]$ |
| `positive_plateau` | Two distinct strikes have equal positive premiums, inconsistent with convexity and convergence to zero at large strikes |
| `butterfly` | The next slope is smaller, including the first slope from the known point $(0,1)$ |
| `calendar` | The later normalized call is cheaper at a shared normalized strike |
| `calendar_interpolated` | The same crossing occurs when one price comes from interpolation |

For each expiry pair the screen considers the sorted union of strike ratios in
their overlap. The difference between the two linear interpolants is affine
between consecutive knots, so endpoint comparisons cover each interval. All
expiry pairs matter when strike grids change. Disjoint intervals receive no
calendar test. A crossing involving interpolation can reflect the choice of
interpolant. A midpoint anomaly alone does not establish a tradeable arbitrage.

## Interpolation and limits

`VolatilitySurface` runs the screen during construction and raises `ValueError`
on the first finding. Each expiry needs two or more distinct positive strikes
and one consistent forward and discount factor. Adjacent expiries must share
an interval of positive width. All inputs must be finite. Only quote premiums
can be nonpositive. To bound exact arithmetic, each Decimal coefficient has a
limit of 4,096 digits and each exponent has absolute value at most 4,096.

1. At each bracketing expiry, interpolate $c$ linearly in $x$. At an exact
   expiry use only that slice. Each slice must cover the requested ratio.
2. For bracketing times $T_0 < T < T_1$, use
   $w=(T-T_0)/(T_1-T_0)$ and $c=(1-w)c_0+w c_1$. This convex combination
   preserves monotonicity and convexity in strike on the shared interval.
3. Return $D(T)F(T)c$ for a price. For volatility, invert the normalized
   premium with unit spot, strike $x$ and zero rates. When $x<1$, put-call
   parity gives the out-of-the-money put premium $c-(1-x)$ before rounding.
   Exact intrinsic value maps to zero volatility.

The constructor accepts `settings=GreeksSettings(...)` from
`falak_options.settings`. Output price precision and the European solver's
volatility bracket, tolerances and expiry cutoff come from those settings.
A valid interpolated premium can still fall outside the solver's range.
Inversion propagates `ValueError` or `IVSolverError` in that case.

The surface never extrapolates strikes or time. It takes the supplied curves
as inputs without checking their economic consistency. Avoid applying the
calendar rule directly to American contracts or discrete cash dividends.
Piecewise linear prices have slope jumps at the knots. Use a separate smooth
model for density or local-volatility estimation. Passing these checks leaves
unobserved tails, bid-ask spreads and joint model consistency unresolved.
