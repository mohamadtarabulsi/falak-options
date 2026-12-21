# Heston European options

Use the Heston pricer when you have a starting volatility and risk-neutral
parameters for how variance moves over time. It prices one European call or
put with a constant interest rate and continuous dividend yield. The caller
supplies the parameters. This module does not fit them to a volatility surface.

Install the numerical dependencies with `python -m pip install 'falak-options[vector]'`.

```python
from decimal import Decimal

from falak_options import black_scholes, heston

model = heston.HestonPricer(
    heston.HestonParameters(
        mean_reversion=Decimal("2"),
        long_run_variance=Decimal("0.04"),
        vol_of_vol=Decimal("0.3"),
        correlation=Decimal("-0.7"),
    )
)
terms = black_scholes.PricingInputs(
    spot=Decimal("100"),
    strike=Decimal("100"),
    time_to_expiry_years=Decimal("1"),
    risk_free_rate=Decimal("0.03"),
    dividend_yield=Decimal("0.01"),
    volatility=Decimal("0.20"),
    right=black_scholes.OptionRight.CALL,
)
result = model.price(terms)
print(result.theo_price)  # Approximately 8.59958810 per unit
print(result.integration_error)
```

## Model and units

Measure time in years. Rates are annual continuously compounded fractions.
`volatility` is the initial annualized volatility. Its square is the initial
variance $v_0$. In this example both $v_0$ and the long-run variance equal
0.04. The model still has stochastic variance because `vol_of_vol` is positive.

Under the risk-neutral measure the underlying and variance follow

$$
dS_t/S_t=(r-q)\,dt+\sqrt{v_t}\,dW_t,\qquad
dv_t=\kappa(\theta-v_t)\,dt+\sigma\sqrt{v_t}\,dZ_t,\qquad
d\langle W,Z\rangle_t=\rho\,dt.
$$

| Parameter | Symbol | Domain |
| --- | --- | --- |
| `mean_reversion` | $\kappa$ | Positive |
| `long_run_variance` | $\theta$ | Nonnegative |
| `vol_of_vol` | $\sigma$ | Nonnegative |
| `correlation` | $\rho$ | Strictly between −1 and 1 |

All four fields require finite `Decimal` values. The transform permits
$2\kappa\theta < \sigma^2$, where variance can reach zero.

## Pricing method

The [implementation](../src/falak_options/heston.py) starts with a
Black–Scholes price at the expected average variance and integrates the
difference between two transforms. This reduces cancellation when volatility
of variance is small. For $T>0$ the expected average variance is

$$
\bar v=\theta+(v_0-\theta)\frac{1-e^{-\kappa T}}{\kappa T}.
$$

Write $A=S_0 e^{-qT}$, $B=K e^{-rT}$ and $F=S_0 e^{(r-q)T}$. For either
model $M$ let $\phi_M(u)=E_M[(S_T/F)^{1/2+iu}]$. The Lewis inversion gives
the same additive correction for calls and puts.

$$
P=P_{BS}+\frac{\sqrt{AB}}{\pi}
\int_0^\infty
\frac{\operatorname{Re}[e^{iu\log(A/B)}(\phi_{BS}(u)-\phi_H(u))]}
     {u^2+1/4}\,du.
$$

```text
PriceEuropean(terms, parameters)
    if T = 0
        return (intrinsic value, 0)
    w ← sqrt(expected average variance × T)
    base ← BlackScholes(terms with volatility w / sqrt(T))
    if w = 0 or σ = 0
        return (base, 0)
    scale ← sqrt(A × B) / π
    (integral, error) ← IntegrateDifference(w, log(A / B))
    if integration failed or outputs are nonfinite
        raise ArithmeticError
    price ← base + scale × integral
    if price violates European bounds by more than scale × 10⁻¹⁰
        raise ArithmeticError
    return (clip price to European bounds, scale × error)
```

The Fourier step uses double precision. It rescales frequency to $x=uw$
and uses SciPy's QUADPACK wrappers. When $|\log(A/B)|>6w$ it integrates
the sine and cosine terms separately by cycles. If ordinary quadrature
fails, the pricer retries by cycles when $|\log(A/B)|\ge 0.1w$. Closer to
the forward the cycle length becomes too large. The requested absolute
tolerance is $10^{-11}$ and the unweighted relative tolerance is $10^{-10}$.
The integration error estimates quadrature error in price units. It excludes
roundoff, parameter uncertainty and model error. A tiny absolute error can
still dominate a far out-of-the-money premium.

## Reproduce the checks

```bash
python -m pip install -e '.[test,audit]'
python -m pytest -q tests/test_heston.py
python benchmarks/stochastic.py
```

The [benchmark](../benchmarks/stochastic.py) exits unsuccessfully if any case
exceeds its absolute price tolerance.

| Check | Grid at spot 100 | Cases | Tolerance |
| --- | --- | ---: | ---: |
| QuantLib 1.44.1 analytic Heston | Six parameter sets, strikes 70/100/140, 7/30/365/1825 days, calls and puts | 144 | 1e-8 |
| QuantLib 1.44.1 slow decay | Correlations ±0.98, initial volatility 3%, mean reversion 0.1, long-run variance 0.01, vol of vol 2, zero rates and yields, strikes 90/110, 365 days, calls and puts | 8 | 1e-8 |
| Discounted Black–Scholes payoff integrated against a standard normal | Three volatilities, two rate and yield pairs, strikes 60/100/160, 1/30/365/1825 days, calls and puts | 144 | 1e-10 |

The Heston comparison uses flat curves and Actual/365 Fixed. Stress cases
include correlations of ±0.975, a negative interest rate, high volatility
of variance and short expiries. QuantLib uses 192-point Gauss–Laguerre
integration for zero correlation and adaptive integration elsewhere.

The final check directly integrates the payoff over standard normal draws
from −14 to 14, splitting at the exercise threshold when it lies inside the
interval. This reference uses neither the library's normal CDF nor QuantLib.
The finite grid checks these regimes only. The [tests](../tests/test_heston.py)
also cover the deterministic limit, price bounds, parity, strike monotonicity
and convexity.
