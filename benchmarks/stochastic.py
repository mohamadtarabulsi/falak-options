# SPDX-License-Identifier: Apache-2.0
"""Cross-check Heston and Black-Scholes prices. See docs/heston.md."""

import decimal
import itertools
import math

import QuantLib as ql
from scipy import integrate

from falak_options import black_scholes
from falak_options import heston

_RIGHTS = (
    (black_scholes.OptionRight.CALL, ql.Option.Call),
    (black_scholes.OptionRight.PUT, ql.Option.Put),
)
# Initial volatility, mean reversion, long-run variance, vol of vol,
# correlation, risk-free rate, continuous dividend yield.
_REGIMES = (
    ("0.2", "2", "0.04", "0.3", "-0.7", "0.03", "0.01"),
    ("0.35", "0.4", "0.09", "1.2", "-0.9", "-0.01", "0.04"),
    ("0.12", "0.25", "0.025", "0.8", "0.9", "0.05", "0"),
    ("0.6", "5", "0.01", "0.1", "0", "0", "-0.01"),
    ("0.05", "0.5", "0.035", "1.5", "0.975", "0.02", "0.01"),
    ("0.05", "0.5", "0.035", "1.5", "-0.975", "0.02", "0.01"),
)
_SLOW_DECAY = (
    ("0.03", "0.1", "0.01", "2", "0.98", "0", "0"),
    ("0.03", "0.1", "0.01", "2", "-0.98", "0", "0"),
)


def _error(
    computed: decimal.Decimal, expected: float, limit: float, case: object
) -> float:
    difference = abs(float(computed) - expected)
    if not math.isfinite(difference) or difference > limit:
        raise ArithmeticError(
            f"{case!r}: {computed=} {expected=} {difference=} {limit=}"
        )
    return difference


def _terminal_payoff(inputs: black_scholes.PricingInputs) -> float:
    """Integrate the discounted payoff directly under a standard normal."""
    years = float(inputs.time_to_expiry_years)
    width = float(inputs.volatility) * math.sqrt(years)
    spot = float(inputs.spot) * math.exp(-float(inputs.dividend_yield) * years)
    strike = float(inputs.strike) * math.exp(
        -float(inputs.risk_free_rate) * years
    )
    sign = 1 if inputs.right == black_scholes.OptionRight.CALL else -1

    def payoff(z: float) -> float:
        underlying = spot * math.exp(z * width - 0.5 * width**2)
        density = math.exp(-0.5 * z**2) / math.sqrt(2 * math.pi)
        return density * max(0, sign * (underlying - strike))

    kink = math.log(strike / spot) / width + 0.5 * width
    return integrate.quad(
        payoff, -14, 14, points=[kink], epsabs=1e-12, epsrel=1e-12
    )[0]


def _check_normal() -> None:
    pricer = black_scholes.BlackScholesPricer()
    errors = []
    for (
        volatility,
        strike,
        days,
        (right, _),
        (rate, yield_),
    ) in itertools.product(
        ("0.05", "0.25", "0.9"),
        (60, 100, 160),
        (1, 30, 365, 1825),
        _RIGHTS,
        (("0.05", "0.01"), ("-0.02", "0.03")),
    ):
        inputs = black_scholes.PricingInputs(
            decimal.Decimal(100),
            decimal.Decimal(strike),
            decimal.Decimal(days) / 365,
            decimal.Decimal(rate),
            decimal.Decimal(volatility),
            right,
            decimal.Decimal(yield_),
        )
        errors.append(
            _error(
                pricer.price(inputs).theo_price,
                _terminal_payoff(inputs),
                1e-10,
                inputs,
            )
        )
    print(f"Normal payoff n={len(errors)} max abs error={max(errors):.4g}")


def _check_heston(today: ql.Date) -> None:
    errors = []
    clock = ql.Actual365Fixed()
    spot = ql.QuoteHandle(ql.SimpleQuote(100))

    def curve(rate: decimal.Decimal) -> ql.YieldTermStructureHandle:
        return ql.YieldTermStructureHandle(
            ql.FlatForward(today, float(rate), clock)
        )

    for regime in _REGIMES + _SLOW_DECAY:
        vol, kappa, theta, sigma, rho, rate, yield_ = map(
            decimal.Decimal, regime
        )
        pricer = heston.HestonPricer(
            heston.HestonParameters(kappa, theta, sigma, rho)
        )
        process = ql.HestonProcess(
            curve(rate),
            curve(yield_),
            spot,
            float(vol**2),
            float(kappa),
            float(theta),
            float(sigma),
            float(rho),
        )
        # Gauss-Laguerre resolves the fast-decaying zero-correlation case.
        # The long Fourier tails of the skewed regimes need adaptive nodes.
        model = ql.HestonModel(process)
        engine = (
            ql.AnalyticHestonEngine(model, 1e-11, 10000)
            if rho
            else ql.AnalyticHestonEngine(model, 192)
        )
        grid = (
            ((90, 110), (365,))
            if regime in _SLOW_DECAY
            else ((70, 100, 140), (7, 30, 365, 1825))
        )
        for strike, days, (right, ql_right) in itertools.product(
            *grid, _RIGHTS
        ):
            option = ql.VanillaOption(
                ql.PlainVanillaPayoff(ql_right, strike),
                ql.EuropeanExercise(today + days),
            )
            option.setPricingEngine(engine)
            inputs = black_scholes.PricingInputs(
                decimal.Decimal(100),
                decimal.Decimal(strike),
                decimal.Decimal(days) / 365,
                rate,
                vol,
                right,
                yield_,
            )
            errors.append(
                _error(
                    pricer.price(inputs).theo_price,
                    option.NPV(),
                    1e-8,
                    (regime, strike, days, right),
                )
            )
    print(f"QuantLib Heston n={len(errors)} max abs error={max(errors):.4g}")


def main() -> None:
    """Run both grids, failing immediately on a reference mismatch."""
    if ql.__version__ != "1.44.1":
        raise RuntimeError("Install QuantLib 1.44.1 for this benchmark")
    _check_normal()
    today = ql.Date(2, 1, 2024)
    settings = ql.Settings.instance()
    original = settings.evaluationDate
    try:
        settings.evaluationDate = today
        _check_heston(today)
    finally:
        settings.evaluationDate = original


if __name__ == "__main__":
    main()
