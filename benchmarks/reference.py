# SPDX-License-Identifier: Apache-2.0
"""Compare scalar prices and Greeks to QuantLib. See docs/reference.md."""

import dataclasses
import decimal
import itertools
import math

import QuantLib as ql

from falak_options import black_scholes
from falak_options import crr_american
from falak_options import iv_solver
from falak_options import settings

_RIGHTS = (
    (black_scholes.OptionRight.CALL, ql.Option.Call),
    (black_scholes.OptionRight.PUT, ql.Option.Put),
)
_VERSION = "1.44.1"


@dataclasses.dataclass
class _Check:
    """Accumulate absolute errors and stop at the first failed comparison."""

    name: str
    tolerance: float
    count: int = 0
    worst: float = 0.0

    def compare(self, observed: float, reference: float, case: object) -> None:
        """Reject nonfinite results and identify the failing contract."""
        error = abs(observed - reference)
        if not math.isfinite(error) or error > self.tolerance:
            raise ArithmeticError(
                f"{self.name} failed for {case!r}\n"
                f"observed={observed}, reference={reference}, "
                f"absolute error={error}, limit={self.tolerance}"
            )
        self.count += 1
        self.worst = max(self.worst, error)

    def report(self) -> None:
        """Show how close this metric came to its acceptance threshold."""
        if not self.count:
            raise RuntimeError(f"No observations for {self.name}")
        print(
            f"{self.name:<20} n={self.count:4d}  "
            f"max abs error={self.worst:.4g}  limit={self.tolerance:g}"
        )


def _charm(
    payoff: ql.PlainVanillaPayoff,
    inputs: black_scholes.PricingInputs,
) -> float:
    """Differentiate QuantLib delta with respect to calendar time."""
    spot = float(inputs.spot)
    rate = float(inputs.risk_free_rate)
    carry = rate - float(inputs.dividend_yield)
    years = float(inputs.time_to_expiry_years)
    step = years * 0.001

    def delta(offset: int) -> float:
        # Advancing the valuation date shortens the remaining lifetime.
        term = years - offset * step
        calc = ql.BlackCalculator(
            payoff,
            spot * math.exp(carry * term),
            float(inputs.volatility) * math.sqrt(term),
            math.exp(-rate * term),
        )
        return calc.delta(spot)

    return (8 * (delta(1) - delta(-1)) - (delta(2) - delta(-2))) / (12 * step)


def _implied_volatility(
    solver: iv_solver.IVSolver,
    inputs: black_scholes.PricingInputs,
    premium: float,
) -> float:
    """Recover the generating volatility from an independent premium."""
    result = solver.solve(
        spot=inputs.spot,
        strike=inputs.strike,
        time_to_expiry_years=inputs.time_to_expiry_years,
        risk_free_rate=inputs.risk_free_rate,
        right=inputs.right,
        dividend_yield=inputs.dividend_yield,
        market_price=decimal.Decimal(str(premium)),
    )
    if not result.converged:
        raise ArithmeticError(f"IV search failed for {inputs!r}")
    return float(result.implied_volatility)


def _european() -> None:
    """Check a full Cartesian grid, including deterministic price limits."""
    price = _Check("European price", 1e-10)
    delta = _Check("Delta", 1e-10)
    gamma = _Check("Gamma", 1e-9)
    theta = _Check("Theta", 1e-7)
    vega = _Check("Vega", 1e-10)
    rho = _Check("Rho", 1e-10)
    vanna = _Check("Vanna", 1e-8)
    charm = _Check("Charm", 1e-6)
    recovered = _Check("European IV", 1.1e-8)
    repriced = _Check("IV repricing", 1.1e-8)
    pricer = black_scholes.BlackScholesPricer()
    solver = iv_solver.IVSolver()
    spot = 100
    grid = itertools.product(
        _RIGHTS,
        (10, 50, 80, 95, 100, 105, 120, 200, 1000),
        (0, 1 / (365 * 1440), 1 / 365, 30 / 365, 1, 5, 20),
        (0, 0.004, 0.05, 0.2, 0.5, 1, 3),
        ((0, 0), (0.05, 0), (0.02, 0.1), (-0.02, 0), (-0.03, -0.02)),
    )
    for (right, kind), strike, years, vol, (rate, yield_rate) in grid:
        inputs = black_scholes.PricingInputs(
            spot=decimal.Decimal(spot),
            strike=decimal.Decimal(strike),
            time_to_expiry_years=decimal.Decimal(str(years)),
            risk_free_rate=decimal.Decimal(str(rate)),
            volatility=decimal.Decimal(str(vol)),
            right=right,
            dividend_yield=decimal.Decimal(str(yield_rate)),
        )
        result = pricer.price(inputs)
        forward = spot * math.exp((rate - yield_rate) * years)
        width = vol * math.sqrt(years)
        discount = math.exp(-rate * years)
        expected = ql.blackFormula(kind, strike, forward, width, discount)
        price.compare(float(result.theo_price), expected, inputs)

        # Sensitivities at payoff kinks depend on the chosen convention.
        if width == 0:
            continue
        payoff = ql.PlainVanillaPayoff(kind, strike)
        calc = ql.BlackCalculator(payoff, forward, width, discount)
        delta.compare(float(result.delta), calc.delta(spot), inputs)
        gamma.compare(float(result.gamma), calc.gamma(spot), inputs)
        theta.compare(float(result.theta), calc.theta(spot, years), inputs)
        vega.compare(float(result.vega), calc.vega(years), inputs)
        rho.compare(float(result.rho), calc.rho(years), inputs)
        vanna.compare(float(result.vanna), calc.vanna(spot, years), inputs)
        if years >= 1 / 365:
            charm.compare(float(result.charm), _charm(payoff, inputs), inputs)

        # A flat premium cannot identify volatility to useful precision.
        if calc.vega(years) >= 1:
            implied = _implied_volatility(solver, inputs, expected)
            recovered.compare(implied, vol, inputs)
            quote = ql.blackFormula(
                kind, strike, forward, implied * math.sqrt(years), discount
            )
            repriced.compare(quote, expected, inputs)
    for check in (
        price,
        delta,
        gamma,
        theta,
        vega,
        rho,
        vanna,
        charm,
        recovered,
        repriced,
    ):
        check.report()


@dataclasses.dataclass(frozen=True)
class _Market:
    """Terms in calendar days with optional (ex-day, cash amount) pairs."""

    spot: int
    strike: int
    days: int
    rate: float
    vol: float
    yield_rate: float
    cash: tuple[tuple[int, int], ...] = ()
    steps: int = 1024


_MARKETS = (
    _Market(100, 100, 365, 0.05, 0.2, 0),
    _Market(100, 100, 365, 0.02, 0.2, 0.1),
    _Market(100, 120, 365, 0.05, 0.2, 0.01),
    _Market(100, 80, 365, 0.05, 0.2, 0.15),
    _Market(100, 100, 365, -0.02, 0.2, 0),
    _Market(100, 100, 7, 0.03, 0.2, 0.02),
    _Market(100, 100, 1, 0.03, 0.5, 0.02),
    _Market(100, 100, 730, 0.03, 0.7, 0.02),
    _Market(100, 100, 365, 0.03, 0.05, 0.02),
    # The initial CRR mesh has an invalid probability and must refine.
    _Market(90, 110, 365, 0.05, 0.004, 0, steps=128),
    _Market(100, 100, 365, 0.03, 0.2, 0, cash=((90, 2),)),
    _Market(100, 85, 365, 0.03, 0.2, 0, cash=((30, 2), (180, 2))),
    # Few nodes span the underlying just one day before a cash payment.
    _Market(100, 100, 365, 0, 0.2, 0, cash=((1, 2),)),
)


def _finite_difference(
    market: _Market, kind: int, today: ql.Date, size: int
) -> float:
    """Solve the American exercise problem on a square log-spot/time grid."""
    basis = ql.Actual365Fixed()

    def curve(rate: float) -> ql.YieldTermStructureHandle:
        return ql.YieldTermStructureHandle(ql.FlatForward(today, rate, basis))

    process = ql.BlackScholesMertonProcess(
        ql.QuoteHandle(ql.SimpleQuote(market.spot)),
        curve(market.yield_rate),
        curve(market.rate),
        ql.BlackVolTermStructureHandle(
            ql.BlackConstantVol(today, ql.NullCalendar(), market.vol, basis)
        ),
    )
    schedule = ql.DividendSchedule(
        [ql.FixedDividend(amount, today + day) for day, amount in market.cash]
    )
    option = ql.VanillaOption(
        ql.PlainVanillaPayoff(kind, market.strike),
        ql.AmericanExercise(today, today + market.days),
    )
    # Two damping steps smooth the payoff kink at maturity.
    option.setPricingEngine(
        ql.FdBlackScholesVanillaEngine(process, schedule, size, size, 2)
    )
    return option.NPV()


def _american() -> None:
    """Check reference stability before using the fine mesh for comparison."""
    stability = _Check("FD grid change", 0.001)
    price = _Check("American price", 0.01)
    today = ql.Date(2, 1, 2025)
    ql.Settings.instance().evaluationDate = today
    for market, (right, kind) in itertools.product(_MARKETS, _RIGHTS):
        case = (market, right)
        coarse = _finite_difference(market, kind, today, 800)
        fine = _finite_difference(market, kind, today, 1600)
        stability.compare(coarse, fine, case)
        inputs = black_scholes.PricingInputs(
            spot=decimal.Decimal(market.spot),
            strike=decimal.Decimal(market.strike),
            time_to_expiry_years=decimal.Decimal(market.days) / 365,
            risk_free_rate=decimal.Decimal(str(market.rate)),
            volatility=decimal.Decimal(str(market.vol)),
            right=right,
            dividend_yield=decimal.Decimal(str(market.yield_rate)),
        )
        dividends = [
            (decimal.Decimal(day) / 365, decimal.Decimal(amount))
            for day, amount in market.cash
        ]
        pricer = crr_american.CrrAmericanPricer(
            settings=settings.GreeksSettings(crr_steps=market.steps)
        )
        result = pricer.price(inputs, discrete_dividends=dividends)
        price.compare(float(result.theo_price), fine, case)
    stability.report()
    price.report()


def main() -> None:
    """Run the pinned comparison suite, restoring global pricing settings."""
    if ql.__version__ != _VERSION:
        raise RuntimeError(
            f"Expected QuantLib {_VERSION}, got {ql.__version__}"
        )
    print(f"QuantLib {ql.__version__}")
    with ql.SavedSettings(), decimal.localcontext(prec=30):
        _european()
        _american()


if __name__ == "__main__":
    main()
