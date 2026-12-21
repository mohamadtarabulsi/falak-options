# SPDX-License-Identifier: Apache-2.0
"""Exercise-style selection and explicit whole-model fallback."""

import asyncio
import dataclasses
import decimal
import enum
import re
import warnings

from falak_options import black_scholes
from falak_options import crr_american
from falak_options import crr_iv_solver
from falak_options import iv_solver
from falak_options import settings as config

_EUROPEAN_ROOTS = frozenset({"SPX", "NDX", "RUT", "VIX", "XSP", "DJX"})


class ExerciseStyle(enum.StrEnum):
    """Supported exercise rules."""

    AMERICAN = "american"
    EUROPEAN = "european"


def classify_exercise_style(
    symbol: str, *, vendor_style: str | None = None
) -> ExerciseStyle:
    """Determine exercise style using explicit terms before symbol heuristics.

    Args:
        symbol: Underlying or OCC option symbol.
        vendor_style: Optional American or European designation.

    Returns:
        The explicit style, otherwise European for recognized index roots
        including weekly and PM series, and American for all other symbols.

    Raises:
        ValueError: Bermudan exercise is unsupported.
    """
    token = (vendor_style or "").strip().lower()
    if token in ("american", "european"):
        return ExerciseStyle(token)
    if token == "bermudan":
        raise ValueError("Bermudan exercise is unsupported")
    match = re.match(r"[A-Z]+", symbol.strip().upper())
    if match and any(
        match[0].removesuffix(suffix) in _EUROPEAN_ROOTS
        for suffix in ("", "PM", "W", "P")
    ):
        return ExerciseStyle.EUROPEAN
    return ExerciseStyle.AMERICAN


@dataclasses.dataclass(frozen=True)
class StyleAwarePrice:
    """Price and exercise model used for the calculation.

    Attributes:
        theo_price: Price per unit of the underlying.
        style: Selected exercise style before any fallback.
        used_crr: True if the American pricer supplied the result.
        crr_result: American pricing diagnostics, or None for a European
            calculation, including a fallback.
    """

    theo_price: decimal.Decimal
    style: ExerciseStyle
    used_crr: bool
    crr_result: crr_american.CrrResult | None


def _style(
    symbol: str,
    override: str | None,
    enabled: bool,
    schedule: crr_american.DividendSchedule,
) -> ExerciseStyle:
    style = (
        classify_exercise_style(symbol, vendor_style=override)
        if enabled
        else ExerciseStyle.EUROPEAN
    )
    if schedule and style == ExerciseStyle.EUROPEAN:
        raise ValueError("European pricing cannot use discrete_dividends")
    return style


def _valid_substitute(
    inputs: black_scholes.PricingInputs, price: decimal.Decimal, precision: int
) -> bool:
    """Require both the American exercise floor and European price bounds."""
    with decimal.localcontext(prec=precision):
        tau = inputs.time_to_expiry_years
        stock = inputs.spot * (-inputs.dividend_yield * tau).exp()
        strike = inputs.strike * (-inputs.risk_free_rate * tau).exp()
        if inputs.right == black_scholes.OptionRight.CALL:
            intrinsic = inputs.spot - inputs.strike
            lower, upper = stock - strike, stock
        else:
            intrinsic = inputs.strike - inputs.spot
            lower, upper = strike - stock, strike
        return price.is_finite() and max(0, intrinsic, lower) <= price <= upper


class StyleAwarePricer:
    """Option pricer with automatic or explicit exercise style selection."""

    def __init__(
        self,
        *,
        settings: config.GreeksSettings | None = None,
        enabled: bool = True,
        allow_european_fallback: bool = False,
    ) -> None:
        """Configure the two exercise models.

        Args:
            settings: Numerical settings shared by both models.
            enabled: If false, use European exercise for every symbol.
            allow_european_fallback: Permit a warned European substitution
                only for an infeasible tree without a cash schedule.

        Raises:
            TypeError: The fallback flag is not a boolean.
        """
        if not isinstance(allow_european_fallback, bool):
            raise TypeError("allow_european_fallback must be a boolean")
        self._allow_european_fallback = allow_european_fallback
        self._precision = (settings or config.GreeksSettings()).mpmath_dps
        self._bsm = black_scholes.BlackScholesPricer(settings=settings)
        self._crr = crr_american.CrrAmericanPricer(settings=settings)
        self._enabled = enabled

    def price(
        self,
        *,
        symbol: str,
        inputs: black_scholes.PricingInputs,
        discrete_dividends: crr_american.DividendSchedule = (),
        vendor_exercise_style: str | None = None,
    ) -> StyleAwarePrice:
        """Price an option using the selected exercise style.

        With explicit permission, an infeasible tree may return a European
        value with a RuntimeWarning. This requires no cash payments and a
        European value at least as large as immediate exercise.

        Args:
            symbol: Underlying or OCC option symbol.
            inputs: Contract and pricing assumptions.
            discrete_dividends: Pairs of years to ex-date and cash per share.
                Requires American exercise and a zero continuous yield.
            vendor_exercise_style: Optional explicit exercise rule.

        Returns:
            Price, exercise style and actual pricing route.

        Raises:
            TypeError: A dividend time or amount is not Decimal.
            ValueError: Unsupported style or invalid dividend assumptions.
            LatticeDegeneracyError: No feasible tree or permitted fallback.
            LatticeConvergenceError: Tree prices failed an accuracy check.
        """
        style = _style(
            symbol, vendor_exercise_style, self._enabled, discrete_dividends
        )
        if style == ExerciseStyle.AMERICAN:
            try:
                result = self._crr.price(
                    inputs, discrete_dividends=discrete_dividends
                )
                return StyleAwarePrice(result.theo_price, style, True, result)
            except crr_american.LatticeDegeneracyError:
                if not self._allow_european_fallback or discrete_dividends:
                    raise
                price = self._bsm.price(inputs).theo_price
                if not _valid_substitute(inputs, price, self._precision):
                    raise
                warnings.warn(
                    "Degenerate lattice, returning a European price",
                    RuntimeWarning,
                    stacklevel=2,
                )
                return StyleAwarePrice(price, style, False, None)
        return StyleAwarePrice(
            self._bsm.price(inputs).theo_price, style, False, None
        )

    async def price_async(
        self,
        *,
        symbol: str,
        inputs: black_scholes.PricingInputs,
        discrete_dividends: crr_american.DividendSchedule = (),
        vendor_exercise_style: str | None = None,
    ) -> StyleAwarePrice:
        """Run the same pricing operation in a worker thread.

        Args:
            symbol: Underlying or OCC option symbol.
            inputs: Contract and pricing assumptions.
            discrete_dividends: Pairs of years to ex-date and cash per share.
                Requires American exercise and a zero continuous yield.
            vendor_exercise_style: Optional explicit exercise rule.

        Returns:
            Price and route from the synchronous pricing operation.

        Raises:
            TypeError: A dividend time or amount is not Decimal.
            ValueError: Invalid pricing assumptions or unsupported style.
            LatticeDegeneracyError: No feasible tree or permitted fallback.
            LatticeConvergenceError: Tree prices failed an accuracy check.
        """
        return await asyncio.to_thread(
            self.price,
            symbol=symbol,
            inputs=inputs,
            discrete_dividends=discrete_dividends,
            vendor_exercise_style=vendor_exercise_style,
        )


class StyleAwareIvSolver:
    """Implied volatility solver that uses one exercise model per search."""

    def __init__(
        self,
        *,
        settings: config.GreeksSettings | None = None,
        enabled: bool = True,
        allow_european_fallback: bool = False,
    ) -> None:
        """Configure the two exercise models.

        Args:
            settings: Numerical settings shared by both models.
            enabled: If false, use European exercise for every symbol.
            allow_european_fallback: Permit a warned European substitution
                only for an infeasible tree without a cash schedule.

        Raises:
            TypeError: The fallback flag is not a boolean.
        """
        if not isinstance(allow_european_fallback, bool):
            raise TypeError("allow_european_fallback must be a boolean")
        self._allow_european_fallback = allow_european_fallback
        self._precision = (settings or config.GreeksSettings()).mpmath_dps
        self._european = iv_solver.IVSolver(settings=settings)
        self._american = crr_iv_solver.CrrAmericanIvSolver(settings=settings)
        self._enabled = enabled

    def solve(
        self,
        *,
        symbol: str,
        spot: decimal.Decimal,
        strike: decimal.Decimal,
        time_to_expiry_years: decimal.Decimal,
        risk_free_rate: decimal.Decimal,
        market_price: decimal.Decimal,
        right: black_scholes.OptionRight,
        dividend_yield: decimal.Decimal = decimal.Decimal(0),
        discrete_dividends: crr_american.DividendSchedule = (),
        vendor_exercise_style: str | None = None,
    ) -> iv_solver.IVSolverResult | crr_iv_solver.CrrIvSolverResult:
        """Infer volatility for the selected exercise style.

        With explicit permission, an infeasible tree can trigger a warned
        restart using European prices. Cash payments, out-of-bounds quotes
        and convergence failures preclude a restart.

        Args:
            symbol: Underlying or OCC option symbol.
            spot: Underlying price.
            strike: Exercise price.
            time_to_expiry_years: Remaining life in years.
            risk_free_rate: Continuously compounded annual rate.
            market_price: Quoted premium per unit of the underlying.
            right: Call or put.
            dividend_yield: Continuous annual yield.
            discrete_dividends: Pairs of years to ex-date and cash per share.
                A nonempty schedule requires American exercise and overrides
                the continuous dividend yield.
            vendor_exercise_style: Optional explicit exercise rule.

        Returns:
            Annualized volatility as a fraction and convergence diagnostics
            for the model that matched the quote.

        Raises:
            TypeError: A numeric input is not Decimal.
            ValueError: Invalid inputs or unsupported style.
            CrrIvSolverError: Unresolved American root or lattice failure.
            IVSolverError: Unresolved European root.
        """
        style = _style(
            symbol, vendor_exercise_style, self._enabled, discrete_dividends
        )
        quote = dict(
            spot=spot,
            strike=strike,
            time_to_expiry_years=time_to_expiry_years,
            risk_free_rate=risk_free_rate,
            market_price=market_price,
            right=right,
            dividend_yield=dividend_yield,
        )
        if style == ExerciseStyle.AMERICAN:
            try:
                return self._american.solve(
                    discrete_dividends=discrete_dividends, **quote
                )
            except crr_iv_solver.CrrIvSolverError as exc:
                if (
                    not self._allow_european_fallback
                    or discrete_dividends
                    or not isinstance(
                        exc.__cause__, crr_american.LatticeDegeneracyError
                    )
                ):
                    raise
                inputs = black_scholes.PricingInputs(
                    spot,
                    strike,
                    time_to_expiry_years,
                    risk_free_rate,
                    decimal.Decimal(0),
                    right,
                    dividend_yield,
                )
                if not _valid_substitute(inputs, market_price, self._precision):
                    raise
                warnings.warn(
                    "Degenerate lattice, solving for European volatility",
                    RuntimeWarning,
                    stacklevel=2,
                )
        return self._european.solve(**quote)
