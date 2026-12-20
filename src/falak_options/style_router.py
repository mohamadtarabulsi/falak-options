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


class StyleAwarePricer:
    """Option pricer with automatic or explicit exercise style selection."""

    def __init__(
        self,
        *,
        settings: config.GreeksSettings | None = None,
        enabled: bool = True,
    ) -> None:
        """Configure the two exercise models.

        Args:
            settings: Numerical settings shared by both models.
            enabled: If false, use European exercise for every symbol.
        """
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

        If tree probabilities are invalid and no cash payments are scheduled,
        emit a RuntimeWarning and return the European value.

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
            LatticeDegeneracyError: Cash dividends preclude European fallback.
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
                if discrete_dividends:
                    raise
                warnings.warn(
                    "Degenerate lattice, returning a European price",
                    RuntimeWarning,
                    stacklevel=2,
                )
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
            LatticeDegeneracyError: Cash dividends preclude European fallback.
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
    ) -> None:
        """Configure the two exercise models.

        Args:
            settings: Numerical settings shared by both models.
            enabled: If false, use European exercise for every symbol.
        """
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

        If the tree is infeasible and there are no cash payments, emit a
        RuntimeWarning and restart the full search with European prices.
        A failed price match alone does not trigger a restart.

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
            CrrIvSolverError: Unresolved American root or infeasible lattice
                with a cash schedule.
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
                if discrete_dividends or not isinstance(
                    exc.__cause__, crr_american.LatticeDegeneracyError
                ):
                    raise
                warnings.warn(
                    "Degenerate lattice, solving for European volatility",
                    RuntimeWarning,
                    stacklevel=2,
                )
        return self._european.solve(**quote)
