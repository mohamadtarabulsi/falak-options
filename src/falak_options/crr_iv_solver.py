# SPDX-License-Identifier: Apache-2.0
"""American implied volatility using only Cox-Ross-Rubinstein prices."""

import dataclasses
import decimal

from falak_options import _roots
from falak_options import black_scholes
from falak_options import crr_american
from falak_options import settings as config


class CrrIvSolverResult(_roots.Result):
    """Volatility and diagnostics from the American price inversion.

    Attributes:
        implied_volatility: Annualized volatility as a fraction.
        method: "brentq" for the bracketed American search.
        iterations: Search steps, excluding the initial endpoint checks.
        residual: Absolute difference between the American price and quote.
        converged: Whether the estimate met the stopping criteria.
    """


class CrrIvSolverError(_roots.SolverError):
    """Unresolved root or infeasible lattice in the volatility bracket."""


class CrrAmericanIvSolver:
    """American implied volatility solver using a bracketed Decimal search."""

    def __init__(
        self,
        *,
        pricer: crr_american.CrrAmericanPricer | None = None,
        settings: config.GreeksSettings | None = None,
    ) -> None:
        """Configure the volatility search.

        Args:
            pricer: Optional American model. Its tree depth should match
                the settings used to compute the lower volatility bound.
            settings: Search limits, precision and default tree depth.
        """
        self._settings = settings or config.GreeksSettings()
        self._pricer = pricer or crr_american.CrrAmericanPricer(
            settings=self._settings
        )

    def solve(
        self,
        *,
        spot: decimal.Decimal,
        strike: decimal.Decimal,
        time_to_expiry_years: decimal.Decimal,
        risk_free_rate: decimal.Decimal,
        market_price: decimal.Decimal,
        right: black_scholes.OptionRight,
        dividend_yield: decimal.Decimal = decimal.Decimal(0),
        discrete_dividends: crr_american.DividendSchedule = (),
    ) -> CrrIvSolverResult:
        """Infer annualized volatility for an American option.

        Args:
            spot: Underlying price.
            strike: Exercise price.
            time_to_expiry_years: Remaining life in years.
            risk_free_rate: Continuously compounded annual rate.
            market_price: Quoted premium per underlying unit.
            right: Call or put.
            dividend_yield: Continuous annual yield without a cash schedule.
            discrete_dividends: Pairs of years to ex-date and cash per share.
                A nonempty schedule overrides the continuous yield.

        Returns:
            Annualized volatility as a fraction, method, iteration count and
            absolute price error. A match at the lower bound can occur when
            immediate exercise makes the price insensitive to volatility.

        Raises:
            TypeError: A number is not Decimal.
            ValueError: Invalid quote or contract.
            CrrIvSolverError: No feasible lattice or root in the bracket.
        """
        inputs = black_scholes.PricingInputs(
            spot,
            strike,
            time_to_expiry_years,
            risk_free_rate,
            self._settings.bisection_vol_low,
            right,
            dividend_yield,
        )
        if discrete_dividends:
            inputs = dataclasses.replace(
                inputs, dividend_yield=decimal.Decimal(0)
            )
        with decimal.localcontext() as context:
            context.prec = self._settings.mpmath_dps
            _roots.validate_quote(
                inputs, market_price, self._settings.min_time_to_expiry_years
            )
            return self._search(inputs, market_price, discrete_dividends)

    def _search(
        self,
        inputs: black_scholes.PricingInputs,
        price: decimal.Decimal,
        dividends: crr_american.DividendSchedule,
    ) -> CrrIvSolverResult:
        best, count, converged = self._find_root(inputs, price, dividends)
        if not converged:
            raise CrrIvSolverError(
                "No American root in bracket",
                last_volatility=best.sigma,
                last_residual=abs(best.error),
                iterations=count,
            )
        return CrrIvSolverResult(
            best.sigma, "brentq", count, abs(best.error), True
        )

    def _find_root(
        self,
        inputs: black_scholes.PricingInputs,
        price: decimal.Decimal,
        dividends: crr_american.DividendSchedule,
    ) -> tuple[_roots.Point, int, bool]:
        def objective(sigma: decimal.Decimal) -> _roots.Point:
            """Evaluate the American pricing error.

            Args:
                sigma: Trial annualized volatility.

            Returns:
                Trial volatility, model price minus market price.
            """
            value = self._pricer.price(
                dataclasses.replace(inputs, volatility=sigma),
                discrete_dividends=dividends,
            )
            return _roots.Point(sigma, value.theo_price - price)

        controls = self._settings
        low = self._minimum_volatility(inputs)
        high = controls.bisection_vol_high
        search = _roots.Brent(
            controls.crr_iv_price_tol,
            controls.crr_iv_xtol,
            controls.bisection_max_iterations,
        )
        try:
            if low >= high:
                raise crr_american.LatticeDegeneracyError(
                    "No admissible lattice within the volatility bounds"
                )
            return search.search(objective, low, high)
        except crr_american.LatticeDegeneracyError as exc:
            raise CrrIvSolverError(
                "Degenerate American lattice",
                last_volatility=low,
                last_residual=decimal.Decimal("Infinity"),
                iterations=0,
            ) from exc

    def _minimum_volatility(
        self, inputs: black_scholes.PricingInputs
    ) -> decimal.Decimal:
        controls = self._settings
        # Risk-neutral up probability requires |r - q| sqrt(dt) <= sigma.
        # Shift the low endpoint slightly inwards to avoid rounding at p=0,1.
        steps = min(controls.crr_steps, controls.crr_max_steps)
        dt = inputs.time_to_expiry_years / steps
        edge = abs(inputs.risk_free_rate - inputs.dividend_yield) * dt.sqrt()
        return max(inputs.volatility, edge + decimal.Decimal("1e-12"))
