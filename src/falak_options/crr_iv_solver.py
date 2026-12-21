# SPDX-License-Identifier: Apache-2.0
"""American implied volatility using only Cox-Ross-Rubinstein prices."""

import dataclasses
import decimal
import functools

from falak_options import _dividends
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
            pricer: Optional American model and default search settings.
            settings: Search limits, precision and tree controls.

        Raises:
            ValueError: Explicit pricing controls conflict with the model.
        """
        if pricer is not None:
            settings = settings or pricer.settings
            for field in (
                "crr_steps",
                "crr_max_steps",
                "crr_price_tolerance",
                "mpmath_dps",
                "min_volatility",
                "min_time_to_expiry_years",
            ):
                if getattr(pricer.settings, field) != getattr(settings, field):
                    raise ValueError(
                        f"American pricer and IV disagree on {field}"
                    )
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
                Use zero continuous yield with a cash schedule.

        Returns:
            Annualized volatility as a fraction, method, iteration count and
            absolute price error. Trial prices use the same refinement and
            convergence settings as direct American pricing.

        Raises:
            TypeError: A number is not Decimal.
            ValueError: Invalid contract, quote outside the price bounds,
                or volatility unidentified at a boundary.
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
        with decimal.localcontext() as context:
            context.prec = self._settings.mpmath_dps
            _roots.validate_quote(
                inputs, market_price, self._settings.min_time_to_expiry_years
            )
            difference = spot - strike
            if right == black_scholes.OptionRight.PUT:
                difference = -difference
            if market_price < difference:
                raise ValueError("American quote below intrinsic value")
            if market_price == max(0, difference):
                raise ValueError("IV is unidentified at intrinsic value")
            dividends = _dividends.validated(inputs, discrete_dividends)
            self._validate_boundaries(inputs, market_price, dividends)
            return self._search(inputs, market_price, dividends)

    def _validate_boundaries(
        self,
        inputs: black_scholes.PricingInputs,
        price: decimal.Decimal,
        dividends: crr_american.DividendSchedule,
    ) -> None:
        """Reject limiting prices even if a finite tree can reproduce them."""
        if inputs.right == black_scholes.OptionRight.CALL:
            base, rate = inputs.spot, inputs.dividend_yield
        else:
            base, rate = inputs.strike, inputs.risk_free_rate
        upper = base * max(1, (-rate * inputs.time_to_expiry_years).exp())
        if price >= upper:
            raise ValueError("IV is unidentified at the upper bound")
        deterministic = self._pricer.price(
            dataclasses.replace(inputs, volatility=decimal.Decimal(0)),
            discrete_dividends=dividends,
        ).theo_price
        # A cash drop capped at the stock value can make a put nonconvex.
        # Its deterministic price need not be a lower bound.
        if price == deterministic or (
            price < deterministic
            and (
                not dividends or inputs.right == black_scholes.OptionRight.CALL
            )
        ):
            raise ValueError("Quote at or below the zero-volatility bound")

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
        @functools.cache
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
        steps = min(controls.crr_steps, controls.crr_max_steps)
        low = self._minimum_volatility(inputs, steps, dividends)
        high = controls.bisection_vol_high
        if controls.min_volatility >= high:
            raise CrrIvSolverError(
                "Volatility bracket contains only deterministic prices",
                last_volatility=high,
                last_residual=decimal.Decimal("Infinity"),
                iterations=0,
            )
        search = _roots.Brent(
            controls.crr_iv_price_tol,
            controls.crr_iv_xtol,
            controls.bisection_max_iterations,
        )
        try:
            # A modest trial can avoid thousands of extra cash nodes at
            # the lower endpoint. Keep the exact endpoints for tolerance
            # checks, where even an optional trial could fail to converge.
            probe = decimal.Decimal(".01")
            if (
                dividends
                and controls.crr_price_tolerance is None
                and low < probe < high
                and objective(probe).error <= 0
            ):
                low = probe
            # Most quotes already bracket at the initial depth. Only pay
            # for finer low-volatility trials if this endpoint is too high.
            while steps < controls.crr_max_steps:
                if low < high and objective(low).error <= 0:
                    break
                steps = min(steps * 2, controls.crr_max_steps)
                low = self._minimum_volatility(inputs, steps, dividends)
            if low >= high:
                raise crr_american.LatticeDegeneracyError(
                    "No admissible lattice within the volatility bounds"
                )
            return search.search(objective, low, high)
        except (
            crr_american.LatticeDegeneracyError,
            crr_american.LatticeConvergenceError,
        ) as exc:
            raise CrrIvSolverError(
                f"American lattice failed: {exc}",
                last_volatility=low,
                last_residual=decimal.Decimal("Infinity"),
                iterations=0,
            ) from exc

    def _minimum_volatility(
        self,
        inputs: black_scholes.PricingInputs,
        steps: int,
        dividends: crr_american.DividendSchedule,
    ) -> decimal.Decimal:
        # Risk-neutral up probability requires |r - q| sqrt(dt) < sigma.
        # Shift the low endpoint slightly inwards to avoid rounding at p=0,1.
        dt = inputs.time_to_expiry_years / steps
        edge = abs(inputs.risk_free_rate - inputs.dividend_yield) * dt.sqrt()
        if dividends:
            # Cash intervals shrink with depth, so reserve enough space
            # for the finest possible convergence check.
            if self._settings.crr_price_tolerance is not None:
                steps = self._settings.crr_max_steps
                dt = inputs.time_to_expiry_years / steps
            drops = _dividends.by_step(dividends, dt, steps)
            width = _dividends.log_drop(inputs.spot, drops, steps)
            edge = max(edge, width / (2 * _dividends.MAX_PADDING * dt.sqrt()))
        return max(
            inputs.volatility,
            self._settings.min_volatility.next_plus(),
            edge + decimal.Decimal("1e-12"),
        )
