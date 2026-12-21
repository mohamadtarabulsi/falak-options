# SPDX-License-Identifier: Apache-2.0
"""European implied volatility by safeguarded Halley and Brent iteration."""

import dataclasses
import decimal

from falak_options import _roots
from falak_options import black_scholes
from falak_options import settings as config


def _check_european_bounds(
    inputs: black_scholes.PricingInputs,
    price: decimal.Decimal,
) -> None:
    """Reject limiting prices before a flat vega can mimic convergence."""
    # Match the pricer's final rounding. A one-ulp discrepancy can make
    # its deterministic price look like a valid premium at the IV floor.
    with decimal.localcontext() as context:
        context.prec += black_scholes.PRICE_GUARD_DIGITS
        time = inputs.time_to_expiry_years
        stock = inputs.spot * (-inputs.dividend_yield * time).exp()
        cash = inputs.strike * (-inputs.risk_free_rate * time).exp()
        if inputs.right == black_scholes.OptionRight.CALL:
            lower, upper = max(decimal.Decimal(0), stock - cash), stock
        else:
            lower, upper = max(decimal.Decimal(0), cash - stock), cash
    lower, upper = +lower, +upper
    if not lower < price < upper:
        raise ValueError(
            f"market_price must be strictly between European bounds "
            f"{lower} and {upper}"
        )


class IVSolverResult(_roots.Result):
    """European volatility and diagnostics for all attempted stages.

    Attributes:
        implied_volatility: Annualized volatility as a fraction.
        method: "halley" for the initial search or "brent" for the fallback.
        iterations: Total steps across both stages.
        residual: Absolute difference between the European price and quote.
        converged: Whether the estimate met the stopping criteria.
    """


class IVSolverError(_roots.SolverError):
    """The European price failed to match the quote in the search range."""


class IVSolver:
    """European implied volatility solver using analytic derivatives.

    Halley steps use both vega and vomma. If the proposed volatility leaves
    the search interval or vega becomes too small, Brent's method takes over.
    A small price error alone is insufficient on a flat curve. The estimated
    volatility correction or the remaining bracket must also be at most
    1e-10 in annualized volatility.
    """

    _VEGA_COLLAPSE_EPSILON = decimal.Decimal("1e-12")
    _MIN_VEGA_ACCEPT = decimal.Decimal("1e-6")
    _BRACKET_SIGMA_TOL = decimal.Decimal("1e-10")

    def __init__(
        self,
        *,
        pricer: black_scholes.BlackScholesPricer | None = None,
        settings: config.GreeksSettings | None = None,
    ) -> None:
        """Configure the volatility search.

        Args:
            pricer: Optional pricing model for evaluating trial values.
            settings: Search limits and precision for the default pricer.
        """
        self._settings = settings or config.GreeksSettings()
        self._pricer = pricer or black_scholes.BlackScholesPricer(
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
        initial_volatility: decimal.Decimal | None = None,
    ) -> IVSolverResult:
        """Infer annualized volatility for a European option.

        Args:
            spot: Underlying price.
            strike: Exercise price.
            time_to_expiry_years: Remaining life in years.
            risk_free_rate: Continuously compounded annual rate.
            market_price: Quoted premium per underlying unit.
            right: Call or put.
            dividend_yield: Continuous annual dividend yield.
            initial_volatility: Annualized fraction for the first Halley
                step, clipped to the search interval.

        Returns:
            Annualized volatility as a fraction, final method, total
            iterations and absolute price error.

        Raises:
            TypeError: A number is not Decimal.
            ValueError: Inputs violate option price or contract bounds.
            IVSolverError: No root could be resolved inside the bracket.
        """
        controls = self._settings
        sigma = controls.newton_initial_volatility
        if initial_volatility is not None:
            if not isinstance(initial_volatility, decimal.Decimal):
                raise TypeError("initial_volatility must be Decimal")
            if not initial_volatility.is_finite():
                raise ValueError("initial_volatility must be finite")
            sigma = initial_volatility
        inputs = black_scholes.PricingInputs(
            spot,
            strike,
            time_to_expiry_years,
            risk_free_rate,
            max(
                controls.bisection_vol_low,
                min(sigma, controls.bisection_vol_high),
            ),
            right,
            dividend_yield,
        )
        with decimal.localcontext() as context:
            context.prec = controls.mpmath_dps
            _roots.validate_quote(
                inputs, market_price, self._settings.min_time_to_expiry_years
            )
            _check_european_bounds(inputs, market_price)
            attempt = self._newton(inputs, market_price)
            if attempt.converged:
                return attempt
            return self._brent(inputs, market_price, attempt.iterations)

    def _step(
        self,
        error: decimal.Decimal,
        vega: decimal.Decimal,
        vomma: decimal.Decimal,
    ) -> decimal.Decimal:
        # Fall back to Newton if curvature makes the update unstable.
        denominator = 2 * vega**2 - error * vomma
        if denominator < vega**2:
            return error / vega
        return 2 * error * vega / denominator

    def _newton(
        self, inputs: black_scholes.PricingInputs, market_price: decimal.Decimal
    ) -> IVSolverResult:
        controls = self._settings
        sigma = inputs.volatility
        for iteration in range(1, controls.newton_max_iterations + 1):
            price, vega, vomma = self._pricer.price_vega_vomma(
                dataclasses.replace(inputs, volatility=sigma)
            )
            error = price - market_price
            if (sigma == controls.bisection_vol_low and error > 0) or (
                sigma == controls.bisection_vol_high and error < 0
            ):
                break
            # Near a price limit, an absolute tolerance can exceed the
            # entire time value. Bound the Newton correction |error / vega|.
            if abs(error) <= min(
                controls.newton_tolerance, vega * self._BRACKET_SIGMA_TOL
            ):
                if vega > self._MIN_VEGA_ACCEPT:
                    return IVSolverResult(
                        sigma, "halley", iteration, abs(error), True
                    )
                break
            if vega < self._VEGA_COLLAPSE_EPSILON:
                break
            candidate = sigma - self._step(error, vega, vomma)
            if (
                not controls.bisection_vol_low
                <= candidate
                <= controls.bisection_vol_high
            ):
                break
            sigma = candidate
        return IVSolverResult(sigma, "halley", iteration, abs(error), False)

    def _brent(
        self,
        inputs: black_scholes.PricingInputs,
        market_price: decimal.Decimal,
        iterations: int,
    ) -> IVSolverResult:
        def objective(sigma: decimal.Decimal) -> _roots.Point:
            """Evaluate the European pricing error.

            Args:
                sigma: Trial annualized volatility.

            Returns:
                Trial volatility, model price minus market price and vega.
            """
            price, vega, _ = self._pricer.price_vega_vomma(
                dataclasses.replace(inputs, volatility=sigma)
            )
            return _roots.Point(sigma, price - market_price, vega)

        controls = self._settings
        search = _roots.Brent(
            controls.bisection_tolerance,
            self._BRACKET_SIGMA_TOL,
            controls.bisection_max_iterations,
            # Accept a wide bracket only if even the largest permitted
            # residual implies a sufficiently small Newton correction.
            max(
                self._MIN_VEGA_ACCEPT,
                controls.bisection_tolerance / self._BRACKET_SIGMA_TOL,
            ),
        )
        best, count, converged = search.search(
            objective, controls.bisection_vol_low, controls.bisection_vol_high
        )
        if converged:
            return IVSolverResult(
                best.sigma, "brent", iterations + count, abs(best.error), True
            )
        raise IVSolverError(
            "IV solver failed to converge",
            last_volatility=best.sigma,
            last_residual=abs(best.error),
            iterations=iterations + count,
        )
