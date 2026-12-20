# SPDX-License-Identifier: Apache-2.0
"""Shared bracketed root search for scalar implied volatility."""

from collections import abc
import dataclasses
import decimal

from falak_options import black_scholes


@dataclasses.dataclass(frozen=True)
class Point:
    """A single evaluation of the pricing model.

    Attributes:
        sigma: Trial annualized volatility as a fraction.
        error: Model price minus the quoted price per underlying unit.
        vega: Price derivative with respect to sigma, if available.
    """

    sigma: decimal.Decimal
    error: decimal.Decimal
    vega: decimal.Decimal | None = None


@dataclasses.dataclass(frozen=True)
class Result:
    """An implied volatility estimate and its convergence diagnostics.

    Attributes:
        implied_volatility: Annualized volatility as a fraction.
        method: Algorithm that produced the final estimate.
        iterations: Total iterations, including any preliminary search.
        residual: Absolute difference between model and market prices.
        converged: Whether the estimate met the stopping criteria.
    """

    implied_volatility: decimal.Decimal
    method: str
    iterations: int
    residual: decimal.Decimal
    converged: bool


class SolverError(RuntimeError):
    """An unsuccessful search for implied volatility.

    Attributes:
        last_volatility: Best available estimate or the lower search bound.
        last_residual: Absolute price error, or infinity for an invalid tree.
        iterations: Total number of iterations attempted.
    """

    def __init__(
        self,
        message: str,
        *,
        last_volatility: decimal.Decimal,
        last_residual: decimal.Decimal,
        iterations: int,
    ) -> None:
        """Record the last iterate for diagnosing a failed solver run.

        Args:
            message: Description of the failure.
            last_volatility: Best available volatility estimate.
            last_residual: Absolute price error or infinity.
            iterations: Number of iterations attempted.
        """
        super().__init__(message)
        self.last_volatility = last_volatility
        self.last_residual = last_residual
        self.iterations = iterations


def validate_quote(
    inputs: black_scholes.PricingInputs,
    price: decimal.Decimal,
    min_time: decimal.Decimal,
) -> None:
    """Validate a quoted price against simple call and put bounds.

    Args:
        inputs: Contract and trial volatility.
        price: Quoted option premium.
        min_time: Expiration cutoff in years for this model.

    Raises:
        TypeError: The quote is not a Decimal.
        ValueError: The quote is invalid or the option is at the expiry cutoff.
    """
    if not isinstance(price, decimal.Decimal):
        raise TypeError("market_price must be Decimal")
    if not price.is_finite() or price < 0:
        raise ValueError("market_price must be finite and >= 0")
    if inputs.time_to_expiry_years <= min_time:
        raise ValueError("Cannot infer volatility at expiration")
    if inputs.right == black_scholes.OptionRight.CALL:
        base, rate = inputs.spot, inputs.dividend_yield
    else:
        base, rate = inputs.strike, inputs.risk_free_rate
    # The largest discounted bound can occur now or at expiration.
    if rate < 0:
        base *= (-rate * inputs.time_to_expiry_years).exp()
    if price > base:
        raise ValueError(f"market_price {price} exceeds upper bound")


def _proposal(
    a: Point, b: Point, c: Point, d: Point, bisected: bool, tol: decimal.Decimal
) -> tuple[decimal.Decimal, bool]:
    # Inverse quadratic interpolation needs three distinct errors.
    # Use a secant step if the previous endpoint repeats one of them.
    fa, fb, fc = a.error, b.error, c.error
    if fa != fc and fb != fc:
        trial = (
            a.sigma * fb * fc / ((fa - fb) * (fa - fc))
            + b.sigma * fa * fc / ((fb - fa) * (fb - fc))
            + c.sigma * fa * fb / ((fc - fa) * (fc - fb))
        )
    else:
        trial = b.sigma - fb * (b.sigma - a.sigma) / (fb - fa)
    bound = (3 * a.sigma + b.sigma) / 4
    step = abs(b.sigma - c.sigma) if bisected else abs(c.sigma - d.sigma)
    if (
        not min(bound, b.sigma) <= trial <= max(bound, b.sigma)
        or abs(trial - b.sigma) >= step / 2
        or step < tol
    ):
        return (a.sigma + b.sigma) / 2, True
    return trial, False


@dataclasses.dataclass(frozen=True)
class Brent:
    """Stopping criteria for a bracketed volatility search.

    Attributes:
        price_tol: Maximum absolute price error per underlying unit.
        sigma_tol: Maximum bracket width when the price error is nonzero
            and vega is unavailable or too small.
        max_iterations: Maximum number of steps after testing both bounds.
        min_vega: Vega must exceed this value to accept a nonzero error
            within price tolerance while the bracket is still wide.
    """

    price_tol: decimal.Decimal
    sigma_tol: decimal.Decimal
    max_iterations: int
    min_vega: decimal.Decimal = decimal.Decimal(0)

    def search(
        self,
        objective: abc.Callable[[decimal.Decimal], Point],
        low: decimal.Decimal,
        high: decimal.Decimal,
    ) -> tuple[Point, int, bool]:
        """Find a volatility where the model price matches the quote.

        Args:
            objective: Function returning a Point for a trial volatility.
            low: Lower bound on volatility.
            high: Upper bound on volatility.

        Returns:
            The endpoint with the smaller absolute error, the iteration
            count and a convergence flag. If both errors are positive or
            both are negative, the search returns zero iterations and False.
        """
        a, b = objective(low), objective(high)
        if abs(a.error) < abs(b.error):
            a, b = b, a
        if a.error * b.error > 0:
            return b, 0, False
        c = d = a
        bisected = True
        for iteration in range(self.max_iterations + 1):
            if abs(b.error) <= self.price_tol:
                if (
                    b.error == 0
                    or (b.vega is not None and b.vega > self.min_vega)
                    or abs(b.sigma - a.sigma) <= self.sigma_tol
                ):
                    return b, iteration, True
                # A small residual on a flat curve barely constrains sigma.
                trial, bisected = (a.sigma + b.sigma) / 2, True
            else:
                trial, bisected = _proposal(
                    a, b, c, d, bisected, self.sigma_tol
                )
            if iteration == self.max_iterations:
                break
            point = objective(trial)
            d, c = c, b
            if a.error * point.error < 0:
                b = point
            else:
                a = point
            if abs(a.error) < abs(b.error):
                a, b = b, a
        return b, self.max_iterations, False
