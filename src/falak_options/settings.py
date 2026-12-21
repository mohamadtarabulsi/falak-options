# SPDX-License-Identifier: Apache-2.0
"""Numerical precision, convergence criteria and lattice size."""

import dataclasses
import decimal


@dataclasses.dataclass(frozen=True)
class GreeksSettings:
    """Immutable controls for scalar pricing and implied volatility.

    Price tolerances are absolute errors per unit of the underlying.
    Volatilities are annualized fractions.

    Attributes:
        newton_max_iterations: Maximum European Halley or Newton steps.
        newton_tolerance: Price tolerance for these steps.
        newton_initial_volatility: Starting value for the European search.
        bisection_vol_low: Lower bound for both searches. The American
            solver raises it if necessary to keep tree probabilities valid.
        bisection_vol_high: Upper bound for both searches.
        bisection_max_iterations: Maximum Brent steps for either model.
        bisection_tolerance: European price tolerance for Brent's method.
        mpmath_dps: Working decimal digits for prices and normal probabilities.
        crr_steps: Initial number of binomial steps.
        crr_max_steps: Upper limit on binomial steps.
        crr_iv_xtol: Maximum American volatility bracket width for a
            nonzero price error within tolerance.
        crr_iv_price_tol: American price tolerance.
        min_time_to_expiry_years: Expiry cutoff for pricing and inversion.
        min_volatility: At or below this value, pricing is deterministic.
        crr_price_tolerance: Maximum absolute change in both American and
            European values between successive tree depths, per underlying
            unit. None requests only a valid tree, without a comparison.

    Raises:
        ValueError: A limit is invalid, the volatility interval is empty
            or working precision is below 15 digits.
    """

    newton_max_iterations: int = 50
    newton_tolerance: decimal.Decimal = decimal.Decimal("1e-8")
    newton_initial_volatility: decimal.Decimal = decimal.Decimal("0.30")
    bisection_vol_low: decimal.Decimal = decimal.Decimal("0.0001")
    bisection_vol_high: decimal.Decimal = decimal.Decimal("5.0")
    bisection_max_iterations: int = 200
    bisection_tolerance: decimal.Decimal = decimal.Decimal("1e-8")
    mpmath_dps: int = 30
    crr_steps: int = 128
    crr_max_steps: int = 2000
    crr_iv_xtol: decimal.Decimal = decimal.Decimal("1e-6")
    crr_iv_price_tol: decimal.Decimal = decimal.Decimal("1e-4")
    min_time_to_expiry_years: decimal.Decimal = decimal.Decimal("1e-12")
    min_volatility: decimal.Decimal = decimal.Decimal("1e-8")
    crr_price_tolerance: decimal.Decimal | None = None

    def __post_init__(self) -> None:
        for field in dataclasses.fields(self):
            value = getattr(self, field.name)
            if field.name == "crr_price_tolerance" and value is None:
                continue
            if field.type is int:
                if (
                    isinstance(value, bool)
                    or not isinstance(value, int)
                    or value <= 0
                ):
                    raise ValueError(f"{field.name} must be a positive integer")
                continue
            if not isinstance(value, decimal.Decimal):
                try:
                    value = decimal.Decimal(str(value))
                except decimal.InvalidOperation as exc:
                    raise ValueError(f"{field.name} must be numeric") from exc
                object.__setattr__(self, field.name, value)
            if not value.is_finite() or value < 0:
                raise ValueError(f"{field.name} must be finite and nonnegative")
        if self.crr_price_tolerance == 0:
            raise ValueError("crr_price_tolerance must be positive")
        if self.bisection_vol_high <= self.bisection_vol_low:
            raise ValueError("bisection_vol_high must be > bisection_vol_low")
        if self.mpmath_dps < 15:
            raise ValueError("mpmath_dps must be >= 15")
