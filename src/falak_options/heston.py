# SPDX-License-Identifier: Apache-2.0
"""European Heston prices by Fourier inversion. Requires the vector extra."""

import cmath
import dataclasses
import decimal
import math

import numpy as np
from scipy import integrate

from falak_options import black_scholes
from falak_options import settings

_ZERO = decimal.Decimal(0)


@dataclasses.dataclass(frozen=True)
class HestonParameters:
    """Risk-neutral variance dynamics in annual units.

    Attributes:
        mean_reversion: Positive speed of reversion to long-run variance.
        long_run_variance: Nonnegative target variance, e.g. 0.04 for 20%
            long-run volatility.
        vol_of_vol: Nonnegative diffusion coefficient of square-root variance.
        correlation: Instantaneous return and variance shock correlation
            strictly between -1 and 1.

    Raises:
        TypeError: A parameter is not a Decimal.
        ValueError: A parameter is nonfinite or outside its domain.
    """

    mean_reversion: decimal.Decimal
    long_run_variance: decimal.Decimal
    vol_of_vol: decimal.Decimal
    correlation: decimal.Decimal

    def __post_init__(self) -> None:
        for field in dataclasses.fields(self):
            value = getattr(self, field.name)
            if not isinstance(value, decimal.Decimal):
                raise TypeError(f"{field.name} must be Decimal")
            if not value.is_finite():
                raise ValueError(f"{field.name} must be finite")
        if self.mean_reversion <= 0:
            raise ValueError("mean_reversion must be positive")
        if self.long_run_variance < 0 or self.vol_of_vol < 0:
            raise ValueError("long_run_variance and vol_of_vol must be >= 0")
        if not -1 < self.correlation < 1:
            raise ValueError("correlation must lie strictly between -1 and 1")


@dataclasses.dataclass(frozen=True)
class HestonResult:
    """European option price and numerical diagnostic per underlying unit.

    Attributes:
        theo_price: Estimated price in the same currency as spot.
        integration_error: QUADPACK's estimated absolute integration error in
            price units. This excludes roundoff and model error.
    """

    theo_price: decimal.Decimal
    integration_error: decimal.Decimal


def _average_variance(
    params: HestonParameters, variance: decimal.Decimal, years: decimal.Decimal
) -> decimal.Decimal:
    """Return the expected time-average variance under mean reversion."""
    decay = params.mean_reversion * years
    if decay < decimal.Decimal("1e-20"):
        # Avoid subtracting two nearly equal numbers at short maturities.
        weight = decay / 2 - decay * decay / 6
    else:
        weight = 1 - (1 - (-decay).exp()) / decay
    return variance * (1 - weight) + params.long_run_variance * weight


def _log_one_plus(value: complex) -> complex:
    # Small vol-of-vol makes the log term tiny before division by sigma².
    if abs(value) < 0.25:
        return complex(
            0.5 * math.log1p(2 * value.real + abs(value) ** 2),
            cmath.phase(1 + value),
        )
    return cmath.log(1 + value)


@dataclasses.dataclass(frozen=True)
class _Transform:
    """Normalized log-return transform along the Lewis contour."""

    kappa: float
    theta: float
    sigma: float
    rho: float
    variance: float
    years: float

    def __post_init__(self) -> None:
        if not (
            0 < self.kappa < math.inf
            and 0 <= self.theta < math.inf
            and 0 < self.sigma**2 < math.inf
            and abs(self.rho) < 1
            and 0 <= self.variance < math.inf
            and 0 < self.years < math.inf
        ):
            raise ArithmeticError("Heston inputs exceed numerical range")

    def __call__(self, frequency: float) -> complex:
        h = frequency**2 + 0.25
        b = self.kappa - self.sigma * self.rho * complex(0.5, frequency)
        sigma_sq = self.sigma**2
        d = cmath.sqrt(b * b + sigma_sq * h)
        # Rationalize (b - d) / sigma² where cancellation is possible.
        root = -h / (b + d) if b.real >= 0 else (b - d) / sigma_sq
        decay = complex(-np.expm1(-d * self.years))
        shift = sigma_sq * root * decay / (2 * d)
        loading = -h * decay / (2 * d * (1 + shift))
        offset = (
            self.kappa
            * self.theta
            * (root * self.years - 2 * _log_one_plus(shift) / sigma_sq)
        )
        return cmath.exp(offset + self.variance * loading)


def _correction(
    transform: _Transform,
    width: float,
    log_moneyness: float,
) -> tuple[float, float]:
    """Integrate the transform difference with a Gaussian control variate."""

    def difference(x: float) -> complex:
        # Rescale the frequency range so short expiries remain resolvable.
        u = x / width
        h = u**2 + 0.25
        normal = math.exp(-0.5 * h * width**2)
        return (normal - transform(u)) / (width * h)

    frequency = log_moneyness / width

    def integrand(x: float) -> float:
        return (cmath.exp(1j * x * frequency) * difference(x)).real

    options = {"epsabs": 1e-11, "epsrel": 1e-10, "limit": 512, "full_output": 1}

    def checked(result: tuple) -> tuple[float, float]:
        if len(result) != 3:
            raise ArithmeticError(f"Heston integration failed: {result[3]}")
        value, error, _ = result
        if not math.isfinite(value) or not math.isfinite(error):
            raise ArithmeticError("Nonfinite Heston integral")
        return value, error

    if abs(frequency) <= 6:
        result = integrate.quad(integrand, 0, math.inf, **options)
        try:
            return checked(result)
        except ArithmeticError:
            # Slow decay can exhaust the subdivision budget even at modest
            # strikes. Retry by cycles unless the period is too long.
            if abs(frequency) < 0.1:
                raise
    # Integrate each oscillatory component separately by cycles.
    cosine, error_c = checked(
        integrate.quad(
            lambda x: difference(x).real,
            0,
            math.inf,
            weight="cos",
            wvar=frequency,
            **options,
        )
    )
    sine, error_s = checked(
        integrate.quad(
            lambda x: difference(x).imag,
            0,
            math.inf,
            weight="sin",
            wvar=frequency,
            **options,
        )
    )
    return cosine - sine, error_c + error_s


class HestonPricer:
    """Price European calls and puts with square-root stochastic variance."""

    def __init__(self, parameters: HestonParameters) -> None:
        """Configure the pricer with risk-neutral Heston parameters."""
        if not isinstance(parameters, HestonParameters):
            raise TypeError("parameters must be HestonParameters")
        self._parameters = parameters
        self._baseline = black_scholes.BlackScholesPricer(
            settings=settings.GreeksSettings(
                min_time_to_expiry_years=_ZERO, min_volatility=_ZERO
            )
        )

    def price(self, inputs: black_scholes.PricingInputs) -> HestonResult:
        """Calculate a European price under continuous dividend yield.

        Args:
            inputs: Contract terms. Volatility is the initial instantaneous
                volatility. Its square is the initial variance.

        Returns:
            Price and integration error estimate. The Fourier step uses
            double precision even though the API accepts Decimal values.

        Raises:
            ArithmeticError: Numerical range, integration or price bounds fail.
        """
        params = self._parameters
        years = inputs.time_to_expiry_years
        with decimal.localcontext(prec=48):
            variance = inputs.volatility**2
            average = _average_variance(params, variance, years)
            baseline = self._baseline.price(
                dataclasses.replace(inputs, volatility=average.sqrt())
            ).theo_price
            if not years or not params.vol_of_vol or not average:
                return HestonResult(baseline, _ZERO)

            spot = inputs.spot * (-inputs.dividend_yield * years).exp()
            strike = inputs.strike * (-inputs.risk_free_rate * years).exp()
            transform = _Transform(
                float(params.mean_reversion),
                float(params.long_run_variance),
                float(params.vol_of_vol),
                float(params.correlation),
                float(variance),
                float(years),
            )
            width = float((average * years).sqrt())
            moneyness = float((spot / strike).ln())
            if not (0 < width < math.inf and math.isfinite(moneyness)):
                raise ArithmeticError("Heston inputs exceed numerical range")
            value, error = _correction(transform, width, moneyness)
            factor = (spot * strike).sqrt() / decimal.Decimal(str(math.pi))
            price = baseline + factor * decimal.Decimal(str(value))
            estimate = factor * decimal.Decimal(str(error))
            if inputs.right == black_scholes.OptionRight.PUT:
                spot, strike = strike, spot
            lower = max(_ZERO, spot - strike)
            tolerance = factor * decimal.Decimal("1e-10")
            if not lower - tolerance <= price <= spot + tolerance:
                raise ArithmeticError("Heston price violates European bounds")
            return HestonResult(min(spot, max(lower, price)), estimate)
