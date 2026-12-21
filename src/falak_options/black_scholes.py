# SPDX-License-Identifier: Apache-2.0
"""Black-Scholes-Merton prices and analytical sensitivities."""

import dataclasses
import datetime
import decimal
import enum
import typing

import mpmath

from falak_options import datetime_coerce
from falak_options import settings as config

_ZERO = decimal.Decimal(0)
# The two terms of an at-the-money price can agree to 14 places just
# above the default time and volatility cutoffs (sigma * sqrt(T) = 1e-14).
PRICE_GUARD_DIGITS = 16


class OptionRight(enum.StrEnum):
    """The right to buy (C) or sell (P)."""

    CALL = "C"
    PUT = "P"


@dataclasses.dataclass(frozen=True)
class PricingInputs:
    """European or American option terms.

    Supply all numeric inputs as finite Decimal values. Use annual rates
    and volatility expressed as fractions, so 20% is Decimal("0.20").

    Attributes:
        spot: Positive price per unit of the underlying.
        strike: Positive exercise price in the same currency as spot.
        time_to_expiry_years: Nonnegative remaining life in years.
        risk_free_rate: Continuously compounded risk-free rate.
        volatility: Nonnegative annualized standard deviation of log returns.
        right: Call or put.
        dividend_yield: Continuous dividend yield.
        event_time: Optional aware timestamp, normalized to UTC. It does
            not determine the remaining life of the option.

    Raises:
        TypeError: A numeric input is not Decimal or a timestamp has the
            wrong type.
        ValueError: A contract term is invalid or the timestamp is naive.
    """

    spot: decimal.Decimal
    strike: decimal.Decimal
    time_to_expiry_years: decimal.Decimal
    risk_free_rate: decimal.Decimal
    volatility: decimal.Decimal
    right: OptionRight
    dividend_yield: decimal.Decimal = _ZERO
    event_time: datetime.datetime | None = None

    def __post_init__(self) -> None:
        for name in (
            "spot",
            "strike",
            "time_to_expiry_years",
            "risk_free_rate",
            "volatility",
            "dividend_yield",
        ):
            value = getattr(self, name)
            if not isinstance(value, decimal.Decimal):
                raise TypeError(f"PricingInputs.{name} must be Decimal")
            if not value.is_finite():
                raise ValueError(f"{name} must be finite")
        if self.spot <= 0:
            raise ValueError("spot must be > 0")
        if self.strike <= 0:
            raise ValueError("strike must be > 0")
        if self.time_to_expiry_years < 0:
            raise ValueError("time_to_expiry_years must be >= 0")
        if self.volatility < 0:
            raise ValueError("volatility must be >= 0")
        object.__setattr__(self, "right", OptionRight(self.right))
        if self.event_time is not None:
            utc_time = datetime_coerce.ensure_utc_strict(
                self.event_time, field_name="PricingInputs.event_time"
            )
            object.__setattr__(self, "event_time", utc_time)


@dataclasses.dataclass(frozen=True)
class GreeksResult:
    """Theoretical price and sensitivities per unit of the underlying.

    Divide vega, rho or vanna by 100 for changes per percentage point.
    At the time or volatility cutoff, gamma, vega, vanna, d1 and d2 are
    zero by convention. At the time cutoff, theta, rho and charm are also
    zero. Delta takes the midpoint of the two slopes at a payoff kink.

    Attributes:
        theo_price: Discounted expected payoff.
        delta: Price derivative with respect to spot.
        gamma: Delta derivative with respect to spot.
        theta: Price change per year of calendar time passing.
        vega: Price derivative with respect to volatility.
        rho: Price derivative with respect to the risk-free rate.
        vanna: Delta derivative with respect to volatility.
        charm: Delta change per year of calendar time passing.
        d1: Standardized log forward moneyness plus half the total volatility.
        d2: Standardized log forward moneyness minus half the total volatility.
    """

    theo_price: decimal.Decimal
    delta: decimal.Decimal
    gamma: decimal.Decimal
    theta: decimal.Decimal
    vega: decimal.Decimal
    rho: decimal.Decimal
    vanna: decimal.Decimal
    charm: decimal.Decimal
    d1: decimal.Decimal
    d2: decimal.Decimal


def _mpf_to_decimal(
    value: typing.Any, digits: int | None = None
) -> decimal.Decimal:
    text = mpmath.nstr(value, digits or mpmath.mp.dps, strip_zeros=False)
    if not isinstance(text, str):
        raise TypeError(f"mpmath.nstr returned {type(text).__name__}, not str")
    # A tiny normal tail can have an exponent beyond Decimal's storage
    # range. Apply the working context during conversion so it underflows
    # just like exp() in the density calculation.
    with decimal.localcontext(prec=digits or mpmath.mp.dps) as ctx:
        return ctx.create_decimal(text)


def _at_boundary(inputs: PricingInputs, finite_tau: bool) -> GreeksResult:
    tau = inputs.time_to_expiry_years
    discount = (-inputs.dividend_yield * tau).exp()
    # At expiry, multiplying by one can round the inputs across the kink.
    spot, strike = inputs.spot, inputs.strike
    if tau:
        spot *= discount
        strike *= (-inputs.risk_free_rate * tau).exp()
    sign = 1 if inputs.right == OptionRight.CALL else -1
    payoff = sign * (spot - strike)
    weight = (
        decimal.Decimal("0.5") if payoff == 0 else decimal.Decimal(payoff > 0)
    )
    theta = inputs.dividend_yield * spot - inputs.risk_free_rate * strike
    delta = sign * weight * discount
    return GreeksResult(
        theo_price=max(_ZERO, payoff),
        delta=delta,
        gamma=_ZERO,
        theta=sign * weight * theta if finite_tau else _ZERO,
        vega=_ZERO,
        rho=sign * weight * tau * strike if finite_tau else _ZERO,
        vanna=_ZERO,
        charm=inputs.dividend_yield * delta if finite_tau else _ZERO,
        d1=_ZERO,
        d2=_ZERO,
    )


class BlackScholesPricer:
    """European option pricer with continuous dividends and local precision."""

    def __init__(
        self, *, settings: config.GreeksSettings | None = None
    ) -> None:
        """Create a pricer with its own precision context.

        Args:
            settings: Numeric precision and expiry threshold.
        """
        self._settings = settings or config.GreeksSettings()
        # Two pricers may evaluate the normal CDF at different precisions.
        self._math = mpmath.mp.clone()
        self._math.dps = self._settings.mpmath_dps + PRICE_GUARD_DIGITS
        self._sqrt_two = self._math.sqrt(2)
        self._sqrt_two_pi = _mpf_to_decimal(
            self._math.sqrt(2 * self._math.pi), self._math.dps
        )

    def _cdf(self, x: decimal.Decimal) -> decimal.Decimal:
        # Using erfc avoids subtracting nearly equal values in the left tail.
        z = self._math.mpf(str(x)) / self._sqrt_two
        return _mpf_to_decimal(self._math.erfc(-z) / 2, self._math.dps)

    def price(self, inputs: PricingInputs) -> GreeksResult:
        """Calculate the discounted expected payoff and Greeks.

        Args:
            inputs: Option terms at the valuation time.

        Returns:
            Price and seven sensitivities in the units defined by GreeksResult.
        """
        with decimal.localcontext(prec=self._math.dps) as context:
            finite_tau = (
                inputs.time_to_expiry_years
                > self._settings.min_time_to_expiry_years
            )
            if (
                not finite_tau
                or inputs.volatility <= self._settings.min_volatility
            ):
                result = _at_boundary(inputs, finite_tau)
            else:
                result = self._price_regular(inputs)
            # Round once, after subtracting nearly equal discounted amounts.
            context.prec = self._settings.mpmath_dps
            return GreeksResult(
                **{
                    field.name: context.plus(getattr(result, field.name))
                    for field in dataclasses.fields(result)
                }
            )

    def _price_regular(self, inputs: PricingInputs) -> GreeksResult:
        tau, sigma = inputs.time_to_expiry_years, inputs.volatility
        spot, strike = inputs.spot, inputs.strike
        rate, yield_rate = inputs.risk_free_rate, inputs.dividend_yield
        root_time = tau.sqrt()
        width = sigma * root_time
        carry = (rate - yield_rate) * tau
        d1 = ((spot / strike).ln() + carry) / width + width / 2
        d2 = d1 - width
        discount = (-yield_rate * tau).exp()
        density = discount * (-d1 * d1 / 2).exp() / self._sqrt_two_pi
        sign = 1 if inputs.right == OptionRight.CALL else -1
        delta = sign * discount * self._cdf(sign * d1)
        cash = sign * strike * (-rate * tau).exp() * self._cdf(sign * d2)
        decay = -spot * density * sigma / (2 * root_time)
        drift = (2 * carry - d2 * width) / (2 * tau * width)
        return GreeksResult(
            theo_price=max(_ZERO, spot * delta - cash),
            delta=delta,
            gamma=density / (spot * width),
            theta=decay - rate * cash + yield_rate * spot * delta,
            vega=spot * density * root_time,
            rho=tau * cash,
            vanna=-density * d2 / sigma,
            charm=yield_rate * delta - density * drift,
            d1=d1,
            d2=d2,
        )

    def vega(self, inputs: PricingInputs) -> decimal.Decimal:
        """Differentiate price with respect to volatility.

        Args:
            inputs: Option terms at the valuation time.

        Returns:
            Vega per unit absolute change in annualized volatility.
        """
        return self.price(inputs).vega

    def price_vega_vomma(
        self, inputs: PricingInputs
    ) -> tuple[decimal.Decimal, decimal.Decimal, decimal.Decimal]:
        """Calculate the quantities used by a Halley iteration.

        Args:
            inputs: Option terms at the current volatility estimate.

        Returns:
            Price and its first two derivatives with respect to volatility.
        """
        result = self.price(inputs)
        with decimal.localcontext(prec=self._settings.mpmath_dps):
            vomma = (
                result.vega * result.d1 * result.d2 / inputs.volatility
                if inputs.volatility
                else _ZERO
            )
        return result.theo_price, result.vega, vomma

    def call_price(
        self,
        *,
        spot: decimal.Decimal,
        strike: decimal.Decimal,
        time_to_expiry_years: decimal.Decimal,
        risk_free_rate: decimal.Decimal,
        volatility: decimal.Decimal,
        dividend_yield: decimal.Decimal = decimal.Decimal("0"),
    ) -> decimal.Decimal:
        """Calculate the call price.

        Args:
            spot: Current underlying price.
            strike: Exercise price.
            time_to_expiry_years: Remaining lifetime in years.
            risk_free_rate: Continuously compounded annual rate.
            volatility: Annualized volatility as a fraction.
            dividend_yield: Annualized continuous yield.

        Returns:
            The price per unit of the underlying.

        Raises:
            ValueError: If the contract or pricing assumptions are invalid.
            TypeError: If an input amount has the wrong type.
        """
        return self.price(
            PricingInputs(
                spot=spot,
                strike=strike,
                time_to_expiry_years=time_to_expiry_years,
                risk_free_rate=risk_free_rate,
                volatility=volatility,
                right=OptionRight.CALL,
                dividend_yield=dividend_yield,
            )
        ).theo_price

    def put_price(
        self,
        *,
        spot: decimal.Decimal,
        strike: decimal.Decimal,
        time_to_expiry_years: decimal.Decimal,
        risk_free_rate: decimal.Decimal,
        volatility: decimal.Decimal,
        dividend_yield: decimal.Decimal = decimal.Decimal("0"),
    ) -> decimal.Decimal:
        """Calculate the put price.

        Args:
            spot: Current underlying price.
            strike: Exercise price.
            time_to_expiry_years: Remaining lifetime in years.
            risk_free_rate: Continuously compounded annual rate.
            volatility: Annualized volatility as a fraction.
            dividend_yield: Annualized continuous yield.

        Returns:
            The price per unit of the underlying.

        Raises:
            ValueError: If the contract or pricing assumptions are invalid.
            TypeError: If an input amount has the wrong type.
        """
        return self.price(
            PricingInputs(
                spot=spot,
                strike=strike,
                time_to_expiry_years=time_to_expiry_years,
                risk_free_rate=risk_free_rate,
                volatility=volatility,
                right=OptionRight.PUT,
                dividend_yield=dividend_yield,
            )
        ).theo_price
