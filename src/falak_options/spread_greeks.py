# SPDX-License-Identifier: Apache-2.0
"""Classification and signed aggregation of European option legs."""

from __future__ import annotations

from collections import abc
import dataclasses
import decimal
import enum

from falak_options import black_scholes
from falak_options import settings as config


class SpreadType(enum.StrEnum):
    """Classifications by strike, expiry, right and signed quantity.

    Straddles and strangles designate long positions. Other combinations
    without a matching rule are classified as custom.
    """

    SINGLE = "single"
    VERTICAL = "vertical"
    CALENDAR = "calendar"
    DIAGONAL = "diagonal"
    BUTTERFLY = "butterfly"
    IRON_CONDOR = "iron_condor"
    IRON_BUTTERFLY = "iron_butterfly"
    STRADDLE = "straddle"
    STRANGLE = "strangle"
    CUSTOM = "custom"


@dataclasses.dataclass(frozen=True)
class SpreadLeg:
    """A European option position.

    Attributes:
        inputs: Contract terms and market inputs for one option.
        quantity: Nonzero integer, positive for long and negative for short.

    Raises:
        TypeError: The quantity is not an integer.
        ValueError: The quantity is zero.
    """

    inputs: black_scholes.PricingInputs
    quantity: int

    def __post_init__(self) -> None:
        if not isinstance(self.quantity, int):
            raise TypeError(
                f"Expected an integer quantity, got {self.quantity!r}"
            )
        if self.quantity == 0:
            raise ValueError("SpreadLeg.quantity must be non-zero")


@dataclasses.dataclass(frozen=True)
class SpreadGreeks:
    """Individual and total values in the same units as GreeksResult.

    Each net field includes the signed quantity for every leg. Values are
    per unit of the underlying, before any contract multiplier.

    Attributes:
        legs: Positions in the supplied order.
        leg_greeks: Prices and sensitivities before quantity weighting.
        spread_type: Classification based on the contract terms and positions.
        net_price: Signed value of the spread.
        net_delta: Price sensitivity to the underlying price.
        net_gamma: Delta sensitivity to the underlying price.
        net_theta: Price change per year of calendar time.
        net_vega: Price sensitivity to annualized volatility.
        net_rho: Price sensitivity to the annual interest rate.
        net_vanna: Delta sensitivity to annualized volatility.
        net_charm: Delta change per year of calendar time.
    """

    legs: tuple[SpreadLeg, ...]
    leg_greeks: tuple[black_scholes.GreeksResult, ...]
    spread_type: SpreadType
    net_price: decimal.Decimal
    net_delta: decimal.Decimal
    net_gamma: decimal.Decimal
    net_theta: decimal.Decimal
    net_vega: decimal.Decimal
    net_rho: decimal.Decimal
    net_vanna: decimal.Decimal
    net_charm: decimal.Decimal


class SpreadGreeksCalculator:
    """European spread valuation and classification."""

    def __init__(
        self,
        *,
        pricer: black_scholes.BlackScholesPricer | None = None,
        settings: config.GreeksSettings | None = None,
    ) -> None:
        """Select a pricing model.

        Args:
            pricer: An existing European pricer, if available.
            settings: Precision options when constructing a new pricer.
        """
        if pricer is None:
            pricer = black_scholes.BlackScholesPricer(settings=settings)
        self._pricer = pricer

    def compute(self, legs: abc.Sequence[SpreadLeg]) -> SpreadGreeks:
        """Price the legs and sum their signed sensitivities.

        Args:
            legs: Option contracts and signed quantities.

        Returns:
            The classification, each leg's results, and the spread totals.

        Raises:
            ValueError: If no legs are provided.
        """
        if not legs:
            raise ValueError("SpreadGreeksCalculator.compute requires >=1 leg")
        leg_greeks: list[black_scholes.GreeksResult] = []
        with decimal.localcontext() as ctx:
            ctx.prec = 60
            net_price = decimal.Decimal(0)
            net_delta = decimal.Decimal(0)
            net_gamma = decimal.Decimal(0)
            net_theta = decimal.Decimal(0)
            net_vega = decimal.Decimal(0)
            net_rho = decimal.Decimal(0)
            net_vanna = decimal.Decimal(0)
            net_charm = decimal.Decimal(0)
            for leg in legs:
                result = self._pricer.price(leg.inputs)
                leg_greeks.append(result)
                qty = decimal.Decimal(leg.quantity)
                net_price = net_price + qty * result.theo_price
                net_delta = net_delta + qty * result.delta
                net_gamma = net_gamma + qty * result.gamma
                net_theta = net_theta + qty * result.theta
                net_vega = net_vega + qty * result.vega
                net_rho = net_rho + qty * result.rho
                net_vanna = net_vanna + qty * result.vanna
                net_charm = net_charm + qty * result.charm
        spread_type = self.classify(legs)
        return SpreadGreeks(
            legs=tuple(legs),
            leg_greeks=tuple(leg_greeks),
            spread_type=spread_type,
            net_price=net_price,
            net_delta=net_delta,
            net_gamma=net_gamma,
            net_theta=net_theta,
            net_vega=net_vega,
            net_rho=net_rho,
            net_vanna=net_vanna,
            net_charm=net_charm,
        )

    @staticmethod
    def classify(legs: abc.Sequence[SpreadLeg]) -> SpreadType:
        """Recognize a spread from contract terms and position signs.

        Args:
            legs: Contracts on a common underlying.

        Returns:
            The matching spread type, or CUSTOM for an unrecognized shape.
        """
        leg_count = len(legs)
        if leg_count == 1:
            return SpreadType.SINGLE
        if leg_count == 2:
            return SpreadGreeksCalculator._classify_two(legs)
        if leg_count == 3:
            return SpreadGreeksCalculator._classify_three(legs)
        if leg_count == 4:
            return SpreadGreeksCalculator._classify_four(legs)
        return SpreadType.CUSTOM

    @staticmethod
    def _classify_two(legs: abc.Sequence[SpreadLeg]) -> SpreadType:
        first, second = legs
        left, right = first.inputs, second.inputs
        same_right = left.right == right.right
        same_strike = left.strike == right.strike
        same_expiry = left.time_to_expiry_years == right.time_to_expiry_years
        opposite_signs = (first.quantity > 0) != (second.quantity > 0)
        if same_right and same_expiry and (not same_strike) and opposite_signs:
            return SpreadType.VERTICAL
        if same_right and same_strike and (not same_expiry) and opposite_signs:
            return SpreadType.CALENDAR
        if (
            same_right
            and (not same_strike)
            and (not same_expiry)
            and opposite_signs
        ):
            return SpreadType.DIAGONAL
        if (
            not same_right
            and same_strike
            and same_expiry
            and first.quantity > 0
            and second.quantity > 0
        ):
            return SpreadType.STRADDLE
        if (
            not same_right
            and (not same_strike)
            and same_expiry
            and first.quantity > 0
            and second.quantity > 0
        ):
            return SpreadType.STRANGLE
        return SpreadType.CUSTOM

    @staticmethod
    def _classify_three(legs: abc.Sequence[SpreadLeg]) -> SpreadType:
        if len({leg.inputs.right for leg in legs}) != 1:
            return SpreadType.CUSTOM
        if len({leg.inputs.time_to_expiry_years for leg in legs}) != 1:
            return SpreadType.CUSTOM
        sorted_legs = sorted(legs, key=lambda leg: leg.inputs.strike)
        s1, s2, s3 = (leg.inputs.strike for leg in sorted_legs)
        q1, q2, q3 = (leg.quantity for leg in sorted_legs)
        if s2 - s1 != s3 - s2:
            return SpreadType.CUSTOM
        if q1 == q3 and q2 == -2 * q1:
            return SpreadType.BUTTERFLY
        return SpreadType.CUSTOM

    @staticmethod
    def _classify_four(legs: abc.Sequence[SpreadLeg]) -> SpreadType:
        if len({leg.inputs.time_to_expiry_years for leg in legs}) != 1:
            return SpreadType.CUSTOM
        # An iron spread needs exactly one leg for each right and direction.
        strikes = {
            (leg.inputs.right, leg.quantity > 0): leg.inputs.strike
            for leg in legs
        }
        if len(strikes) != 4:
            return SpreadType.CUSTOM
        put, call = (
            black_scholes.OptionRight.PUT,
            black_scholes.OptionRight.CALL,
        )
        long_put, short_put = strikes[put, True], strikes[put, False]
        long_call, short_call = strikes[call, True], strikes[call, False]
        if not long_put < short_put <= short_call < long_call:
            return SpreadType.CUSTOM
        if short_put == short_call:
            return SpreadType.IRON_BUTTERFLY
        return SpreadType.IRON_CONDOR
