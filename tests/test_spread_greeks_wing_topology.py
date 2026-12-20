# SPDX-License-Identifier: Apache-2.0
"""Strike ordering for iron butterflies and iron condors."""

from __future__ import annotations

# Isolate the four-leg classification rules from option pricing.
# pylint: disable=protected-access
import decimal

from falak_options import black_scholes, spread_greeks


def _leg(
    right: black_scholes.OptionRight, strike: str, qty: int
) -> spread_greeks.SpreadLeg:
    return spread_greeks.SpreadLeg(
        inputs=black_scholes.PricingInputs(
            spot=decimal.Decimal("100"),
            strike=decimal.Decimal(strike),
            time_to_expiry_years=decimal.Decimal("0.5"),
            risk_free_rate=decimal.Decimal("0.04"),
            volatility=decimal.Decimal("0.2"),
            right=right,
        ),
        quantity=qty,
    )


def _iron_condor() -> list[spread_greeks.SpreadLeg]:
    return [
        _leg(black_scholes.OptionRight.PUT, "85", 1),
        _leg(black_scholes.OptionRight.PUT, "95", -1),
        _leg(black_scholes.OptionRight.CALL, "105", -1),
        _leg(black_scholes.OptionRight.CALL, "115", 1),
    ]


def test_a_valid_condor_is_iron_condor() -> None:
    """Outer long wings around distinct short strikes form an iron condor."""
    assert (
        spread_greeks.SpreadGreeksCalculator._classify_four(_iron_condor())
        is spread_greeks.SpreadType.IRON_CONDOR
    )


def test_broken_wing_is_custom() -> None:
    """A long put above the short put breaks the condor ordering."""
    legs = _iron_condor()
    legs[0] = _leg(black_scholes.OptionRight.PUT, "97", 1)
    assert (
        spread_greeks.SpreadGreeksCalculator._classify_four(legs)
        is spread_greeks.SpreadType.CUSTOM
    )


def test_butterfly_wrong_wing_is_custom() -> None:
    """A call wing below the shared strike breaks the butterfly ordering."""
    legs = [
        _leg(black_scholes.OptionRight.PUT, "98", 1),
        _leg(black_scholes.OptionRight.PUT, "100", -1),
        _leg(black_scholes.OptionRight.CALL, "100", -1),
        _leg(black_scholes.OptionRight.CALL, "99", 1),
    ]
    assert (
        spread_greeks.SpreadGreeksCalculator._classify_four(legs)
        is spread_greeks.SpreadType.CUSTOM
    )


def test_an_iron_butterfly_is_recognized() -> None:
    """Long wings around one shared short strike form an iron butterfly."""
    legs = [
        _leg(black_scholes.OptionRight.PUT, "90", 1),
        _leg(black_scholes.OptionRight.PUT, "100", -1),
        _leg(black_scholes.OptionRight.CALL, "100", -1),
        _leg(black_scholes.OptionRight.CALL, "110", 1),
    ]
    assert (
        spread_greeks.SpreadGreeksCalculator._classify_four(legs)
        is spread_greeks.SpreadType.IRON_BUTTERFLY
    )
