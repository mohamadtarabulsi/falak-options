# SPDX-License-Identifier: Apache-2.0
"""Spread classification and exposure by strike, maturity and direction."""

from __future__ import annotations

import dataclasses
import decimal

from falak_options import black_scholes, spread_greeks
from falak_options import settings as config


def _call(strike: str, *, years: str = "0.25") -> black_scholes.PricingInputs:
    return black_scholes.PricingInputs(
        spot=decimal.Decimal("100"),
        strike=decimal.Decimal(strike),
        time_to_expiry_years=decimal.Decimal(years),
        risk_free_rate=decimal.Decimal("0.05"),
        volatility=decimal.Decimal("0.25"),
        right=black_scholes.OptionRight.CALL,
    )


def _put(strike: str) -> black_scholes.PricingInputs:
    return dataclasses.replace(
        _call(strike), right=black_scholes.OptionRight.PUT
    )


def test_single_long_call_classified_as_single(
    calc: spread_greeks.SpreadGreeksCalculator,
) -> None:
    """Recognizes a lone call as a single position.

    Args:
        calc: Spread calculator fixture.
    """
    legs = [spread_greeks.SpreadLeg(inputs=_call("100"), quantity=+1)]
    result = calc.compute(legs)
    assert result.spread_type is spread_greeks.SpreadType.SINGLE


def test_single_net_greeks_equal_leg_greeks(
    calc: spread_greeks.SpreadGreeksCalculator,
    pricer: black_scholes.BlackScholesPricer,
) -> None:
    """Compares a single position with its standalone sensitivities.

    Args:
        calc: Spread calculator fixture.
        pricer: Black-Scholes pricer fixture.
    """
    inputs = _call("100")
    legs = [spread_greeks.SpreadLeg(inputs=inputs, quantity=+1)]
    result = calc.compute(legs)
    leg = pricer.price(inputs)
    assert result.net_delta == leg.delta
    assert result.net_vega == leg.vega
    assert result.net_price == leg.theo_price


def test_long_call_debit_spread_classification(
    calc: spread_greeks.SpreadGreeksCalculator,
) -> None:
    """Classifies a call debit spread as a vertical.

    Args:
        calc: Spread calculator fixture.
    """
    legs = [
        spread_greeks.SpreadLeg(inputs=_call("95"), quantity=+1),
        spread_greeks.SpreadLeg(inputs=_call("105"), quantity=-1),
    ]
    result = calc.compute(legs)
    assert result.spread_type is spread_greeks.SpreadType.VERTICAL


def test_long_debit_spread_has_positive_delta(
    calc: spread_greeks.SpreadGreeksCalculator,
) -> None:
    """Checks a long call vertical gains as spot rises.

    Args:
        calc: Spread calculator fixture.
    """
    legs = [
        spread_greeks.SpreadLeg(inputs=_call("95"), quantity=+1),
        spread_greeks.SpreadLeg(inputs=_call("105"), quantity=-1),
    ]
    result = calc.compute(legs)
    assert result.net_delta > 0


def test_long_debit_spread_net_price_debit(
    calc: spread_greeks.SpreadGreeksCalculator,
    pricer: black_scholes.BlackScholesPricer,
) -> None:
    """Checks the net debit against the difference in leg premiums.

    Args:
        calc: Spread calculator fixture.
        pricer: Black-Scholes pricer fixture.
    """
    long_leg = pricer.price(_call("95")).theo_price
    short_leg = pricer.price(_call("105")).theo_price
    legs = [
        spread_greeks.SpreadLeg(inputs=_call("95"), quantity=+1),
        spread_greeks.SpreadLeg(inputs=_call("105"), quantity=-1),
    ]
    result = calc.compute(legs)
    expected = long_leg - short_leg
    assert abs(result.net_price - expected) < decimal.Decimal("1e-10")
    assert result.net_price > 0


def test_short_call_credit_spread_classification(
    calc: spread_greeks.SpreadGreeksCalculator,
) -> None:
    """Classifies a call credit spread as a vertical.

    Args:
        calc: Spread calculator fixture.
    """
    legs = [
        spread_greeks.SpreadLeg(inputs=_call("95"), quantity=-1),
        spread_greeks.SpreadLeg(inputs=_call("105"), quantity=+1),
    ]
    result = calc.compute(legs)
    assert result.spread_type is spread_greeks.SpreadType.VERTICAL


def test_long_call_calendar_classification(
    calc: spread_greeks.SpreadGreeksCalculator,
) -> None:
    """Recognizes a calendar with a shared strike.

    Args:
        calc: Spread calculator fixture.
    """
    legs = [
        spread_greeks.SpreadLeg(
            inputs=_call("100", years="0.083"), quantity=-1
        ),
        spread_greeks.SpreadLeg(
            inputs=_call("100", years="0.250"), quantity=+1
        ),
    ]
    result = calc.compute(legs)
    assert result.spread_type is spread_greeks.SpreadType.CALENDAR


def test_long_calendar_is_long_vega(
    calc: spread_greeks.SpreadGreeksCalculator,
) -> None:
    """Checks the longer-dated call dominates calendar vega.

    Args:
        calc: Spread calculator fixture.
    """
    legs = [
        spread_greeks.SpreadLeg(
            inputs=_call("100", years="0.083"), quantity=-1
        ),
        spread_greeks.SpreadLeg(
            inputs=_call("100", years="0.250"), quantity=+1
        ),
    ]
    result = calc.compute(legs)
    assert (
        result.net_vega > 0
    ), f"Long calendar should be long vega, got {result.net_vega}"


def test_diagonal_classification(
    calc: spread_greeks.SpreadGreeksCalculator,
) -> None:
    """Recognizes a diagonal with different strikes and expiries.

    Args:
        calc: Spread calculator fixture.
    """
    legs = [
        spread_greeks.SpreadLeg(inputs=_call("95", years="0.083"), quantity=-1),
        spread_greeks.SpreadLeg(
            inputs=_call("105", years="0.250"), quantity=+1
        ),
    ]
    result = calc.compute(legs)
    assert result.spread_type is spread_greeks.SpreadType.DIAGONAL


def test_long_straddle_classification(
    calc: spread_greeks.SpreadGreeksCalculator,
) -> None:
    """Recognizes a call and put bought at the same strike.

    Args:
        calc: Spread calculator fixture.
    """
    legs = [
        spread_greeks.SpreadLeg(inputs=_call("100"), quantity=+1),
        spread_greeks.SpreadLeg(inputs=_put("100"), quantity=+1),
    ]
    result = calc.compute(legs)
    assert result.spread_type is spread_greeks.SpreadType.STRADDLE


def test_atm_straddle_has_near_zero_delta() -> None:
    """Checks the deltas of an at-the-money straddle nearly cancel."""
    pricer = black_scholes.BlackScholesPricer(
        settings=config.GreeksSettings(mpmath_dps=30)
    )
    calc = spread_greeks.SpreadGreeksCalculator(pricer=pricer)
    common = {
        "spot": decimal.Decimal("100"),
        "strike": decimal.Decimal("100"),
        "time_to_expiry_years": decimal.Decimal("0.5"),
        "risk_free_rate": decimal.Decimal("0"),
        "volatility": decimal.Decimal("0.20"),
    }
    legs = [
        spread_greeks.SpreadLeg(
            inputs=black_scholes.PricingInputs(
                **common, right=black_scholes.OptionRight.CALL
            ),
            quantity=+1,
        ),
        spread_greeks.SpreadLeg(
            inputs=black_scholes.PricingInputs(
                **common, right=black_scholes.OptionRight.PUT
            ),
            quantity=+1,
        ),
    ]
    result = calc.compute(legs)
    assert abs(result.net_delta) < decimal.Decimal("0.10")
    assert result.net_vega > 0


def test_long_strangle_classification(
    calc: spread_greeks.SpreadGreeksCalculator,
) -> None:
    """Recognizes a call and put bought at distinct strikes.

    Args:
        calc: Spread calculator fixture.
    """
    legs = [
        spread_greeks.SpreadLeg(inputs=_call("105"), quantity=+1),
        spread_greeks.SpreadLeg(inputs=_put("95"), quantity=+1),
    ]
    result = calc.compute(legs)
    assert result.spread_type is spread_greeks.SpreadType.STRANGLE


def test_long_call_butterfly_classification(
    calc: spread_greeks.SpreadGreeksCalculator,
) -> None:
    """Recognizes a call butterfly with equally spaced strikes.

    Args:
        calc: Spread calculator fixture.
    """
    legs = [
        spread_greeks.SpreadLeg(inputs=_call("95"), quantity=+1),
        spread_greeks.SpreadLeg(inputs=_call("100"), quantity=-2),
        spread_greeks.SpreadLeg(inputs=_call("105"), quantity=+1),
    ]
    result = calc.compute(legs)
    assert result.spread_type is spread_greeks.SpreadType.BUTTERFLY


def test_butterfly_body_has_near_zero_delta(
    calc: spread_greeks.SpreadGreeksCalculator,
) -> None:
    """Checks offsetting deltas near the butterfly's center strike.

    Args:
        calc: Spread calculator fixture.
    """
    legs = [
        spread_greeks.SpreadLeg(inputs=_call("95"), quantity=+1),
        spread_greeks.SpreadLeg(inputs=_call("100"), quantity=-2),
        spread_greeks.SpreadLeg(inputs=_call("105"), quantity=+1),
    ]
    result = calc.compute(legs)
    assert abs(result.net_delta) < decimal.Decimal("0.10")


def test_butterfly_unequal_strikes_falls_to_custom(
    calc: spread_greeks.SpreadGreeksCalculator,
) -> None:
    """Checks unequal wing widths trigger the custom classification.

    Args:
        calc: Spread calculator fixture.
    """
    legs = [
        spread_greeks.SpreadLeg(inputs=_call("90"), quantity=+1),
        spread_greeks.SpreadLeg(inputs=_call("100"), quantity=-2),
        spread_greeks.SpreadLeg(inputs=_call("115"), quantity=+1),
    ]
    result = calc.compute(legs)
    assert result.spread_type is spread_greeks.SpreadType.CUSTOM


def test_iron_butterfly_classification(
    calc: spread_greeks.SpreadGreeksCalculator,
) -> None:
    """Recognizes an iron butterfly with a shared center strike.

    Args:
        calc: Spread calculator fixture.
    """
    legs = [
        spread_greeks.SpreadLeg(inputs=_put("90"), quantity=+1),
        spread_greeks.SpreadLeg(inputs=_put("100"), quantity=-1),
        spread_greeks.SpreadLeg(inputs=_call("100"), quantity=-1),
        spread_greeks.SpreadLeg(inputs=_call("110"), quantity=+1),
    ]
    result = calc.compute(legs)
    assert result.spread_type is spread_greeks.SpreadType.IRON_BUTTERFLY


def test_iron_condor_classification(
    calc: spread_greeks.SpreadGreeksCalculator,
) -> None:
    """Recognizes an iron condor with distinct inner strikes.

    Args:
        calc: Spread calculator fixture.
    """
    legs = [
        spread_greeks.SpreadLeg(inputs=_put("85"), quantity=+1),
        spread_greeks.SpreadLeg(inputs=_put("95"), quantity=-1),
        spread_greeks.SpreadLeg(inputs=_call("105"), quantity=-1),
        spread_greeks.SpreadLeg(inputs=_call("115"), quantity=+1),
    ]
    result = calc.compute(legs)
    assert result.spread_type is spread_greeks.SpreadType.IRON_CONDOR
