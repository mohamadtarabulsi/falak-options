# SPDX-License-Identifier: Apache-2.0
"""Spread aggregation, leg quantities and decimal outputs."""

from __future__ import annotations

import decimal

import pytest

from falak_options import black_scholes, spread_greeks


def _call(strike: str) -> black_scholes.PricingInputs:
    return black_scholes.PricingInputs(
        spot=decimal.Decimal("100"),
        strike=decimal.Decimal(strike),
        time_to_expiry_years=decimal.Decimal("0.25"),
        risk_free_rate=decimal.Decimal("0.05"),
        volatility=decimal.Decimal("0.25"),
        right=black_scholes.OptionRight.CALL,
    )


def test_net_greeks_equal_signed_sum(
    calc: spread_greeks.SpreadGreeksCalculator,
    pricer: black_scholes.BlackScholesPricer,
) -> None:
    """Compares net sensitivities with the signed sum across legs.

    Args:
        calc: Spread calculator fixture.
        pricer: Black-Scholes pricer fixture.
    """
    leg_a = _call("95")
    leg_b = _call("105")
    legs = [
        spread_greeks.SpreadLeg(inputs=leg_a, quantity=+2),
        spread_greeks.SpreadLeg(inputs=leg_b, quantity=-3),
    ]
    result = calc.compute(legs)
    g_a = pricer.price(leg_a)
    g_b = pricer.price(leg_b)
    assert abs(
        result.net_delta
        - (decimal.Decimal(2) * g_a.delta - decimal.Decimal(3) * g_b.delta)
    ) < decimal.Decimal("1e-10")
    assert abs(
        result.net_vega
        - (decimal.Decimal(2) * g_a.vega - decimal.Decimal(3) * g_b.vega)
    ) < decimal.Decimal("1e-10")
    assert abs(
        result.net_gamma
        - (decimal.Decimal(2) * g_a.gamma - decimal.Decimal(3) * g_b.gamma)
    ) < decimal.Decimal("1e-10")
    assert abs(
        result.net_theta
        - (decimal.Decimal(2) * g_a.theta - decimal.Decimal(3) * g_b.theta)
    ) < decimal.Decimal("1e-10")
    assert abs(
        result.net_rho
        - (decimal.Decimal(2) * g_a.rho - decimal.Decimal(3) * g_b.rho)
    ) < decimal.Decimal("1e-10")


def test_per_leg_breakdown_preserved(
    calc: spread_greeks.SpreadGreeksCalculator,
    pricer: black_scholes.BlackScholesPricer,
) -> None:
    """Checks each leg retains its individual pricing result.

    Args:
        calc: Spread calculator fixture.
        pricer: Black-Scholes pricer fixture.
    """
    legs = [
        spread_greeks.SpreadLeg(inputs=_call("95"), quantity=+1),
        spread_greeks.SpreadLeg(inputs=_call("105"), quantity=-1),
    ]
    result = calc.compute(legs)
    assert len(result.leg_greeks) == 2
    direct_a = pricer.price(_call("95"))
    direct_b = pricer.price(_call("105"))
    assert result.leg_greeks[0].delta == direct_a.delta
    assert result.leg_greeks[1].delta == direct_b.delta


def test_empty_legs_raises(calc: spread_greeks.SpreadGreeksCalculator) -> None:
    """Rejects a spread without any legs.

    Args:
        calc: Spread calculator fixture.
    """
    with pytest.raises(ValueError, match=">=1 leg"):
        calc.compute([])


def test_zero_quantity_leg_rejected() -> None:
    """Rejects a leg with zero quantity."""
    with pytest.raises(ValueError, match="non-zero"):
        spread_greeks.SpreadLeg(inputs=_call("100"), quantity=0)


def test_float_quantity_rejected() -> None:
    """Rejects a binary float as the leg quantity."""
    with pytest.raises(TypeError, match="int"):
        spread_greeks.SpreadLeg(inputs=_call("100"), quantity=1.5)


def test_spread_greeks_fields_are_decimal(
    calc: spread_greeks.SpreadGreeksCalculator,
) -> None:
    """Checks the spread calculator returns decimal sensitivities.

    Args:
        calc: Spread calculator fixture.
    """
    legs = [
        spread_greeks.SpreadLeg(inputs=_call("95"), quantity=+1),
        spread_greeks.SpreadLeg(inputs=_call("105"), quantity=-1),
    ]
    result = calc.compute(legs)
    for name in (
        "net_price",
        "net_delta",
        "net_gamma",
        "net_theta",
        "net_vega",
        "net_rho",
    ):
        value = getattr(result, name)
        assert isinstance(
            value, decimal.Decimal
        ), f"SpreadGreeks.{name} must be Decimal, got {type(value).__name__}"
