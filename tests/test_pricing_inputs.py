# SPDX-License-Identifier: Apache-2.0
"""European pricing at expiry and with invalid market inputs."""

from __future__ import annotations

import dataclasses
import datetime
import decimal
import math as _math
import types

import pytest

from falak_options import black_scholes


def _approx(
    value: decimal.Decimal, target: decimal.Decimal | str, *, tol: str = "1e-3"
) -> bool:
    return abs(value - decimal.Decimal(str(target))) <= decimal.Decimal(tol)


HULL_15_6_INPUTS = types.MappingProxyType(
    {
        "spot": decimal.Decimal("42"),
        "strike": decimal.Decimal("40"),
        "time_to_expiry_years": decimal.Decimal("0.5"),
        "risk_free_rate": decimal.Decimal("0.10"),
        "volatility": decimal.Decimal("0.20"),
        "dividend_yield": decimal.Decimal("0"),
    }
)


def test_at_expiry_call_returns_intrinsic_value(
    pricer: black_scholes.BlackScholesPricer,
) -> None:
    """The expiring call pays intrinsic value and has no time decay.

    Args:
        pricer: Black-Scholes pricer fixture.
    """
    inputs = black_scholes.PricingInputs(
        spot=decimal.Decimal("105"),
        strike=decimal.Decimal("100"),
        time_to_expiry_years=decimal.Decimal("0"),
        risk_free_rate=decimal.Decimal("0.05"),
        volatility=decimal.Decimal("0.20"),
        right=black_scholes.OptionRight.CALL,
    )
    result = pricer.price(inputs)
    assert result.theo_price == decimal.Decimal("5")
    assert result.gamma == 0
    assert result.vega == 0
    assert result.theta == 0


def test_at_expiry_otm_put_returns_zero(
    pricer: black_scholes.BlackScholesPricer,
) -> None:
    """An out-of-the-money put expires worthless.

    Args:
        pricer: Black-Scholes pricer fixture.
    """
    inputs = black_scholes.PricingInputs(
        spot=decimal.Decimal("105"),
        strike=decimal.Decimal("100"),
        time_to_expiry_years=decimal.Decimal("0"),
        risk_free_rate=decimal.Decimal("0.05"),
        volatility=decimal.Decimal("0.20"),
        right=black_scholes.OptionRight.PUT,
    )
    result = pricer.price(inputs)
    assert result.theo_price == decimal.Decimal("0")


def test_zero_volatility_returns_discounted_intrinsic(
    pricer: black_scholes.BlackScholesPricer,
) -> None:
    """With zero volatility the call reflects the discounted strike.

    Args:
        pricer: Black-Scholes pricer fixture.
    """
    inputs = black_scholes.PricingInputs(
        spot=decimal.Decimal("105"),
        strike=decimal.Decimal("100"),
        time_to_expiry_years=decimal.Decimal("1.0"),
        risk_free_rate=decimal.Decimal("0.05"),
        volatility=decimal.Decimal("0"),
        right=black_scholes.OptionRight.CALL,
    )
    result = pricer.price(inputs)
    assert _approx(result.theo_price, "9.8771", tol="1e-3")


def test_pricing_inputs_rejects_float_spot() -> None:
    """A float spot would introduce binary rounding into Decimal inputs."""
    with pytest.raises(TypeError, match="Decimal"):
        black_scholes.PricingInputs(
            spot=42.0,
            strike=decimal.Decimal("40"),
            time_to_expiry_years=decimal.Decimal("0.5"),
            risk_free_rate=decimal.Decimal("0.10"),
            volatility=decimal.Decimal("0.20"),
            right=black_scholes.OptionRight.CALL,
        )


def test_pricing_inputs_rejects_negative_spot() -> None:
    """A negative spot violates the pricing domain."""
    with pytest.raises(ValueError, match="spot must be > 0"):
        black_scholes.PricingInputs(
            spot=decimal.Decimal("-1"),
            strike=decimal.Decimal("40"),
            time_to_expiry_years=decimal.Decimal("0.5"),
            risk_free_rate=decimal.Decimal("0.10"),
            volatility=decimal.Decimal("0.20"),
            right=black_scholes.OptionRight.CALL,
        )


def test_pricing_inputs_rejects_negative_strike() -> None:
    """A negative strike violates the pricing domain."""
    with pytest.raises(ValueError, match="strike must be > 0"):
        black_scholes.PricingInputs(
            spot=decimal.Decimal("42"),
            strike=decimal.Decimal("-40"),
            time_to_expiry_years=decimal.Decimal("0.5"),
            risk_free_rate=decimal.Decimal("0.10"),
            volatility=decimal.Decimal("0.20"),
            right=black_scholes.OptionRight.CALL,
        )


def test_all_returned_fields_are_decimal(
    pricer: black_scholes.BlackScholesPricer,
) -> None:
    """Prices, sensitivities and intermediate terms retain Decimal type.

    Args:
        pricer: Black-Scholes pricer fixture.
    """
    inputs = black_scholes.PricingInputs(
        **HULL_15_6_INPUTS, right=black_scholes.OptionRight.CALL
    )
    result = pricer.price(inputs)
    for name in (
        "theo_price",
        "delta",
        "gamma",
        "theta",
        "vega",
        "rho",
        "d1",
        "d2",
    ):
        value = getattr(result, name)
        assert isinstance(
            value, decimal.Decimal
        ), f"{name} must be Decimal, got {type(value).__name__}"


def test_convenience_call_price(
    pricer: black_scholes.BlackScholesPricer,
) -> None:
    """The call shortcut reproduces the reference price.

    Args:
        pricer: Black-Scholes pricer fixture.
    """
    price = pricer.call_price(
        spot=decimal.Decimal("42"),
        strike=decimal.Decimal("40"),
        time_to_expiry_years=decimal.Decimal("0.5"),
        risk_free_rate=decimal.Decimal("0.10"),
        volatility=decimal.Decimal("0.20"),
    )
    assert _approx(price, "4.7594", tol="1e-3")


def test_convenience_put_price(
    pricer: black_scholes.BlackScholesPricer,
) -> None:
    """The put shortcut reproduces the reference price.

    Args:
        pricer: Black-Scholes pricer fixture.
    """
    price = pricer.put_price(
        spot=decimal.Decimal("42"),
        strike=decimal.Decimal("40"),
        time_to_expiry_years=decimal.Decimal("0.5"),
        risk_free_rate=decimal.Decimal("0.10"),
        volatility=decimal.Decimal("0.20"),
    )
    assert _approx(price, "0.8086", tol="1e-3")


def test_vega_only_method_matches_full_pricing(
    pricer: black_scholes.BlackScholesPricer,
) -> None:
    """Computing vega alone agrees with the full set of Greeks.

    Args:
        pricer: Black-Scholes pricer fixture.
    """
    inputs = black_scholes.PricingInputs(
        **HULL_15_6_INPUTS, right=black_scholes.OptionRight.CALL
    )
    full = pricer.price(inputs)
    fast = pricer.vega(inputs)
    assert abs(full.vega - fast) < decimal.Decimal(
        "1e-10"
    ), f"vega() shortcut diverged: {full.vega} vs {fast}"


def test_zero_vol_finite_t_deterministic_decay(
    pricer: black_scholes.BlackScholesPricer,
) -> None:
    """Near zero volatility, discounting drives theta until expiry.

    Args:
        pricer: Black-Scholes pricer fixture.
    """
    inputs = black_scholes.PricingInputs(
        spot=decimal.Decimal("120"),
        strike=decimal.Decimal("100"),
        time_to_expiry_years=decimal.Decimal("0.5"),
        risk_free_rate=decimal.Decimal("0.045"),
        volatility=decimal.Decimal("1e-9"),
        right=black_scholes.OptionRight.CALL,
    )
    call = pricer.price(inputs)
    expected_call_theta = -0.045 * 100.0 * _math.exp(-0.045 * 0.5)
    assert call.theta != 0, "ITM zero-vol finite-T theta must carry the decay"
    assert call.theta < 0
    assert abs(float(call.theta) - expected_call_theta) < 1e-09
    assert call.theo_price > 0
    lower_spot = dataclasses.replace(inputs, spot=decimal.Decimal("80"))
    put = pricer.price(
        dataclasses.replace(lower_spot, right=black_scholes.OptionRight.PUT)
    )
    assert put.theta > 0
    assert abs(float(put.theta) + expected_call_theta) < 1e-09
    otm = pricer.price(lower_spot)
    assert otm.theta == 0
    expiry = pricer.price(
        black_scholes.PricingInputs(
            spot=decimal.Decimal("105"),
            strike=decimal.Decimal("100"),
            time_to_expiry_years=decimal.Decimal("0"),
            risk_free_rate=decimal.Decimal("0.05"),
            volatility=decimal.Decimal("0.20"),
            right=black_scholes.OptionRight.CALL,
        )
    )
    assert expiry.theta == 0
    assert expiry.theo_price == decimal.Decimal("5")


def _inputs_with_event_time(
    event_time: datetime.datetime | None,
) -> black_scholes.PricingInputs:
    return black_scholes.PricingInputs(
        spot=decimal.Decimal("100"),
        strike=decimal.Decimal("100"),
        time_to_expiry_years=decimal.Decimal("0.5"),
        risk_free_rate=decimal.Decimal("0.05"),
        volatility=decimal.Decimal("0.20"),
        right=black_scholes.OptionRight.CALL,
        event_time=event_time,
    )


def test_pricing_inputs_default_no_observation_instant() -> None:
    """An absent observation time stays unset."""
    assert _inputs_with_event_time(None).event_time is None


def test_pricing_inputs_normalize_observation_instant_utc() -> None:
    """UTC normalization preserves the observation instant."""
    eastern = datetime.timezone(datetime.timedelta(hours=-4))
    inputs = _inputs_with_event_time(
        datetime.datetime(2026, 5, 3, 9, 45, 0, tzinfo=eastern)
    )
    assert inputs.event_time == datetime.datetime(
        2026, 5, 3, 13, 45, 0, tzinfo=datetime.UTC
    )
    assert inputs.event_time.tzinfo is datetime.UTC


def test_pricing_inputs_refuse_naive_observation_instant() -> None:
    """A local time without an offset cannot identify the observation."""
    with pytest.raises(ValueError, match="timezone-aware"):
        _inputs_with_event_time(datetime.datetime(2026, 5, 3, 9, 45, 0))


def test_pricing_inputs_refuse_non_datetime_instant() -> None:
    """A timestamp string must be parsed before constructing inputs."""
    with pytest.raises(TypeError, match="datetime"):
        _inputs_with_event_time("2026-05-03T09:45:00+00:00")
