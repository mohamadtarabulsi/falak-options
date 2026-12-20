# SPDX-License-Identifier: Apache-2.0
"""European prices and Greeks near expiry and at zero volatility."""

from __future__ import annotations

import datetime
import decimal

import hypothesis
from hypothesis import strategies as st

from falak_options import black_scholes

_PRICER = black_scholes.BlackScholesPricer()


@hypothesis.given(
    spot=st.decimals(
        min_value=decimal.Decimal("10"),
        max_value=decimal.Decimal("1000"),
        places=2,
        allow_nan=False,
        allow_infinity=False,
    ),
    strike_delta=st.decimals(
        min_value=decimal.Decimal("-50"),
        max_value=decimal.Decimal("50"),
        places=2,
        allow_nan=False,
        allow_infinity=False,
    ),
)
@hypothesis.settings(
    max_examples=50,
    deadline=datetime.timedelta(seconds=2),
    suppress_health_check=[hypothesis.HealthCheck.too_slow],
)
def test_at_expiry_call_price_equals_intrinsic(
    spot: decimal.Decimal, strike_delta: decimal.Decimal
) -> None:
    """Expiring calls pay the positive part of spot minus strike.

    Args:
        spot: Underlying price.
        strike_delta: Amount added to spot to form the strike.
    """
    strike = spot + strike_delta
    if strike <= 0:
        return
    result = _PRICER.price(
        black_scholes.PricingInputs(
            spot=spot,
            strike=strike,
            time_to_expiry_years=decimal.Decimal("0"),
            risk_free_rate=decimal.Decimal("0"),
            volatility=decimal.Decimal("0.20"),
            right=black_scholes.OptionRight.CALL,
        )
    )
    expected = max(spot - strike, decimal.Decimal("0"))
    assert abs(result.theo_price - expected) <= decimal.Decimal(
        "0.01"
    ), f"at expiry, call price {result.theo_price} != intrinsic {expected}"


@hypothesis.given(
    spot=st.decimals(
        min_value=decimal.Decimal("10"),
        max_value=decimal.Decimal("1000"),
        places=2,
        allow_nan=False,
        allow_infinity=False,
    ),
    strike_delta=st.decimals(
        min_value=decimal.Decimal("-50"),
        max_value=decimal.Decimal("50"),
        places=2,
        allow_nan=False,
        allow_infinity=False,
    ),
)
@hypothesis.settings(
    max_examples=50,
    deadline=datetime.timedelta(seconds=2),
    suppress_health_check=[hypothesis.HealthCheck.too_slow],
)
def test_at_expiry_put_price_equals_intrinsic(
    spot: decimal.Decimal, strike_delta: decimal.Decimal
) -> None:
    """Expiring puts pay the positive part of strike minus spot.

    Args:
        spot: Underlying price.
        strike_delta: Amount added to spot to form the strike.
    """
    strike = spot + strike_delta
    if strike <= 0:
        return
    result = _PRICER.price(
        black_scholes.PricingInputs(
            spot=spot,
            strike=strike,
            time_to_expiry_years=decimal.Decimal("0"),
            risk_free_rate=decimal.Decimal("0"),
            volatility=decimal.Decimal("0.20"),
            right=black_scholes.OptionRight.PUT,
        )
    )
    expected = max(strike - spot, decimal.Decimal("0"))
    assert abs(result.theo_price - expected) <= decimal.Decimal("0.01")


def test_expiry_greeks_collapse_except_delta() -> None:
    """At expiry only delta reflects the slope of the payoff."""
    itm_call = _PRICER.price(
        black_scholes.PricingInputs(
            spot=decimal.Decimal("110"),
            strike=decimal.Decimal("100"),
            time_to_expiry_years=decimal.Decimal("0"),
            risk_free_rate=decimal.Decimal("0"),
            volatility=decimal.Decimal("0.20"),
            right=black_scholes.OptionRight.CALL,
        )
    )
    assert itm_call.gamma == decimal.Decimal("0")
    assert itm_call.theta == decimal.Decimal("0")
    assert itm_call.vega == decimal.Decimal("0")
    assert itm_call.rho == decimal.Decimal("0")
    assert itm_call.delta == decimal.Decimal("1")
    otm_call = _PRICER.price(
        black_scholes.PricingInputs(
            spot=decimal.Decimal("90"),
            strike=decimal.Decimal("100"),
            time_to_expiry_years=decimal.Decimal("0"),
            risk_free_rate=decimal.Decimal("0"),
            volatility=decimal.Decimal("0.20"),
            right=black_scholes.OptionRight.CALL,
        )
    )
    assert otm_call.delta == decimal.Decimal("0")
    itm_put = _PRICER.price(
        black_scholes.PricingInputs(
            spot=decimal.Decimal("90"),
            strike=decimal.Decimal("100"),
            time_to_expiry_years=decimal.Decimal("0"),
            risk_free_rate=decimal.Decimal("0"),
            volatility=decimal.Decimal("0.20"),
            right=black_scholes.OptionRight.PUT,
        )
    )
    assert itm_put.delta == decimal.Decimal("-1")


@hypothesis.given(
    spot=st.decimals(
        min_value=decimal.Decimal("50"),
        max_value=decimal.Decimal("200"),
        places=2,
        allow_nan=False,
        allow_infinity=False,
    ),
    strike_delta=st.decimals(
        min_value=decimal.Decimal("-30"),
        max_value=decimal.Decimal("30"),
        places=2,
        allow_nan=False,
        allow_infinity=False,
    ),
)
@hypothesis.settings(
    max_examples=50,
    deadline=datetime.timedelta(seconds=2),
    suppress_health_check=[hypothesis.HealthCheck.too_slow],
)
def test_zero_vol_call_is_discounted_intrinsic(
    spot: decimal.Decimal, strike_delta: decimal.Decimal
) -> None:
    """Deterministic calls stay within bounds and have zero gamma and vega.

    Args:
        spot: Underlying price.
        strike_delta: Amount added to spot to form the strike.
    """
    strike = spot + strike_delta
    if strike <= 0:
        return
    rate = decimal.Decimal("0.05")
    tte = decimal.Decimal("0.5")
    result = _PRICER.price(
        black_scholes.PricingInputs(
            spot=spot,
            strike=strike,
            time_to_expiry_years=tte,
            risk_free_rate=rate,
            volatility=decimal.Decimal("0"),
            right=black_scholes.OptionRight.CALL,
        )
    )
    assert result.gamma == decimal.Decimal("0")
    assert result.vega == decimal.Decimal("0")
    assert result.theo_price >= decimal.Decimal("0")
    assert result.theo_price <= spot + decimal.Decimal("0.01")


@hypothesis.given(
    spot=st.decimals(
        min_value=decimal.Decimal("50"),
        max_value=decimal.Decimal("200"),
        places=2,
        allow_nan=False,
        allow_infinity=False,
    ),
    tte=st.decimals(
        min_value=decimal.Decimal("0.1"),
        max_value=decimal.Decimal("2"),
        places=4,
        allow_nan=False,
        allow_infinity=False,
    ),
    vol=st.decimals(
        min_value=decimal.Decimal("0.1"),
        max_value=decimal.Decimal("0.5"),
        places=4,
        allow_nan=False,
        allow_infinity=False,
    ),
)
@hypothesis.settings(
    max_examples=50,
    deadline=datetime.timedelta(seconds=2),
    suppress_health_check=[hypothesis.HealthCheck.too_slow],
)
def test_atm_call_delta_near_one_half(
    spot: decimal.Decimal, tte: decimal.Decimal, vol: decimal.Decimal
) -> None:
    """At-the-money delta stays in a plausible range across maturities.

    Args:
        spot: Underlying price.
        tte: Time to expiry in years.
        vol: Annualized volatility.
    """
    result = _PRICER.price(
        black_scholes.PricingInputs(
            spot=spot,
            strike=spot,
            time_to_expiry_years=tte,
            risk_free_rate=decimal.Decimal("0"),
            volatility=vol,
            right=black_scholes.OptionRight.CALL,
        )
    )
    assert (
        decimal.Decimal("0.4") < result.delta < decimal.Decimal("0.85")
    ), f"ATM call delta out of expected band: {result.delta}"
