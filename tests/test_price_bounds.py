# SPDX-License-Identifier: Apache-2.0
"""Property tests for European price bounds."""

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
    strike=st.decimals(
        min_value=decimal.Decimal("1"),
        max_value=decimal.Decimal("2000"),
        places=2,
        allow_nan=False,
        allow_infinity=False,
    ),
    tte=st.decimals(
        min_value=decimal.Decimal("0.01"),
        max_value=decimal.Decimal("5"),
        places=4,
        allow_nan=False,
        allow_infinity=False,
    ),
    vol=st.decimals(
        min_value=decimal.Decimal("0.05"),
        max_value=decimal.Decimal("2"),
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
def test_call_price_upper_bounded_by_spot(
    spot: decimal.Decimal,
    strike: decimal.Decimal,
    tte: decimal.Decimal,
    vol: decimal.Decimal,
) -> None:
    """Spot caps the call price over the sampled inputs.

    Args:
        spot: Underlying price.
        strike: Exercise price.
        tte: Time to expiry in years.
        vol: Annualized volatility.
    """
    call_price = _PRICER.call_price(
        spot=spot,
        strike=strike,
        time_to_expiry_years=tte,
        risk_free_rate=decimal.Decimal("0.04"),
        volatility=vol,
    )
    assert call_price <= spot * decimal.Decimal(
        "1.001"
    ), f"Call price {call_price} exceeds spot {spot}"


@hypothesis.given(
    spot=st.decimals(
        min_value=decimal.Decimal("10"),
        max_value=decimal.Decimal("1000"),
        places=2,
        allow_nan=False,
        allow_infinity=False,
    ),
    strike=st.decimals(
        min_value=decimal.Decimal("1"),
        max_value=decimal.Decimal("2000"),
        places=2,
        allow_nan=False,
        allow_infinity=False,
    ),
    tte=st.decimals(
        min_value=decimal.Decimal("0.01"),
        max_value=decimal.Decimal("5"),
        places=4,
        allow_nan=False,
        allow_infinity=False,
    ),
    vol=st.decimals(
        min_value=decimal.Decimal("0.05"),
        max_value=decimal.Decimal("2"),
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
def test_put_price_upper_bounded_by_strike(
    spot: decimal.Decimal,
    strike: decimal.Decimal,
    tte: decimal.Decimal,
    vol: decimal.Decimal,
) -> None:
    """Strike caps the put price over the sampled inputs.

    Args:
        spot: Underlying price.
        strike: Exercise price.
        tte: Time to expiry in years.
        vol: Annualized volatility.
    """
    put_price = _PRICER.put_price(
        spot=spot,
        strike=strike,
        time_to_expiry_years=tte,
        risk_free_rate=decimal.Decimal("0.04"),
        volatility=vol,
    )
    assert put_price <= strike * decimal.Decimal(
        "1.001"
    ), f"Put price {put_price} exceeds strike {strike}"


@hypothesis.given(
    spot=st.decimals(
        min_value=decimal.Decimal("50"),
        max_value=decimal.Decimal("200"),
        places=2,
        allow_nan=False,
        allow_infinity=False,
    ),
    strike=st.decimals(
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
        min_value=decimal.Decimal("0.10"),
        max_value=decimal.Decimal("0.50"),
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
def test_call_and_put_share_gamma(
    spot: decimal.Decimal,
    strike: decimal.Decimal,
    tte: decimal.Decimal,
    vol: decimal.Decimal,
) -> None:
    """Put-call parity implies equal curvature with respect to spot.

    Args:
        spot: Underlying price.
        strike: Exercise price.
        tte: Time to expiry in years.
        vol: Annualized volatility.
    """
    common = dict(
        spot=spot,
        strike=strike,
        time_to_expiry_years=tte,
        risk_free_rate=decimal.Decimal("0.04"),
        volatility=vol,
    )
    call_g = _PRICER.price(
        black_scholes.PricingInputs(
            **common, right=black_scholes.OptionRight.CALL
        )
    ).gamma
    put_g = _PRICER.price(
        black_scholes.PricingInputs(
            **common, right=black_scholes.OptionRight.PUT
        )
    ).gamma
    assert abs(call_g - put_g) <= decimal.Decimal(
        "0.00001"
    ), f"Call gamma {call_g} != put gamma {put_g}"


@hypothesis.given(
    spot=st.decimals(
        min_value=decimal.Decimal("50"),
        max_value=decimal.Decimal("200"),
        places=2,
        allow_nan=False,
        allow_infinity=False,
    ),
    strike=st.decimals(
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
        min_value=decimal.Decimal("0.10"),
        max_value=decimal.Decimal("0.50"),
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
def test_call_and_put_share_vega(
    spot: decimal.Decimal,
    strike: decimal.Decimal,
    tte: decimal.Decimal,
    vol: decimal.Decimal,
) -> None:
    """Put-call parity implies equal volatility sensitivity.

    Args:
        spot: Underlying price.
        strike: Exercise price.
        tte: Time to expiry in years.
        vol: Annualized volatility.
    """
    common = dict(
        spot=spot,
        strike=strike,
        time_to_expiry_years=tte,
        risk_free_rate=decimal.Decimal("0.04"),
        volatility=vol,
    )
    call_v = _PRICER.price(
        black_scholes.PricingInputs(
            **common, right=black_scholes.OptionRight.CALL
        )
    ).vega
    put_v = _PRICER.price(
        black_scholes.PricingInputs(
            **common, right=black_scholes.OptionRight.PUT
        )
    ).vega
    assert abs(call_v - put_v) <= decimal.Decimal(
        "0.0001"
    ), f"Call vega {call_v} != put vega {put_v}"


@hypothesis.given(
    spot=st.decimals(
        min_value=decimal.Decimal("100"),
        max_value=decimal.Decimal("500"),
        places=2,
        allow_nan=False,
        allow_infinity=False,
    ),
    strike_mult=st.decimals(
        min_value=decimal.Decimal("0.10"),
        max_value=decimal.Decimal("0.30"),
        places=2,
        allow_nan=False,
        allow_infinity=False,
    ),
    tte=st.decimals(
        min_value=decimal.Decimal("0.05"),
        max_value=decimal.Decimal("0.5"),
        places=4,
        allow_nan=False,
        allow_infinity=False,
    ),
    vol=st.decimals(
        min_value=decimal.Decimal("0.10"),
        max_value=decimal.Decimal("0.30"),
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
def test_deep_itm_call_above_intrinsic(
    spot: decimal.Decimal,
    strike_mult: decimal.Decimal,
    tte: decimal.Decimal,
    vol: decimal.Decimal,
) -> None:
    """Deep in-the-money calls retain intrinsic value within tolerance.

    Args:
        spot: Underlying price.
        strike_mult: Factor applied to spot to set the strike.
        tte: Time to expiry in years.
        vol: Annualized volatility.
    """
    strike = spot * strike_mult
    call_price = _PRICER.call_price(
        spot=spot,
        strike=strike,
        time_to_expiry_years=tte,
        risk_free_rate=decimal.Decimal("0.04"),
        volatility=vol,
    )
    intrinsic = spot - strike
    assert call_price >= intrinsic - strike * decimal.Decimal(
        "0.05"
    ), f"Call {call_price} below intrinsic {intrinsic}"
