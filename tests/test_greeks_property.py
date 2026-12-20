# SPDX-License-Identifier: Apache-2.0
"""Property tests for European option prices and Greeks."""

from __future__ import annotations

import datetime
import decimal

import hypothesis
from hypothesis import strategies as st

from falak_options import black_scholes


def _price_strategy() -> st.SearchStrategy[decimal.Decimal]:
    return st.decimals(
        min_value=decimal.Decimal("1"),
        max_value=decimal.Decimal("5000"),
        places=2,
        allow_nan=False,
        allow_infinity=False,
    )


def _tte_strategy() -> st.SearchStrategy[decimal.Decimal]:
    return st.decimals(
        min_value=decimal.Decimal("0.001"),
        max_value=decimal.Decimal("5"),
        places=4,
        allow_nan=False,
        allow_infinity=False,
    )


def _vol_strategy() -> st.SearchStrategy[decimal.Decimal]:
    return st.decimals(
        min_value=decimal.Decimal("0.05"),
        max_value=decimal.Decimal("2"),
        places=4,
        allow_nan=False,
        allow_infinity=False,
    )


def _rate_strategy() -> st.SearchStrategy[decimal.Decimal]:
    return st.decimals(
        min_value=decimal.Decimal("0"),
        max_value=decimal.Decimal("0.10"),
        places=4,
        allow_nan=False,
        allow_infinity=False,
    )


_PRICER = black_scholes.BlackScholesPricer()


@hypothesis.given(
    spot=_price_strategy(),
    strike=_price_strategy(),
    tte=_tte_strategy(),
    vol=_vol_strategy(),
    rate=_rate_strategy(),
)
@hypothesis.settings(
    max_examples=200,
    deadline=datetime.timedelta(seconds=2),
    suppress_health_check=[hypothesis.HealthCheck.too_slow],
)
def test_call_delta_in_zero_one(
    spot: decimal.Decimal,
    strike: decimal.Decimal,
    tte: decimal.Decimal,
    vol: decimal.Decimal,
    rate: decimal.Decimal,
) -> None:
    """Bounds call delta between zero and one.

    Args:
        spot: Underlying price.
        strike: Exercise price.
        tte: Time to expiry in years.
        vol: Annualized volatility.
        rate: Annual risk-free rate.
    """
    result = _PRICER.price(
        black_scholes.PricingInputs(
            spot=spot,
            strike=strike,
            time_to_expiry_years=tte,
            risk_free_rate=rate,
            volatility=vol,
            right=black_scholes.OptionRight.CALL,
        )
    )
    assert decimal.Decimal("0") <= result.delta <= decimal.Decimal("1")


@hypothesis.given(
    spot=_price_strategy(),
    strike=_price_strategy(),
    tte=_tte_strategy(),
    vol=_vol_strategy(),
    rate=_rate_strategy(),
)
@hypothesis.settings(
    max_examples=200,
    deadline=datetime.timedelta(seconds=2),
    suppress_health_check=[hypothesis.HealthCheck.too_slow],
)
def test_put_delta_in_neg_one_zero(
    spot: decimal.Decimal,
    strike: decimal.Decimal,
    tte: decimal.Decimal,
    vol: decimal.Decimal,
    rate: decimal.Decimal,
) -> None:
    """Bounds put delta between minus one and zero.

    Args:
        spot: Underlying price.
        strike: Exercise price.
        tte: Time to expiry in years.
        vol: Annualized volatility.
        rate: Annual risk-free rate.
    """
    result = _PRICER.price(
        black_scholes.PricingInputs(
            spot=spot,
            strike=strike,
            time_to_expiry_years=tte,
            risk_free_rate=rate,
            volatility=vol,
            right=black_scholes.OptionRight.PUT,
        )
    )
    assert decimal.Decimal("-1") <= result.delta <= decimal.Decimal("0")


@hypothesis.given(
    spot=_price_strategy(),
    strike=_price_strategy(),
    tte=_tte_strategy(),
    vol=_vol_strategy(),
    rate=_rate_strategy(),
    right=st.sampled_from(
        [black_scholes.OptionRight.CALL, black_scholes.OptionRight.PUT]
    ),
)
@hypothesis.settings(
    max_examples=200,
    deadline=datetime.timedelta(seconds=2),
    suppress_health_check=[hypothesis.HealthCheck.too_slow],
)
def test_gamma_non_negative(
    spot: decimal.Decimal,
    strike: decimal.Decimal,
    tte: decimal.Decimal,
    vol: decimal.Decimal,
    rate: decimal.Decimal,
    right: black_scholes.OptionRight,
) -> None:
    """Checks both option types have nonnegative gamma.

    Args:
        spot: Underlying price.
        strike: Exercise price.
        tte: Time to expiry in years.
        vol: Annualized volatility.
        rate: Annual risk-free rate.
        right: Call or put.
    """
    result = _PRICER.price(
        black_scholes.PricingInputs(
            spot=spot,
            strike=strike,
            time_to_expiry_years=tte,
            risk_free_rate=rate,
            volatility=vol,
            right=right,
        )
    )
    assert result.gamma >= decimal.Decimal("0")


@hypothesis.given(
    spot=_price_strategy(),
    strike=_price_strategy(),
    tte=_tte_strategy(),
    vol=_vol_strategy(),
    rate=_rate_strategy(),
    right=st.sampled_from(
        [black_scholes.OptionRight.CALL, black_scholes.OptionRight.PUT]
    ),
)
@hypothesis.settings(
    max_examples=200,
    deadline=datetime.timedelta(seconds=2),
    suppress_health_check=[hypothesis.HealthCheck.too_slow],
)
def test_vega_non_negative(
    spot: decimal.Decimal,
    strike: decimal.Decimal,
    tte: decimal.Decimal,
    vol: decimal.Decimal,
    rate: decimal.Decimal,
    right: black_scholes.OptionRight,
) -> None:
    """Checks both option types have nonnegative vega.

    Args:
        spot: Underlying price.
        strike: Exercise price.
        tte: Time to expiry in years.
        vol: Annualized volatility.
        rate: Annual risk-free rate.
        right: Call or put.
    """
    result = _PRICER.price(
        black_scholes.PricingInputs(
            spot=spot,
            strike=strike,
            time_to_expiry_years=tte,
            risk_free_rate=rate,
            volatility=vol,
            right=right,
        )
    )
    assert result.vega >= decimal.Decimal("0")


@hypothesis.given(
    spot=_price_strategy(),
    strike=_price_strategy(),
    tte=_tte_strategy(),
    vol=_vol_strategy(),
    rate=_rate_strategy(),
)
@hypothesis.settings(
    max_examples=100,
    deadline=datetime.timedelta(seconds=4),
    suppress_health_check=[hypothesis.HealthCheck.too_slow],
)
def test_put_call_parity(
    spot: decimal.Decimal,
    strike: decimal.Decimal,
    tte: decimal.Decimal,
    vol: decimal.Decimal,
    rate: decimal.Decimal,
) -> None:
    """Checks parity across generated market conditions.

    Args:
        spot: Underlying price.
        strike: Exercise price.
        tte: Time to expiry in years.
        vol: Annualized volatility.
        rate: Annual risk-free rate.
    """
    inputs = {
        "spot": spot,
        "strike": strike,
        "time_to_expiry_years": tte,
        "risk_free_rate": rate,
        "volatility": vol,
    }
    call_p = _PRICER.call_price(**inputs)
    put_p = _PRICER.put_price(**inputs)
    parity = call_p - put_p
    tolerance = strike * decimal.Decimal("0.05")
    expected_low = spot - strike
    expected_high = spot
    assert parity >= expected_low - tolerance
    assert parity <= expected_high + tolerance


@hypothesis.given(
    spot=st.decimals(
        min_value=decimal.Decimal("10"),
        max_value=decimal.Decimal("100"),
        places=2,
        allow_nan=False,
        allow_infinity=False,
    ),
    strike_mult=st.decimals(
        min_value=decimal.Decimal("3"),
        max_value=decimal.Decimal("10"),
        places=2,
        allow_nan=False,
        allow_infinity=False,
    ),
    tte=st.decimals(
        min_value=decimal.Decimal("0.001"),
        max_value=decimal.Decimal("0.01"),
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
    max_examples=100,
    deadline=datetime.timedelta(seconds=2),
    suppress_health_check=[hypothesis.HealthCheck.too_slow],
)
def test_deep_otm_near_delta_near_zero(
    spot: decimal.Decimal,
    strike_mult: decimal.Decimal,
    tte: decimal.Decimal,
    vol: decimal.Decimal,
) -> None:
    """Bounds delta for a short-dated call with strike far above spot.

    Args:
        spot: Underlying price.
        strike_mult: Strike as a multiple of spot.
        tte: Time to expiry in years.
        vol: Annualized volatility.
    """
    strike = spot * strike_mult
    result = _PRICER.price(
        black_scholes.PricingInputs(
            spot=spot,
            strike=strike,
            time_to_expiry_years=tte,
            risk_free_rate=decimal.Decimal("0.04"),
            volatility=vol,
            right=black_scholes.OptionRight.CALL,
        )
    )
    assert result.delta < decimal.Decimal("0.05")


@hypothesis.given(
    spot=_price_strategy(),
    strike=_price_strategy(),
    tte=_tte_strategy(),
    vol=_vol_strategy(),
    rate=_rate_strategy(),
    right=st.sampled_from(
        [black_scholes.OptionRight.CALL, black_scholes.OptionRight.PUT]
    ),
)
@hypothesis.settings(
    max_examples=200,
    deadline=datetime.timedelta(seconds=2),
    suppress_health_check=[hypothesis.HealthCheck.too_slow],
)
def test_theo_price_non_negative(
    spot: decimal.Decimal,
    strike: decimal.Decimal,
    tte: decimal.Decimal,
    vol: decimal.Decimal,
    rate: decimal.Decimal,
    right: black_scholes.OptionRight,
) -> None:
    """Checks option premiums cannot be negative.

    Args:
        spot: Underlying price.
        strike: Exercise price.
        tte: Time to expiry in years.
        vol: Annualized volatility.
        rate: Annual risk-free rate.
        right: Call or put.
    """
    result = _PRICER.price(
        black_scholes.PricingInputs(
            spot=spot,
            strike=strike,
            time_to_expiry_years=tte,
            risk_free_rate=rate,
            volatility=vol,
            right=right,
        )
    )
    assert result.theo_price >= decimal.Decimal("0")
