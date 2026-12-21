# SPDX-License-Identifier: Apache-2.0
"""Sensitivity of delta to volatility and the passage of time."""

from __future__ import annotations

import decimal
import types

import mpmath
import pytest

from falak_options import black_scholes

_PRICER = black_scholes.BlackScholesPricer()
_BASE = types.MappingProxyType(
    dict(
        spot=decimal.Decimal("198"),
        strike=decimal.Decimal("200"),
        time_to_expiry_years=decimal.Decimal("0.5"),
        risk_free_rate=decimal.Decimal("0.05"),
        volatility=decimal.Decimal("0.2873"),
        dividend_yield=decimal.Decimal("0.01"),
    )
)


def _price(
    *,
    right: black_scholes.OptionRight = black_scholes.OptionRight.CALL,
    **overrides: decimal.Decimal,
) -> black_scholes.GreeksResult:
    args = dict(_BASE)
    args.update(overrides)
    return _PRICER.price(black_scholes.PricingInputs(right=right, **args))


def _delta(
    *, right: black_scholes.OptionRight, **overrides: decimal.Decimal
) -> decimal.Decimal:
    return _price(right=right, **overrides).delta


@pytest.mark.parametrize(
    "right", [black_scholes.OptionRight.CALL, black_scholes.OptionRight.PUT]
)
@pytest.mark.parametrize(
    "q",
    [decimal.Decimal("0"), decimal.Decimal("0.01"), decimal.Decimal("0.035")],
)
def test_vanna_equals_d_delta_dsigma_finite_difference(
    right: black_scholes.OptionRight, q: decimal.Decimal
) -> None:
    """Estimates vanna by perturbing volatility on both sides.

    Args:
        right: Call or put.
        q: Annual dividend yield.
    """
    step = decimal.Decimal("0.0001")
    sigma = _BASE["volatility"]
    finite_difference = (
        _delta(right=right, dividend_yield=q, volatility=sigma + step)
        - _delta(right=right, dividend_yield=q, volatility=sigma - step)
    ) / (decimal.Decimal("2") * step)
    analytic = _price(right=right, dividend_yield=q).vanna
    assert abs(float(analytic) - float(finite_difference)) <= 1e-05, (
        right,
        q,
        analytic,
        finite_difference,
    )


@pytest.mark.parametrize(
    "right", [black_scholes.OptionRight.CALL, black_scholes.OptionRight.PUT]
)
@pytest.mark.parametrize(
    "q",
    [decimal.Decimal("0"), decimal.Decimal("0.01"), decimal.Decimal("0.035")],
)
def test_charm_equals_d_delta_dt_finite_difference(
    right: black_scholes.OptionRight, q: decimal.Decimal
) -> None:
    """Checks charm against the calendar-time derivative of delta.

    Time to expiry decreases as calendar time advances, reversing the sign.

    Args:
        right: Call or put.
        q: Annual dividend yield.
    """
    step = decimal.Decimal("0.0001")
    tau = _BASE["time_to_expiry_years"]
    d_delta_dtau = (
        _delta(right=right, dividend_yield=q, time_to_expiry_years=tau + step)
        - _delta(right=right, dividend_yield=q, time_to_expiry_years=tau - step)
    ) / (decimal.Decimal("2") * step)
    finite_difference = -d_delta_dtau
    analytic = _price(right=right, dividend_yield=q).charm
    assert abs(float(analytic) - float(finite_difference)) <= 1e-05, (
        right,
        q,
        analytic,
        finite_difference,
    )


def test_vanna_right_symmetric_call_equals_put() -> None:
    """Checks nonzero vanna agrees for matched calls and puts."""
    call = _price(right=black_scholes.OptionRight.CALL)
    put = _price(right=black_scholes.OptionRight.PUT)
    assert call.vanna == put.vanna
    assert call.vanna != decimal.Decimal("0")


def test_charm_call_put_difference_is_dividend() -> None:
    """The call minus put charm equals the discounted dividend yield."""
    q = _BASE["dividend_yield"]
    years = _BASE["time_to_expiry_years"]
    expected = q * decimal.Decimal(str(mpmath.exp(float(-q * years))))
    call = _price(right=black_scholes.OptionRight.CALL)
    put = _price(right=black_scholes.OptionRight.PUT)
    assert abs(float(call.charm - put.charm) - float(expected)) <= 1e-09
    no_yield_call = _price(
        right=black_scholes.OptionRight.CALL,
        dividend_yield=decimal.Decimal("0"),
    )
    no_yield_put = _price(
        right=black_scholes.OptionRight.PUT, dividend_yield=decimal.Decimal("0")
    )
    assert no_yield_call.charm == no_yield_put.charm


def test_charm_vanna_zero_at_expiry() -> None:
    """Checks the expiry and zero-volatility limits."""
    at_expiry = _price(time_to_expiry_years=decimal.Decimal("0"))
    assert at_expiry.vanna == decimal.Decimal("0")
    assert at_expiry.charm == decimal.Decimal("0")
    zero_vol = _price(volatility=decimal.Decimal("0"))
    assert zero_vol.vanna == decimal.Decimal("0")
    with decimal.localcontext(prec=30):
        assert zero_vol.charm == _BASE["dividend_yield"] * zero_vol.delta
        discount = decimal.Decimal("-0.025").exp()
        # Combine strike and maturity before applying the rounded discount.
        assert zero_vol.rho == decimal.Decimal(100) * discount


def test_greeks_result_exposes_vanna_charm_fields() -> None:
    """Checks the result includes first- and higher-order Greeks."""
    fields = set(black_scholes.GreeksResult.__dataclass_fields__)
    assert {"vanna", "charm"} <= fields
    assert {"delta", "gamma", "theta", "vega", "rho"} <= fields
