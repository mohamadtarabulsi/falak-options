# SPDX-License-Identifier: Apache-2.0
"""Heston reference prices, invariants, failure modes and exact limits."""

import dataclasses
import decimal
import math

import hypothesis
from hypothesis import strategies
import pytest

from falak_options import black_scholes
from falak_options import heston

_PARAMS = heston.HestonParameters(
    decimal.Decimal("2"),
    decimal.Decimal(".04"),
    decimal.Decimal(".3"),
    decimal.Decimal("-.7"),
)
_TERMS = black_scholes.PricingInputs(
    decimal.Decimal(100),
    decimal.Decimal(100),
    decimal.Decimal(1),
    decimal.Decimal(".03"),
    decimal.Decimal(".2"),
    black_scholes.OptionRight.CALL,
    decimal.Decimal(".01"),
)


@pytest.mark.parametrize(
    ("regime", "strike", "days", "right", "expected"),
    [
        (
            (".2", "2", ".04", ".3", "-.7", ".03", ".01"),
            100,
            365,
            "C",
            8.599588101521698,
        ),
        (
            (".35", ".4", ".09", "1.2", "-.9", "-.01", ".04"),
            140,
            1825,
            "P",
            65.3268270911465,
        ),
        (
            (".12", ".25", ".025", ".8", ".9", ".05", "0"),
            100,
            7,
            "C",
            0.6853989508665228,
        ),
        (
            (".05", ".5", ".035", "1.5", "-.975", ".02", ".01"),
            70,
            30,
            "P",
            0.0004010645808266644,
        ),
        # Slow decay exhausts ordinary quadrature at these strikes.
        (
            (".03", ".1", ".01", "2", ".98", "0", "0"),
            110,
            365,
            "C",
            0.10248044835100534,
        ),
        (
            (".03", ".1", ".01", "2", "-.98", "0", "0"),
            110,
            365,
            "C",
            4.2218314643079936e-05,
        ),
        (
            (".03", ".1", ".01", "2", ".98", "0", "0"),
            90,
            365,
            "C",
            10.006853554134146,
        ),
        (
            (".03", ".1", ".01", "2", "-.98", "0", "0"),
            90,
            365,
            "C",
            10.056833005659547,
        ),
    ],
)
def test_heston_reference(
    regime: tuple[str, ...], strike: int, days: int, right: str, expected: float
) -> None:
    """Reproduce QuantLib 1.44.1 anchors from benchmarks/stochastic.py."""
    vol, kappa, theta, sigma, rho, rate, yield_ = map(decimal.Decimal, regime)
    pricer = heston.HestonPricer(
        heston.HestonParameters(kappa, theta, sigma, rho)
    )
    terms = dataclasses.replace(
        _TERMS,
        strike=decimal.Decimal(strike),
        time_to_expiry_years=decimal.Decimal(days) / 365,
        volatility=vol,
        right=black_scholes.OptionRight(right),
        risk_free_rate=rate,
        dividend_yield=yield_,
    )
    result = pricer.price(terms)
    assert float(result.theo_price) == pytest.approx(expected, abs=1e-9)
    assert 0 <= result.integration_error < decimal.Decimal("1e-8")


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("mean_reversion", "0"),
        ("mean_reversion", "Infinity"),
        ("long_run_variance", "-1"),
        ("long_run_variance", "NaN"),
        ("vol_of_vol", "-0.001"),
        ("correlation", "-1"),
        ("correlation", "1"),
    ],
)
def test_invalid_dynamics(field: str, value: str) -> None:
    """Fail during model construction, before any numerical integration."""
    with pytest.raises(ValueError, match=field):
        dataclasses.replace(_PARAMS, **{field: decimal.Decimal(value)})


def test_input_types() -> None:
    """Do not silently import binary roundoff into model parameters."""
    with pytest.raises(TypeError, match="Decimal"):
        dataclasses.replace(_PARAMS, vol_of_vol=0.5)
    with pytest.raises(TypeError, match="HestonParameters"):
        heston.HestonPricer(None)


@pytest.mark.parametrize("value", ["1e-300", "1e400"])
def test_unrepresentable_diffusion(value: str) -> None:
    """Reject diffusion outside the precision of the Fourier step."""
    params = dataclasses.replace(_PARAMS, vol_of_vol=decimal.Decimal(value))
    with pytest.raises(ArithmeticError, match="range"):
        heston.HestonPricer(params).price(_TERMS)


def test_expiry_and_absorbing_zero_variance() -> None:
    """Expiry and the all-zero variance path need no Fourier inversion."""
    expired = dataclasses.replace(
        _TERMS,
        strike=decimal.Decimal(91),
        time_to_expiry_years=decimal.Decimal(0),
    )
    assert heston.HestonPricer(_PARAMS).price(expired) == heston.HestonResult(
        decimal.Decimal(9), decimal.Decimal(0)
    )
    params = dataclasses.replace(_PARAMS, long_run_variance=decimal.Decimal(0))
    zero = dataclasses.replace(_TERMS, volatility=decimal.Decimal(0))
    result = heston.HestonPricer(params).price(zero)
    assert (
        result.theo_price
        == black_scholes.BlackScholesPricer().price(zero).theo_price
    )
    assert result.integration_error == 0
    assert (
        heston.HestonPricer(_PARAMS).price(zero).theo_price > result.theo_price
    )


@pytest.mark.parametrize("sigma", ["0", "1e-13"])
def test_deterministic_limit(sigma: str) -> None:
    """Integrate the decaying variance path independently in closed form."""
    params = dataclasses.replace(
        _PARAMS,
        vol_of_vol=decimal.Decimal(sigma),
        long_run_variance=decimal.Decimal(".09"),
    )
    mean = decimal.Decimal(".09") - decimal.Decimal(".025") * (
        1 - decimal.Decimal(-2).exp()
    )
    equivalent = dataclasses.replace(_TERMS, volatility=mean.sqrt())
    expected = black_scholes.BlackScholesPricer().price(equivalent)
    actual = heston.HestonPricer(params).price(_TERMS)
    assert abs(actual.theo_price - expected.theo_price) < decimal.Decimal(
        "1e-11"
    )


@pytest.mark.parametrize(
    ("output", "message"),
    [
        ((0, 1, {}, "subdivision limit"), "subdivision limit"),
        ((math.nan, 0, {}), "Nonfinite"),
        ((0, math.inf, {}), "Nonfinite"),
        ((10, 0, {}), "bounds"),
        ((-10, 0, {}), "bounds"),
    ],
)
def test_integration_failure(
    monkeypatch: pytest.MonkeyPatch, output: tuple, message: str
) -> None:
    """Bad quadrature must not silently produce a usable option price."""
    monkeypatch.setattr(heston.integrate, "quad", lambda *_args, **_kw: output)
    with pytest.raises(ArithmeticError, match=message):
        heston.HestonPricer(_PARAMS).price(_TERMS)


@pytest.mark.parametrize(
    ("strike", "weights"),
    [(100, [None]), (101, [None]), (110, [None, "cos"])],
)
def test_failed_quadrature_retry(
    monkeypatch: pytest.MonkeyPatch, strike: int, weights: list[str | None]
) -> None:
    """Retry away from the forward and propagate a failed retry."""
    attempts = []

    def fail(*_args, **kwargs):
        attempts.append(kwargs.get("weight"))
        return 0, 1, {}, "subdivision limit"

    monkeypatch.setattr(heston.integrate, "quad", fail)
    terms = dataclasses.replace(
        _TERMS,
        strike=decimal.Decimal(strike),
        risk_free_rate=_TERMS.dividend_yield,
    )
    with pytest.raises(ArithmeticError, match="subdivision limit"):
        heston.HestonPricer(_PARAMS).price(terms)
    assert attempts == weights


@hypothesis.settings(max_examples=60, deadline=None, derandomize=True)
@hypothesis.given(
    strike=strategies.integers(70, 140),
    days=strategies.integers(7, 1825),
    correlation=strategies.integers(-90, 90),
    sigma=strategies.integers(1, 125),
    rate=strategies.integers(-10, 15),
)
def test_parity_convexity_and_bounds(
    strike: int, days: int, correlation: int, sigma: int, rate: int
) -> None:
    """Vary the smile, maturity and carry, checking price shape and parity."""
    params = dataclasses.replace(
        _PARAMS,
        correlation=decimal.Decimal(correlation) / 100,
        vol_of_vol=decimal.Decimal(sigma) / 100,
    )
    pricer = heston.HestonPricer(params)
    years = decimal.Decimal(days) / 365
    terms = dataclasses.replace(
        _TERMS,
        strike=decimal.Decimal(strike),
        time_to_expiry_years=years,
        risk_free_rate=decimal.Decimal(rate) / 100,
    )
    call = pricer.price(terms).theo_price
    put = pricer.price(
        dataclasses.replace(terms, right=black_scholes.OptionRight.PUT)
    ).theo_price
    spot = terms.spot * (-terms.dividend_yield * years).exp()
    present_strike = terms.strike * (-terms.risk_free_rate * years).exp()
    tolerance = decimal.Decimal("1e-8")
    assert 0 <= call <= spot + tolerance
    assert 0 <= put <= present_strike + tolerance
    assert abs(call - put - spot + present_strike) <= tolerance
    low = pricer.price(
        dataclasses.replace(terms, strike=terms.strike - 1)
    ).theo_price
    high = pricer.price(
        dataclasses.replace(terms, strike=terms.strike + 1)
    ).theo_price
    assert low + tolerance >= call >= high - tolerance
    assert low + high + tolerance >= 2 * call
