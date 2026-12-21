# SPDX-License-Identifier: Apache-2.0
"""Batch pricing checks against scalar prices and no-arbitrage identities."""

import decimal

import numpy as np
import pytest

from falak_options import batch
from falak_options import black_scholes

_D = decimal.Decimal
_BASE = dict(
    spot=100,
    strike=100,
    time_to_expiry_years=1.0,
    risk_free_rate=0.05,
    volatility=0.2,
    is_call=True,
)


@pytest.mark.parametrize("is_call", [False, True])
def test_scalar_tail_outside_decimal_exponent_range(
    is_call: bool, pricer: black_scholes.BlackScholesPricer
) -> None:
    inputs = black_scholes.PricingInputs(
        _D(1 if is_call else 200),
        _D(100),
        _D("1e-10"),
        _D("-.03"),
        _D("1e-7"),
        (
            black_scholes.OptionRight.CALL
            if is_call
            else black_scholes.OptionRight.PUT
        ),
    )
    result = pricer.price(inputs)
    assert result.theo_price == result.delta == result.gamma == 0
    prices = batch.european_prices(
        **{
            **_BASE,
            "spot": float(inputs.spot),
            "time_to_expiry_years": 1e-10,
            "volatility": 1e-7,
            "is_call": is_call,
            "risk_free_rate": -0.03,
        }
    )
    np.testing.assert_array_equal(prices, [0.0])


def test_almost_deterministic_at_the_money() -> None:
    values = batch.european_prices(
        **{
            **_BASE,
            "time_to_expiry_years": [0.0, 1e-12, 4e-12, 4e-12],
            "volatility": [0.2, 0.2, 1e-8, 2e-8],
            "risk_free_rate": 0.0,
        }
    )
    np.testing.assert_array_equal(values[:3], 0)
    assert values[3] == pytest.approx(
        100 * 4e-14 / np.sqrt(2 * np.pi), rel=1e-14, abs=0
    )


def test_parallel_output_and_mixed_rights(
    pricer: black_scholes.BlackScholesPricer,
) -> None:
    rng = np.random.default_rng(451)
    size = 137
    data = dict(
        spot=rng.uniform(20, 200, size),
        strike=rng.uniform(10, 250, size),
        time_to_expiry_years=rng.uniform(0.0001, 8, size),
        dividend_yield=rng.uniform(-0.05, 0.1, size),
        risk_free_rate=rng.uniform(-0.1, 0.2, size),
        volatility=rng.uniform(0.001, 4, size),
        is_call=rng.random(size) < 0.5,
    )
    serial = batch.european_prices(**data)
    parallel = batch.european_prices(**data, workers=4, chunk_size=13)
    np.testing.assert_array_equal(parallel, serial)
    for row in range(size):
        right = (
            black_scholes.OptionRight.CALL
            if data["is_call"][row]
            else black_scholes.OptionRight.PUT
        )
        terms = {
            key: _D(str(vector[row]))
            for key, vector in data.items()
            if key != "is_call"
        }
        inputs = black_scholes.PricingInputs(**terms, right=right)
        expected = float(pricer.price(inputs).theo_price)
        assert parallel[row] == pytest.approx(expected, abs=5e-13, rel=1e-14)


def test_broadcast_and_discounted_intrinsic() -> None:
    strike = np.array([80, 110, 160])
    args = {**_BASE, "volatility": 0, "strike": strike, "dividend_yield": 0.02}
    diff = 100 * np.exp(-0.02) - strike * np.exp(-0.05)
    np.testing.assert_allclose(
        batch.european_prices(**args), np.maximum(diff, 0)
    )
    puts = batch.european_prices(**{**args, "is_call": False})
    np.testing.assert_allclose(puts, np.maximum(-diff, 0))
    assert batch.european_prices(**{**_BASE, "spot": []}).shape == (0,)


@pytest.mark.parametrize(
    "bad,error",
    [
        (dict(is_call="P"), TypeError),
        (dict(is_call=[0, 1]), TypeError),
        (dict(spot=np.ma.array([2], mask=[True])), TypeError),
        (dict(spot=True), TypeError),
        (dict(strike=[1 + 2j]), TypeError),
        (dict(volatility=-0.1), ValueError),
        (dict(risk_free_rate=np.inf), ValueError),
        (dict(spot=0), ValueError),
        (dict(volatility=np.nan), ValueError),
        (dict(strike=[2], spot=[1, 2]), ValueError),
        (dict(strike=[[2]]), ValueError),
        (dict(time_to_expiry_years=-0.01), ValueError),
        (dict(workers=0), ValueError),
        (dict(chunk_size=True), ValueError),
        (dict(chunk_size=1.5), ValueError),
    ],
)
def test_invalid_batch(bad, error) -> None:
    with pytest.raises(error):
        batch.european_prices(**{**_BASE, **bad})


@pytest.mark.parametrize("rate", [1e4, -1e4])
def test_worker_range_error_reaches_caller(rate: float) -> None:
    with pytest.raises(FloatingPointError):
        batch.european_prices(
            **{**_BASE, "risk_free_rate": [0.01, rate]}, workers=2, chunk_size=1
        )


def test_nearby_strikes_at_large_scale(
    pricer: black_scholes.BlackScholesPricer,
) -> None:
    spot = 1e20
    strike = spot * (1.0 + 2e-14)
    terms = black_scholes.PricingInputs(
        _D.from_float(spot),
        _D.from_float(strike),
        _D("4e-12"),
        _D(0),
        _D("2e-8"),
        black_scholes.OptionRight.CALL,
    )
    actual = batch.european_prices(
        spot=spot,
        strike=strike,
        time_to_expiry_years=4e-12,
        volatility=2e-8,
        risk_free_rate=0,
        is_call=True,
    )[0]
    assert actual == pytest.approx(
        float(pricer.price(terms).theo_price), rel=1e-13
    )
