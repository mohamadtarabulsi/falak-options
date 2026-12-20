# SPDX-License-Identifier: Apache-2.0
"""American implied volatility round trips and invalid inputs."""

from __future__ import annotations

import decimal

import pytest

from falak_options import black_scholes, crr_american, crr_iv_solver
from falak_options import settings as config


def _settings(steps: int = 512) -> config.GreeksSettings:
    return config.GreeksSettings(
        mpmath_dps=30, crr_steps=steps, crr_max_steps=2000
    )


def test_crr_iv_roundtrip() -> None:
    """Brent's method recovers volatility from an American put price."""
    settings = _settings(steps=512)
    pricer = crr_american.CrrAmericanPricer(settings=settings)
    sigma_in = decimal.Decimal("0.35")
    inputs = black_scholes.PricingInputs(
        spot=decimal.Decimal("95"),
        strike=decimal.Decimal("100"),
        time_to_expiry_years=decimal.Decimal("60") / decimal.Decimal("252"),
        risk_free_rate=decimal.Decimal("0.045"),
        volatility=sigma_in,
        right=black_scholes.OptionRight.PUT,
    )
    market = pricer.price(inputs).theo_price
    solver = crr_iv_solver.CrrAmericanIvSolver(pricer=pricer, settings=settings)
    res = solver.solve(
        spot=decimal.Decimal("95"),
        strike=decimal.Decimal("100"),
        time_to_expiry_years=decimal.Decimal("60") / decimal.Decimal("252"),
        risk_free_rate=decimal.Decimal("0.045"),
        market_price=market,
        right=black_scholes.OptionRight.PUT,
    )
    assert res.converged is True
    assert res.method == "brentq"
    assert abs(res.implied_volatility - sigma_in) < decimal.Decimal("1e-3")


def test_crr_iv_fail_closed() -> None:
    """A put price above the strike has no valid implied volatility."""
    solver = crr_iv_solver.CrrAmericanIvSolver(settings=_settings())
    with pytest.raises((crr_iv_solver.CrrIvSolverError, ValueError)):
        solver.solve(
            spot=decimal.Decimal("100"),
            strike=decimal.Decimal("100"),
            time_to_expiry_years=decimal.Decimal("0.25"),
            risk_free_rate=decimal.Decimal("0.045"),
            market_price=decimal.Decimal("200"),
            right=black_scholes.OptionRight.PUT,
        )


def test_small_premium_needs_a_narrow_volatility_bracket() -> None:
    """A tiny premium can fit the price tolerance at the wrong volatility."""
    settings = _settings(steps=128)
    inputs = black_scholes.PricingInputs(
        spot=decimal.Decimal("100"),
        strike=decimal.Decimal("125"),
        time_to_expiry_years=decimal.Decimal("0.025"),
        risk_free_rate=decimal.Decimal("0.05"),
        volatility=decimal.Decimal("0.30"),
        right=black_scholes.OptionRight.CALL,
    )
    pricer = crr_american.CrrAmericanPricer(settings=settings)
    premium = pricer.price(inputs).theo_price
    assert 0 < premium < settings.crr_iv_price_tol
    solver = crr_iv_solver.CrrAmericanIvSolver(pricer=pricer, settings=settings)
    result = solver.solve(
        spot=inputs.spot,
        strike=inputs.strike,
        time_to_expiry_years=inputs.time_to_expiry_years,
        risk_free_rate=inputs.risk_free_rate,
        market_price=premium,
        right=inputs.right,
    )
    assert result.converged
    error = abs(result.implied_volatility - inputs.volatility)
    assert error <= settings.crr_iv_xtol
