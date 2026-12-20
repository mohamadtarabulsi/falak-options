# SPDX-License-Identifier: Apache-2.0
"""Input validation and failure diagnostics for implied volatility."""

from __future__ import annotations

import decimal

import pytest

from falak_options import black_scholes, iv_solver


def test_call_market_above_spot_raises(solver: iv_solver.IVSolver) -> None:
    """Rejects a call premium above the underlying price.

    Args:
        solver: Implied volatility solver fixture.
    """
    with pytest.raises(ValueError, match="exceeds upper bound"):
        solver.solve(
            spot=decimal.Decimal("100"),
            strike=decimal.Decimal("100"),
            time_to_expiry_years=decimal.Decimal("0.5"),
            risk_free_rate=decimal.Decimal("0.05"),
            market_price=decimal.Decimal("105"),
            right=black_scholes.OptionRight.CALL,
        )


def test_put_market_above_strike_raises(solver: iv_solver.IVSolver) -> None:
    """Rejects a put premium above the strike.

    Args:
        solver: Implied volatility solver fixture.
    """
    with pytest.raises(ValueError, match="exceeds upper bound"):
        solver.solve(
            spot=decimal.Decimal("100"),
            strike=decimal.Decimal("100"),
            time_to_expiry_years=decimal.Decimal("0.5"),
            risk_free_rate=decimal.Decimal("0.05"),
            market_price=decimal.Decimal("105"),
            right=black_scholes.OptionRight.PUT,
        )


def test_negative_market_price_raises(solver: iv_solver.IVSolver) -> None:
    """Rejects a negative option premium.

    Args:
        solver: Implied volatility solver fixture.
    """
    with pytest.raises(ValueError, match=">= 0"):
        solver.solve(
            spot=decimal.Decimal("100"),
            strike=decimal.Decimal("100"),
            time_to_expiry_years=decimal.Decimal("0.5"),
            risk_free_rate=decimal.Decimal("0.05"),
            market_price=decimal.Decimal("-1"),
            right=black_scholes.OptionRight.CALL,
        )


def test_solver_rejects_float_spot(solver: iv_solver.IVSolver) -> None:
    """Rejects a binary float as the underlying price.

    Args:
        solver: Implied volatility solver fixture.
    """
    with pytest.raises(TypeError, match="Decimal"):
        solver.solve(
            spot=100.0,
            strike=decimal.Decimal("100"),
            time_to_expiry_years=decimal.Decimal("0.5"),
            risk_free_rate=decimal.Decimal("0.05"),
            market_price=decimal.Decimal("5"),
            right=black_scholes.OptionRight.CALL,
        )


def test_solver_rejects_float_market_price(solver: iv_solver.IVSolver) -> None:
    """Rejects a binary float as the market premium.

    Args:
        solver: Implied volatility solver fixture.
    """
    with pytest.raises(TypeError, match="Decimal"):
        solver.solve(
            spot=decimal.Decimal("100"),
            strike=decimal.Decimal("100"),
            time_to_expiry_years=decimal.Decimal("0.5"),
            risk_free_rate=decimal.Decimal("0.05"),
            market_price=5.0,
            right=black_scholes.OptionRight.CALL,
        )


def test_iv_solver_error_carries_diagnostic_payload() -> None:
    """Checks solver errors retain the final iteration details."""
    err = iv_solver.IVSolverError(
        "test message",
        last_volatility=decimal.Decimal("0.5"),
        last_residual=decimal.Decimal("0.01"),
        iterations=42,
    )
    assert "test message" in str(err)
    assert err.last_volatility == decimal.Decimal("0.5")
    assert err.last_residual == decimal.Decimal("0.01")
    assert err.iterations == 42
