# SPDX-License-Identifier: Apache-2.0
"""Implied volatility recovery, residuals and convergence diagnostics."""

from __future__ import annotations

# Compare the residual with the tolerance used by this solver.
# pylint: disable=protected-access
import decimal

import pytest

from falak_options import black_scholes, iv_solver


@pytest.mark.parametrize(
    "sigma_true",
    [
        decimal.Decimal("0.10"),
        decimal.Decimal("0.20"),
        decimal.Decimal("0.50"),
        decimal.Decimal("1.20"),
    ],
)
def test_iv_round_trip_call(
    pricer: black_scholes.BlackScholesPricer,
    solver: iv_solver.IVSolver,
    sigma_true: decimal.Decimal,
) -> None:
    """Recovers the input volatility from a call premium.

    Args:
        pricer: Black-Scholes pricer fixture.
        solver: Implied volatility solver fixture.
        sigma_true: Volatility used to generate the premium.
    """
    market = pricer.price(
        black_scholes.PricingInputs(
            spot=decimal.Decimal("100"),
            strike=decimal.Decimal("100"),
            time_to_expiry_years=decimal.Decimal("0.5"),
            risk_free_rate=decimal.Decimal("0.05"),
            volatility=sigma_true,
            right=black_scholes.OptionRight.CALL,
        )
    ).theo_price
    result = solver.solve(
        spot=decimal.Decimal("100"),
        strike=decimal.Decimal("100"),
        time_to_expiry_years=decimal.Decimal("0.5"),
        risk_free_rate=decimal.Decimal("0.05"),
        market_price=market,
        right=black_scholes.OptionRight.CALL,
    )
    assert result.converged
    assert abs(result.implied_volatility - sigma_true) < decimal.Decimal(
        "1e-6"
    ), f"recovered {result.implied_volatility}, expected {sigma_true}"


@pytest.mark.parametrize(
    "sigma_true",
    [decimal.Decimal("0.10"), decimal.Decimal("0.30"), decimal.Decimal("0.80")],
)
def test_iv_round_trip_put(
    pricer: black_scholes.BlackScholesPricer,
    solver: iv_solver.IVSolver,
    sigma_true: decimal.Decimal,
) -> None:
    """Recovers the input volatility from a put premium.

    Args:
        pricer: Black-Scholes pricer fixture.
        solver: Implied volatility solver fixture.
        sigma_true: Volatility used to generate the premium.
    """
    market = pricer.price(
        black_scholes.PricingInputs(
            spot=decimal.Decimal("100"),
            strike=decimal.Decimal("105"),
            time_to_expiry_years=decimal.Decimal("0.5"),
            risk_free_rate=decimal.Decimal("0.05"),
            volatility=sigma_true,
            right=black_scholes.OptionRight.PUT,
        )
    ).theo_price
    result = solver.solve(
        spot=decimal.Decimal("100"),
        strike=decimal.Decimal("105"),
        time_to_expiry_years=decimal.Decimal("0.5"),
        risk_free_rate=decimal.Decimal("0.05"),
        market_price=market,
        right=black_scholes.OptionRight.PUT,
    )
    assert result.converged
    assert abs(result.implied_volatility - sigma_true) < decimal.Decimal("1e-6")


def test_iv_round_trip_with_dividend(
    pricer: black_scholes.BlackScholesPricer, solver: iv_solver.IVSolver
) -> None:
    """Checks volatility recovery with a dividend yield.

    Args:
        pricer: Black-Scholes pricer fixture.
        solver: Implied volatility solver fixture.
    """
    sigma_true = decimal.Decimal("0.25")
    market = pricer.price(
        black_scholes.PricingInputs(
            spot=decimal.Decimal("100"),
            strike=decimal.Decimal("100"),
            time_to_expiry_years=decimal.Decimal("1.0"),
            risk_free_rate=decimal.Decimal("0.05"),
            dividend_yield=decimal.Decimal("0.03"),
            volatility=sigma_true,
            right=black_scholes.OptionRight.CALL,
        )
    ).theo_price
    result = solver.solve(
        spot=decimal.Decimal("100"),
        strike=decimal.Decimal("100"),
        time_to_expiry_years=decimal.Decimal("1.0"),
        risk_free_rate=decimal.Decimal("0.05"),
        dividend_yield=decimal.Decimal("0.03"),
        market_price=market,
        right=black_scholes.OptionRight.CALL,
    )
    assert result.converged
    assert abs(result.implied_volatility - sigma_true) < decimal.Decimal("1e-6")


def test_hull_19_10_example(solver: iv_solver.IVSolver) -> None:
    """Reproduces the implied volatility in Hull's example.

    Args:
        solver: Implied volatility solver fixture.
    """
    result = solver.solve(
        spot=decimal.Decimal("21"),
        strike=decimal.Decimal("20"),
        time_to_expiry_years=decimal.Decimal("0.25"),
        risk_free_rate=decimal.Decimal("0.10"),
        market_price=decimal.Decimal("1.875"),
        right=black_scholes.OptionRight.CALL,
    )
    assert result.converged
    assert abs(
        result.implied_volatility - decimal.Decimal("0.235")
    ) < decimal.Decimal(
        "5e-3"
    ), f"Expected volatility near 0.235, got {result.implied_volatility}"


def test_normal_path_uses_halley(
    solver: iv_solver.IVSolver, pricer: black_scholes.BlackScholesPricer
) -> None:
    """Checks Halley's method handles an at-the-money call.

    Args:
        solver: Implied volatility solver fixture.
        pricer: Black-Scholes pricer fixture.
    """
    market = pricer.price(
        black_scholes.PricingInputs(
            spot=decimal.Decimal("100"),
            strike=decimal.Decimal("100"),
            time_to_expiry_years=decimal.Decimal("0.5"),
            risk_free_rate=decimal.Decimal("0.05"),
            volatility=decimal.Decimal("0.30"),
            right=black_scholes.OptionRight.CALL,
        )
    ).theo_price
    result = solver.solve(
        spot=decimal.Decimal("100"),
        strike=decimal.Decimal("100"),
        time_to_expiry_years=decimal.Decimal("0.5"),
        risk_free_rate=decimal.Decimal("0.05"),
        market_price=market,
        initial_volatility=decimal.Decimal("0.19"),
        right=black_scholes.OptionRight.CALL,
    )
    assert result.method == "halley"
    assert result.iterations > 1
    assert result.converged
    assert abs(
        result.implied_volatility - decimal.Decimal("0.30")
    ) < decimal.Decimal("1e-10")


def test_solver_returns_residual_within_tolerance(
    solver: iv_solver.IVSolver, pricer: black_scholes.BlackScholesPricer
) -> None:
    """Checks the fitted premium meets the residual tolerance.

    Args:
        solver: Implied volatility solver fixture.
        pricer: Black-Scholes pricer fixture.
    """
    market = pricer.price(
        black_scholes.PricingInputs(
            spot=decimal.Decimal("100"),
            strike=decimal.Decimal("100"),
            time_to_expiry_years=decimal.Decimal("0.5"),
            risk_free_rate=decimal.Decimal("0.05"),
            volatility=decimal.Decimal("0.20"),
            right=black_scholes.OptionRight.CALL,
        )
    ).theo_price
    result = solver.solve(
        spot=decimal.Decimal("100"),
        strike=decimal.Decimal("100"),
        time_to_expiry_years=decimal.Decimal("0.5"),
        risk_free_rate=decimal.Decimal("0.05"),
        market_price=market,
        right=black_scholes.OptionRight.CALL,
    )
    assert result.converged
    assert result.residual <= solver._settings.newton_tolerance


def test_far_initial_guess_still_converges(
    solver: iv_solver.IVSolver, pricer: black_scholes.BlackScholesPricer
) -> None:
    """Checks convergence from a poor starting estimate.

    Args:
        solver: Implied volatility solver fixture.
        pricer: Black-Scholes pricer fixture.
    """
    market = pricer.price(
        black_scholes.PricingInputs(
            spot=decimal.Decimal("100"),
            strike=decimal.Decimal("100"),
            time_to_expiry_years=decimal.Decimal("0.5"),
            risk_free_rate=decimal.Decimal("0.05"),
            volatility=decimal.Decimal("0.40"),
            right=black_scholes.OptionRight.CALL,
        )
    ).theo_price
    result = solver.solve(
        spot=decimal.Decimal("100"),
        strike=decimal.Decimal("100"),
        time_to_expiry_years=decimal.Decimal("0.5"),
        risk_free_rate=decimal.Decimal("0.05"),
        market_price=market,
        right=black_scholes.OptionRight.CALL,
        initial_volatility=decimal.Decimal("0.05"),
    )
    assert result.converged
    assert abs(
        result.implied_volatility - decimal.Decimal("0.40")
    ) < decimal.Decimal("1e-6")


def test_initial_guess_above_bracket_clamped(
    solver: iv_solver.IVSolver, pricer: black_scholes.BlackScholesPricer
) -> None:
    """Checks a starting estimate above the bracket is handled.

    Args:
        solver: Implied volatility solver fixture.
        pricer: Black-Scholes pricer fixture.
    """
    market = pricer.price(
        black_scholes.PricingInputs(
            spot=decimal.Decimal("100"),
            strike=decimal.Decimal("100"),
            time_to_expiry_years=decimal.Decimal("0.5"),
            risk_free_rate=decimal.Decimal("0.05"),
            volatility=decimal.Decimal("0.30"),
            right=black_scholes.OptionRight.CALL,
        )
    ).theo_price
    result = solver.solve(
        spot=decimal.Decimal("100"),
        strike=decimal.Decimal("100"),
        time_to_expiry_years=decimal.Decimal("0.5"),
        risk_free_rate=decimal.Decimal("0.05"),
        market_price=market,
        right=black_scholes.OptionRight.CALL,
        initial_volatility=decimal.Decimal("100"),
    )
    assert result.converged


def test_solver_result_fields_are_decimal(
    solver: iv_solver.IVSolver, pricer: black_scholes.BlackScholesPricer
) -> None:
    """Checks the solver returns decimal values.

    Args:
        solver: Implied volatility solver fixture.
        pricer: Black-Scholes pricer fixture.
    """
    market = pricer.price(
        black_scholes.PricingInputs(
            spot=decimal.Decimal("100"),
            strike=decimal.Decimal("100"),
            time_to_expiry_years=decimal.Decimal("0.5"),
            risk_free_rate=decimal.Decimal("0.05"),
            volatility=decimal.Decimal("0.25"),
            right=black_scholes.OptionRight.CALL,
        )
    ).theo_price
    result = solver.solve(
        spot=decimal.Decimal("100"),
        strike=decimal.Decimal("100"),
        time_to_expiry_years=decimal.Decimal("0.5"),
        risk_free_rate=decimal.Decimal("0.05"),
        market_price=market,
        right=black_scholes.OptionRight.CALL,
    )
    assert isinstance(result.implied_volatility, decimal.Decimal)
    assert isinstance(result.residual, decimal.Decimal)
    assert isinstance(result.iterations, int)
    assert isinstance(result.method, str)
    assert isinstance(result.converged, bool)


def test_deep_otm_call_uses_low_iv(
    solver: iv_solver.IVSolver, pricer: black_scholes.BlackScholesPricer
) -> None:
    """Recovers low volatility for a deep out-of-the-money call.

    Args:
        solver: Implied volatility solver fixture.
        pricer: Black-Scholes pricer fixture.
    """
    sigma_true = decimal.Decimal("0.12")
    market = pricer.price(
        black_scholes.PricingInputs(
            spot=decimal.Decimal("100"),
            strike=decimal.Decimal("150"),
            time_to_expiry_years=decimal.Decimal("0.25"),
            risk_free_rate=decimal.Decimal("0.05"),
            volatility=sigma_true,
            right=black_scholes.OptionRight.CALL,
        )
    ).theo_price
    result = solver.solve(
        spot=decimal.Decimal("100"),
        strike=decimal.Decimal("150"),
        time_to_expiry_years=decimal.Decimal("0.25"),
        risk_free_rate=decimal.Decimal("0.05"),
        market_price=market,
        right=black_scholes.OptionRight.CALL,
    )
    assert result.converged
    assert abs(result.implied_volatility - sigma_true) < decimal.Decimal("0.05")
