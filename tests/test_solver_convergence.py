# SPDX-License-Identifier: Apache-2.0
"""Convergence of the European implied volatility solver."""

from __future__ import annotations

# Verify the quotes cross the thresholds for switching solvers.
# pylint: disable=protected-access
import dataclasses
import decimal

from falak_options import black_scholes, iv_solver
from falak_options import settings as config


def test_price_vega_vomma_matches_full_pricer(
    pricer: black_scholes.BlackScholesPricer,
) -> None:
    """The joint evaluation preserves price, vega and analytic vomma.

    Args:
        pricer: Black-Scholes pricer fixture.
    """
    inputs = black_scholes.PricingInputs(
        spot=decimal.Decimal("100"),
        strike=decimal.Decimal("95"),
        time_to_expiry_years=decimal.Decimal("0.4"),
        risk_free_rate=decimal.Decimal("0.04"),
        volatility=decimal.Decimal("0.35"),
        right=black_scholes.OptionRight.CALL,
        dividend_yield=decimal.Decimal("0.01"),
    )
    full = pricer.price(inputs)
    price_h, vega_h, vomma_h = pricer.price_vega_vomma(inputs)
    assert abs(price_h - full.theo_price) < decimal.Decimal("1e-20")
    assert abs(vega_h - full.vega) < decimal.Decimal("1e-20")
    expected_vomma = full.vega * (full.d1 * full.d2) / inputs.volatility
    assert abs(vomma_h - expected_vomma) < decimal.Decimal("1e-12")
    assert vomma_h != decimal.Decimal("0")


def test_put_vega_and_vomma_equal_call(
    pricer: black_scholes.BlackScholesPricer,
) -> None:
    """Matched calls and puts share both volatility derivatives.

    Args:
        pricer: Black-Scholes pricer fixture.
    """
    base = dict(
        spot=decimal.Decimal("100"),
        strike=decimal.Decimal("110"),
        time_to_expiry_years=decimal.Decimal("0.3"),
        risk_free_rate=decimal.Decimal("0.05"),
        volatility=decimal.Decimal("0.40"),
        dividend_yield=decimal.Decimal("0"),
    )
    _, vega_c, vomma_c = pricer.price_vega_vomma(
        black_scholes.PricingInputs(
            right=black_scholes.OptionRight.CALL, **base
        )
    )
    _, vega_p, vomma_p = pricer.price_vega_vomma(
        black_scholes.PricingInputs(right=black_scholes.OptionRight.PUT, **base)
    )
    assert abs(vega_c - vega_p) < decimal.Decimal("1e-20")
    assert abs(vomma_c - vomma_p) < decimal.Decimal("1e-20")


def _solve_quote(
    solver: iv_solver.IVSolver,
    contract: black_scholes.PricingInputs,
    premium: decimal.Decimal,
) -> iv_solver.IVSolverResult:
    """Recover the volatility from a premium without supplying a seed."""
    return solver.solve(
        spot=contract.spot,
        strike=contract.strike,
        time_to_expiry_years=contract.time_to_expiry_years,
        risk_free_rate=contract.risk_free_rate,
        market_price=premium,
        right=contract.right,
    )


def test_brent_fallback_converges_on_vega_collapse(
    solver: iv_solver.IVSolver, pricer: black_scholes.BlackScholesPricer
) -> None:
    """Brent's method recovers the root when vega collapses.

    Args:
        solver: Implied volatility solver fixture.
        pricer: Black-Scholes pricer fixture.
    """
    contract = black_scholes.PricingInputs(
        spot=decimal.Decimal("100"),
        strike=decimal.Decimal("160"),
        time_to_expiry_years=decimal.Decimal("0.025"),
        risk_free_rate=decimal.Decimal("0.05"),
        volatility=decimal.Decimal("0.65"),
        right=black_scholes.OptionRight.CALL,
    )
    market = pricer.price(contract).theo_price
    result = _solve_quote(solver, contract, market)
    assert result.converged
    assert (
        result.method == "brent"
    ), f"expected brent fallback, got {result.method}"
    assert result.residual <= solver._settings.newton_tolerance
    assert abs(
        result.implied_volatility - contract.volatility
    ) < decimal.Decimal("1e-3")


def test_flat_vega_call_recovers_monotone_root(
    solver: iv_solver.IVSolver, pricer: black_scholes.BlackScholesPricer
) -> None:
    """A nearly flat call price curve still permits timely convergence.

    Args:
        solver: Implied volatility solver fixture.
        pricer: Black-Scholes pricer fixture.
    """
    contract = black_scholes.PricingInputs(
        spot=decimal.Decimal("100"),
        strike=decimal.Decimal("145"),
        time_to_expiry_years=decimal.Decimal(1) / decimal.Decimal(365),
        risk_free_rate=decimal.Decimal("0"),
        volatility=decimal.Decimal("0.80"),
        right=black_scholes.OptionRight.CALL,
    )
    market = pricer.price(contract).theo_price
    initial = dataclasses.replace(contract, volatility=decimal.Decimal("0.30"))
    _, vega_init, _ = pricer.price_vega_vomma(initial)
    _, vega_root, _ = pricer.price_vega_vomma(contract)
    assert decimal.Decimal("0") < vega_init < solver._VEGA_COLLAPSE_EPSILON
    assert decimal.Decimal("0") < vega_root < solver._MIN_VEGA_ACCEPT
    result = _solve_quote(solver, contract, market)
    assert result.converged
    assert abs(
        result.implied_volatility - contract.volatility
    ) <= decimal.Decimal(
        "1e-6"
    ), f"expected the monotone root ~0.80, got {result.implied_volatility}"
    assert abs(
        result.implied_volatility - decimal.Decimal("0.30")
    ) > decimal.Decimal("0.4")
    assert abs(
        result.implied_volatility - solver._settings.bisection_vol_low
    ) > decimal.Decimal("0.5")
    assert result.method == "brent"
    assert result.residual <= solver._settings.bisection_tolerance
    assert (
        result.iterations <= 40
    ), f"flat-regime contraction too slow: {result.iterations} iterations"


def test_flat_vega_put_recovers_monotone_root(
    solver: iv_solver.IVSolver, pricer: black_scholes.BlackScholesPricer
) -> None:
    """A flat put price curve must not trap the solver at its lower bound.

    Args:
        solver: Implied volatility solver fixture.
        pricer: Black-Scholes pricer fixture.
    """
    contract = black_scholes.PricingInputs(
        spot=decimal.Decimal("100"),
        strike=decimal.Decimal("65"),
        time_to_expiry_years=decimal.Decimal(1) / decimal.Decimal(365),
        risk_free_rate=decimal.Decimal("0"),
        volatility=decimal.Decimal("0.80"),
        right=black_scholes.OptionRight.PUT,
    )
    market = pricer.price(contract).theo_price
    assert market > 0
    result = _solve_quote(solver, contract, market)
    assert result.converged
    assert abs(
        result.implied_volatility - contract.volatility
    ) <= decimal.Decimal("1e-6")
    assert abs(
        result.implied_volatility - decimal.Decimal("0.30")
    ) > decimal.Decimal("0.4")
    assert abs(
        result.implied_volatility - solver._settings.bisection_vol_low
    ) > decimal.Decimal("0.5")


def test_healthy_vega_acceptance_stays_exact(
    solver: iv_solver.IVSolver, pricer: black_scholes.BlackScholesPricer
) -> None:
    """With sufficient vega, Halley's method quickly recovers volatility.

    Args:
        solver: Implied volatility solver fixture.
        pricer: Black-Scholes pricer fixture.
    """
    contract = black_scholes.PricingInputs(
        spot=decimal.Decimal("100"),
        strike=decimal.Decimal("100"),
        time_to_expiry_years=decimal.Decimal("0.5"),
        risk_free_rate=decimal.Decimal("0.05"),
        volatility=decimal.Decimal("0.22"),
        right=black_scholes.OptionRight.CALL,
    )
    market = pricer.price(contract).theo_price
    result = _solve_quote(solver, contract, market)
    assert result.converged
    assert result.method == "halley"
    assert result.iterations <= 10
    assert abs(
        result.implied_volatility - contract.volatility
    ) < decimal.Decimal("1e-6")


class _CountingPricer:
    """Count function evaluations during a root search."""

    def __init__(self, inner: black_scholes.BlackScholesPricer) -> None:
        """Start counting evaluations of the wrapped pricer.

        Args:
            inner: Pricer whose evaluations are counted.
        """
        self.inner = inner
        self.evaluations = 0

    def price(
        self, inputs: black_scholes.PricingInputs
    ) -> black_scholes.GreeksResult:
        """Count a full pricing call and return its result.

        Args:
            inputs: Contract terms and market data.

        Returns:
            Price and Greeks from the wrapped pricer.
        """
        self.evaluations += 1
        return self.inner.price(inputs)

    def price_vega_vomma(
        self, inputs: black_scholes.PricingInputs
    ) -> tuple[decimal.Decimal, decimal.Decimal, decimal.Decimal]:
        """Count a joint evaluation once for all three values.

        Args:
            inputs: Contract terms and market data.

        Returns:
            Price and its first two volatility derivatives.
        """
        self.evaluations += 1
        return self.inner.price_vega_vomma(inputs)

    def vega(self, inputs: black_scholes.PricingInputs) -> decimal.Decimal:
        """Count a standalone vega evaluation.

        Args:
            inputs: Contract terms and market data.

        Returns:
            Sensitivity of price to volatility.
        """
        self.evaluations += 1
        return self.inner.vega(inputs)


class _NewtonOnlySolver(iv_solver.IVSolver):
    """Use Newton steps while retaining the normal fallback to Brent."""

    def _step(
        self,
        error: decimal.Decimal,
        vega: decimal.Decimal,
        vomma: decimal.Decimal,
    ) -> decimal.Decimal:
        del vomma
        return error / vega


def test_halley_step_cheaper_than_newton(
    pricer: black_scholes.BlackScholesPricer,
    settings: config.GreeksSettings,
) -> None:
    """Halley uses fewer evaluations than Newton with a Brent fallback.

    Args:
        pricer: Black-Scholes pricer fixture.
        settings: Precision and solver controls shared by both methods.
    """

    contract = black_scholes.PricingInputs(
        spot=decimal.Decimal("100"),
        strike=decimal.Decimal("130"),
        time_to_expiry_years=decimal.Decimal("0.05"),
        risk_free_rate=decimal.Decimal("0.05"),
        volatility=decimal.Decimal("0.55"),
        right=black_scholes.OptionRight.CALL,
    )
    market = pricer.price(contract).theo_price
    halley_pricer = _CountingPricer(pricer)
    halley = iv_solver.IVSolver(pricer=halley_pricer, settings=settings)
    halley_result = _solve_quote(halley, contract, market)
    newton_pricer = _CountingPricer(pricer)
    newton = _NewtonOnlySolver(pricer=newton_pricer, settings=settings)
    newton_result = _solve_quote(newton, contract, market)
    assert halley_result.converged and newton_result.converged
    assert halley_result.method == "halley"
    assert newton_result.method == "brent"
    assert halley_pricer.evaluations < newton_pricer.evaluations, (
        f"Halley used {halley_pricer.evaluations} evaluations, "
        f"Newton used {newton_pricer.evaluations}"
    )
