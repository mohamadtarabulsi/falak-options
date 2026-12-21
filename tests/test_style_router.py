# SPDX-License-Identifier: Apache-2.0
"""Exercise style selection and fallback after lattice failures."""

from __future__ import annotations

# Inject failures into the American solver to test the retry policy.
# pylint: disable=protected-access
import decimal
import warnings
from collections import abc

import pytest

from falak_options import (
    black_scholes,
    crr_american,
    crr_iv_solver,
    style_router,
)
from falak_options import settings as config


def _settings(steps: int = 512) -> config.GreeksSettings:
    return config.GreeksSettings(
        mpmath_dps=30, crr_steps=steps, crr_max_steps=2000
    )


def _american_put_inputs() -> black_scholes.PricingInputs:
    return black_scholes.PricingInputs(
        spot=decimal.Decimal("70"),
        strike=decimal.Decimal("100"),
        time_to_expiry_years=decimal.Decimal("45") / decimal.Decimal("252"),
        risk_free_rate=decimal.Decimal("0.045"),
        volatility=decimal.Decimal("0.30"),
        right=black_scholes.OptionRight.PUT,
    )


def test_router_routes_spx_bsm_aapl_crr() -> None:
    """Index, stock and ETF symbols select the expected exercise models."""
    assert (
        style_router.classify_exercise_style("SPX240315C04500000")
        is style_router.ExerciseStyle.EUROPEAN
    )
    assert (
        style_router.classify_exercise_style("AAPL240315C00190000")
        is style_router.ExerciseStyle.AMERICAN
    )
    assert (
        style_router.classify_exercise_style("SPY240315P00450000")
        is style_router.ExerciseStyle.AMERICAN
    )
    pricer = style_router.StyleAwarePricer(settings=_settings(), enabled=True)
    inputs = _american_put_inputs()
    spx = pricer.price(symbol="SPX240315C04500000", inputs=inputs)
    assert spx.style is style_router.ExerciseStyle.EUROPEAN
    assert spx.used_crr is False
    aapl = pricer.price(symbol="AAPL240315P00100000", inputs=inputs)
    assert aapl.style is style_router.ExerciseStyle.AMERICAN
    assert aapl.used_crr is True
    assert aapl.crr_result is not None
    spy = pricer.price(symbol="SPY240315P00100000", inputs=inputs)
    assert spy.style is style_router.ExerciseStyle.AMERICAN
    assert spy.used_crr is True


def test_european_index_roots() -> None:
    """Each supported index root selects European exercise."""
    for root in ("SPX", "NDX", "RUT", "VIX", "XSP", "DJX"):
        assert (
            style_router.classify_exercise_style(f"{root}240315C04500000")
            is style_router.ExerciseStyle.EUROPEAN
        ), root


def test_flag_off_byte_identical() -> None:
    """Disabling style routing preserves the Black-Scholes price exactly."""
    settings = _settings()
    router = style_router.StyleAwarePricer(settings=settings, enabled=False)
    bsm = black_scholes.BlackScholesPricer(settings=settings)
    inputs = _american_put_inputs()
    res = router.price(symbol="AAPL240315P00100000", inputs=inputs)
    assert res.used_crr is False
    assert res.theo_price == bsm.price(inputs).theo_price


def test_router_degenerate_lattice_falls_back_bsm() -> None:
    """Opted-in routing allows a warned European price on a failed tree."""
    settings = config.GreeksSettings(
        mpmath_dps=30, crr_steps=8, crr_max_steps=8
    )
    router = style_router.StyleAwarePricer(
        settings=settings, allow_european_fallback=True
    )
    bsm = black_scholes.BlackScholesPricer(settings=settings)
    inputs = black_scholes.PricingInputs(
        spot=decimal.Decimal("100"),
        strike=decimal.Decimal("100"),
        time_to_expiry_years=decimal.Decimal("1.0"),
        risk_free_rate=decimal.Decimal("50"),
        volatility=decimal.Decimal("0.0001"),
        right=black_scholes.OptionRight.CALL,
    )
    with pytest.warns(RuntimeWarning, match="European"):
        res = router.price(symbol="AAPL240315C00100000", inputs=inputs)
    assert res.used_crr is False
    assert res.crr_result is None
    assert res.theo_price == bsm.price(inputs).theo_price


def _raise_with_cause(cause: Exception) -> abc.Callable[..., None]:

    def _raise(**_kwargs: object) -> None:
        raise crr_iv_solver.CrrIvSolverError(
            "degenerate lattice",
            last_volatility=decimal.Decimal("0.30"),
            last_residual=decimal.Decimal("0"),
            iterations=1,
        ) from cause

    return _raise


def test_iv_degenerate_falls_back_european_solver(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only lattice degeneracy triggers a European volatility retry.

    Args:
        monkeypatch: Fixture that restores patched methods after the test.
    """
    settings = _settings()
    router = style_router.StyleAwareIvSolver(
        settings=settings, allow_european_fallback=True
    )

    monkeypatch.setattr(
        router._american,
        "solve",
        _raise_with_cause(
            crr_american.LatticeDegeneracyError(
                "CRR no-arb violation: risk-neutral p outside [0, 1]"
            )
        ),
    )
    kwargs = {
        "symbol": "AAPL240315C00100000",
        "spot": decimal.Decimal("100"),
        "strike": decimal.Decimal("100"),
        "time_to_expiry_years": decimal.Decimal("0.5"),
        "risk_free_rate": decimal.Decimal("0.045"),
        "market_price": decimal.Decimal("8.0"),
        "right": black_scholes.OptionRight.CALL,
    }
    with pytest.warns(RuntimeWarning, match="European"):
        res = router.solve(**kwargs)
    assert res is not None
    monkeypatch.setattr(
        router._american,
        "solve",
        _raise_with_cause(ValueError("discrete dividend after expiry")),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(crr_iv_solver.CrrIvSolverError):
            router.solve(**kwargs)
