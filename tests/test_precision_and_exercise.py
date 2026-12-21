# SPDX-License-Identifier: Apache-2.0
"""Regression tests for precision, exercise policy and spread totals."""

import dataclasses
import decimal
import enum
from concurrent import futures

import mpmath
import pytest

from falak_options import (
    black_scholes,
    crr_american,
    crr_iv_solver,
    settings,
    spread_greeks,
    style_router,
)


def _contract() -> black_scholes.PricingInputs:
    return black_scholes.PricingInputs(
        spot=decimal.Decimal(100),
        strike=decimal.Decimal(100),
        time_to_expiry_years=decimal.Decimal(1),
        risk_free_rate=decimal.Decimal("0.50"),
        volatility=decimal.Decimal("0.30"),
        right=black_scholes.OptionRight.CALL,
    )


def test_infeasible_tree_restarts_entire_iv_search_or_fails() -> None:
    """A one-step tree needs sigma >= 0.5 at this carry and maturity."""
    controls = settings.GreeksSettings(
        crr_steps=1, crr_max_steps=1, bisection_vol_high=decimal.Decimal("0.4")
    )
    contract = _contract()
    reference = black_scholes.BlackScholesPricer().price(contract)
    quote = dict(
        spot=contract.spot,
        strike=contract.strike,
        time_to_expiry_years=contract.time_to_expiry_years,
        risk_free_rate=contract.risk_free_rate,
        market_price=reference.theo_price,
        right=contract.right,
    )
    solver = crr_iv_solver.CrrAmericanIvSolver(settings=controls)
    with pytest.raises(crr_iv_solver.CrrIvSolverError) as caught:
        solver.solve(**quote)
    assert isinstance(
        caught.value.__cause__, crr_american.LatticeDegeneracyError
    )
    with pytest.raises(crr_iv_solver.CrrIvSolverError):
        style_router.StyleAwareIvSolver(settings=controls).solve(
            symbol="ABC", **quote
        )
    router = style_router.StyleAwareIvSolver(
        settings=controls, allow_european_fallback=True
    )
    with pytest.warns(RuntimeWarning, match="European"):
        result = router.solve(symbol="ABC", **quote)
    assert abs(
        result.implied_volatility - contract.volatility
    ) < decimal.Decimal("1e-7")
    schedule = ((decimal.Decimal(".5"), decimal.Decimal(1)),)
    with pytest.raises(crr_iv_solver.CrrIvSolverError):
        router.solve(symbol="ABC", discrete_dividends=schedule, **quote)


@pytest.mark.parametrize("strike", [100, 105])
def test_short_pairs_and_signed_higher_order_greeks(strike: int) -> None:
    """Both short pair types are distinct from the long classifications.

    Args:
        strike: Strike of the second leg.
    """
    call = _contract()
    put = dataclasses.replace(
        call,
        strike=decimal.Decimal(strike),
        right=black_scholes.OptionRight.PUT,
    )
    legs = (spread_greeks.SpreadLeg(call, -2), spread_greeks.SpreadLeg(put, -1))
    result = spread_greeks.SpreadGreeksCalculator().compute(legs)
    assert result.spread_type == spread_greeks.SpreadType.CUSTOM
    first, second = result.leg_greeks
    with decimal.localcontext(prec=60):
        assert result.net_vanna == -2 * first.vanna - second.vanna
        assert result.net_charm == -2 * first.charm - second.charm


def test_equal_rights_across_enums_form_a_vertical() -> None:
    """Deserialized rights with identical values have identical semantics."""

    class _OtherRight(enum.StrEnum):
        CALL = "C"

    lower = _contract()
    higher = dataclasses.replace(
        lower, right=_OtherRight.CALL, strike=decimal.Decimal(120)
    )
    legs = (
        spread_greeks.SpreadLeg(lower, 1),
        spread_greeks.SpreadLeg(higher, -1),
    )
    assert (
        spread_greeks.SpreadGreeksCalculator.classify(legs)
        == spread_greeks.SpreadType.VERTICAL
    )


def test_pricing_preserves_precision_across_threads() -> None:
    """Thread scheduling and unrelated math contexts cannot change prices."""

    def price(digits: int) -> decimal.Decimal:
        """Price the common contract at a thread-specific precision.

        Args:
            digits: Working precision in decimal digits.

        Returns:
            The contract price at the requested precision.
        """
        controls = settings.GreeksSettings(mpmath_dps=digits)
        pricer = black_scholes.BlackScholesPricer(settings=controls)
        return pricer.price(_contract()).theo_price

    previous = mpmath.mp.dps
    expected = {digits: price(digits) for digits in (20, 60)}
    assert expected[20] != expected[60]
    precisions = [20, 60] * 15
    with futures.ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(price, precisions))
    assert results == [expected[digits] for digits in precisions]
    assert mpmath.mp.dps == previous


def test_settings_ignore_ambient_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Numerical controls come from explicit arguments only.

    Args:
        monkeypatch: Isolated process environment.
    """
    monkeypatch.setenv("GREEKS_CRR_STEPS", "42")
    assert settings.GreeksSettings().crr_steps == 128
    assert settings.GreeksSettings(crr_steps=32).crr_steps == 32


def test_zero_volatility_exercise_before_cash_payment() -> None:
    """The last moment before the cash payment can dominate both endpoints."""
    contract = dataclasses.replace(
        _contract(),
        risk_free_rate=decimal.Decimal(".05"),
        volatility=decimal.Decimal(0),
    )
    when = decimal.Decimal(".50")
    schedule = ((when, decimal.Decimal(10)),)
    price = crr_american.CrrAmericanPricer().price(
        contract, discrete_dividends=schedule
    )
    with decimal.localcontext(prec=30):
        discount = (-when * contract.risk_free_rate).exp()
        assert price.theo_price == contract.spot - contract.strike * discount
    assert price.european_price == 0
    assert price.exercised_early


@pytest.mark.parametrize("american", [False, True])
def test_expired_quotes_cannot_identify_volatility(american: bool) -> None:
    """No solver can infer volatility from intrinsic value at expiry.

    Args:
        american: Whether to exercise the lattice solver.
    """
    solver = style_router.StyleAwareIvSolver(enabled=american)
    with pytest.raises(ValueError, match="expiration"):
        solver.solve(
            symbol="ABC",
            spot=decimal.Decimal(100),
            strike=decimal.Decimal(100),
            time_to_expiry_years=decimal.Decimal(0),
            risk_free_rate=decimal.Decimal(".05"),
            right=black_scholes.OptionRight.CALL,
            market_price=decimal.Decimal(0),
        )


@pytest.mark.parametrize("american", [False, True])
def test_negative_rates_allow_put_quotes_above_strike(american: bool) -> None:
    """A negative rate can make the discounted strike exceed face value.

    Args:
        american: Whether to exercise the lattice solver.
    """
    contract = dataclasses.replace(
        _contract(),
        risk_free_rate=decimal.Decimal("-.1"),
        time_to_expiry_years=decimal.Decimal(8),
        right=black_scholes.OptionRight.PUT,
        volatility=decimal.Decimal(".25"),
    )
    quote = black_scholes.BlackScholesPricer().price(contract).theo_price
    assert quote > contract.strike
    result = style_router.StyleAwareIvSolver(enabled=american).solve(
        symbol="ABC",
        spot=contract.spot,
        strike=contract.strike,
        time_to_expiry_years=contract.time_to_expiry_years,
        risk_free_rate=contract.risk_free_rate,
        right=contract.right,
        market_price=quote,
    )
    error = abs(result.implied_volatility - contract.volatility)
    assert error < decimal.Decimal("1e-5")


def test_exercise_premium_excludes_lattice_error() -> None:
    """A non-dividend call at positive rates has no exercise premium."""
    contract = dataclasses.replace(
        _contract(),
        strike=decimal.Decimal(101),
        risk_free_rate=decimal.Decimal(".05"),
        volatility=decimal.Decimal(".2"),
    )
    result = crr_american.CrrAmericanPricer().price(contract)
    assert result.early_exercise_premium == 0
    assert result.theo_price == result.european_price
    assert not result.exercised_early


def test_dividends_cannot_exhaust_spot() -> None:
    """Validate all dividends jointly and cap the stock loss per node."""
    contract = dataclasses.replace(
        _contract(),
        right=black_scholes.OptionRight.PUT,
        risk_free_rate=decimal.Decimal(0),
    )
    schedule = ((decimal.Decimal(1), decimal.Decimal(60)),)
    pricer = crr_american.CrrAmericanPricer()
    with pytest.raises(ValueError, match="present value"):
        pricer.price(contract, discrete_dividends=schedule * 2)
    result = pricer.price(contract, discrete_dividends=schedule)
    assert result.theo_price <= contract.strike
