# SPDX-License-Identifier: Apache-2.0
"""Bounded tree refinement, substitution policy and price diagnostics."""

import dataclasses
import decimal
import pathlib

import pytest

from falak_options import __main__ as cli
from falak_options import black_scholes
from falak_options import crr_american
from falak_options import crr_iv_solver
from falak_options import quote_csv
from falak_options import settings
from falak_options import style_router

_PUT = black_scholes.PricingInputs(
    spot=decimal.Decimal("90"),
    strike=decimal.Decimal("110"),
    time_to_expiry_years=decimal.Decimal(1),
    risk_free_rate=decimal.Decimal(".05"),
    volatility=decimal.Decimal(".004"),
    right=black_scholes.OptionRight.PUT,
)
_AT_MONEY = dataclasses.replace(
    _PUT,
    spot=decimal.Decimal(100),
    strike=decimal.Decimal(100),
    volatility=decimal.Decimal(".2"),
)


def test_immediate_exercise_after_refinement() -> None:
    """A 128-step tree has no valid probability for this low volatility."""
    value = style_router.StyleAwarePricer().price(symbol="ABC", inputs=_PUT)
    assert value.used_crr
    assert value.crr_result.steps == 256
    assert value.crr_result.theo_price == 20
    assert value.crr_result.european_price < 15
    assert value.crr_result.price_change is None


@pytest.mark.parametrize("allow", [False, True])
def test_never_substitute_below_intrinsic(allow: bool) -> None:
    """The European price of this put would violate immediate exercise."""
    router = style_router.StyleAwarePricer(
        settings=settings.GreeksSettings(crr_max_steps=128),
        allow_european_fallback=allow,
    )
    with pytest.raises(crr_american.LatticeDegeneracyError):
        router.price(symbol="ABC", inputs=_PUT)


def test_default_refuses_even_bounded_substitution() -> None:
    """The caller must deliberately permit a European price."""
    router = style_router.StyleAwarePricer(
        settings=settings.GreeksSettings(crr_max_steps=128)
    )
    call = dataclasses.replace(_PUT, right=black_scholes.OptionRight.CALL)
    with pytest.raises(crr_american.LatticeDegeneracyError):
        router.price(symbol="ABC", inputs=call)


def test_price_change_at_non_power_of_two_cap() -> None:
    """Compare the actual final two depths, including a shorter last jump."""
    controls = settings.GreeksSettings(crr_steps=8, crr_max_steps=15)
    previous = crr_american.CrrAmericanPricer(settings=controls).price(
        _AT_MONEY
    )
    checked = dataclasses.replace(
        controls, crr_price_tolerance=decimal.Decimal(1)
    )
    result = crr_american.CrrAmericanPricer(settings=checked).price(_AT_MONEY)
    assert result.steps == 15
    assert result.price_change > 0
    actual_change = abs(result.theo_price - previous.theo_price)
    assert abs(result.price_change - actual_change) < decimal.Decimal("1e-24")


def test_convergence_failure_propagates() -> None:
    """A failed accuracy check never authorizes a European retry."""
    controls = settings.GreeksSettings(
        crr_steps=8,
        crr_max_steps=16,
        crr_price_tolerance=decimal.Decimal("1e-10"),
    )
    router = style_router.StyleAwarePricer(
        settings=controls, allow_european_fallback=True
    )
    with pytest.raises(crr_american.LatticeConvergenceError):
        router.price(symbol="ABC", inputs=_AT_MONEY)


@pytest.mark.parametrize("tolerance", ["0", "-1", "NaN", "Infinity"])
def test_invalid_tolerance(tolerance: str) -> None:
    """A price comparison requires a finite, positive tolerance."""
    with pytest.raises(ValueError, match="crr_price_tolerance"):
        settings.GreeksSettings(crr_price_tolerance=decimal.Decimal(tolerance))


def test_recover_volatility_below_initial_tree_limit() -> None:
    """The volatility search can access contracts requiring refinement."""
    controls = settings.GreeksSettings(
        crr_price_tolerance=decimal.Decimal(".01")
    )
    call = dataclasses.replace(
        _PUT,
        spot=decimal.Decimal(100),
        strike=decimal.Decimal("105.15"),
        right=black_scholes.OptionRight.CALL,
    )
    result = crr_american.CrrAmericanPricer(settings=controls).price(call)
    assert result.steps == 512
    solved = crr_iv_solver.CrrAmericanIvSolver(settings=controls).solve(
        spot=call.spot,
        strike=call.strike,
        right=call.right,
        time_to_expiry_years=call.time_to_expiry_years,
        risk_free_rate=call.risk_free_rate,
        market_price=result.theo_price,
    )
    assert (
        abs(solved.implied_volatility - call.volatility) <= controls.crr_iv_xtol
    )
    assert solved.residual <= controls.crr_iv_price_tol


@pytest.mark.parametrize("price", [19, 20])
def test_iv_requires_price_above_exercise(price: int) -> None:
    """Below exercise a quote is invalid, and at exercise IV is ambiguous."""
    with pytest.raises(ValueError, match="intrinsic"):
        crr_iv_solver.CrrAmericanIvSolver().solve(
            spot=_PUT.spot,
            strike=_PUT.strike,
            right=_PUT.right,
            time_to_expiry_years=_PUT.time_to_expiry_years,
            risk_free_rate=_PUT.risk_free_rate,
            market_price=decimal.Decimal(price),
        )


def test_iv_respects_accuracy_requirements() -> None:
    """An insufficient budget during inversion cannot trigger substitution."""
    controls = settings.GreeksSettings(
        crr_steps=8, crr_max_steps=8, crr_price_tolerance=decimal.Decimal(".1")
    )
    router = style_router.StyleAwareIvSolver(
        settings=controls, allow_european_fallback=True
    )
    with pytest.raises(crr_iv_solver.CrrIvSolverError) as failure:
        router.solve(
            symbol="ABC",
            spot=_AT_MONEY.spot,
            strike=_AT_MONEY.strike,
            right=_AT_MONEY.right,
            time_to_expiry_years=_AT_MONEY.time_to_expiry_years,
            risk_free_rate=_AT_MONEY.risk_free_rate,
            market_price=decimal.Decimal(6),
        )
    assert isinstance(
        failure.value.__cause__, crr_american.LatticeConvergenceError
    )


def test_csv_controls(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The CLI and API reject an unverified result if only one depth works."""
    path = tmp_path / "quotes.csv"
    path.write_text(
        "style,right,spot,strike,time_to_expiry_years,"
        "risk_free_rate,volatility,dividend_yield\n"
        "American,P,90,110,1,.05,.004,0\n",
        encoding="utf-8",
    )
    output = tmp_path / "prices.csv"
    settings_args = settings.GreeksSettings(
        crr_max_steps=256, crr_price_tolerance=decimal.Decimal(".01")
    )
    with pytest.raises(ValueError, match="line 2"):
        quote_csv.price_csv(path, settings=settings_args)
    arguments = [
        str(path),
        "--steps",
        "128",
        "--price-tolerance",
        ".01",
        "--output",
        str(output),
        "--max-steps",
    ]
    with pytest.raises(SystemExit) as failure:
        cli.main([*arguments, "256"])
    assert failure.value.code == 2
    assert "line 2" in capsys.readouterr().err
    assert not output.exists()
    cli.main([*arguments, "512"])
    assert (
        output.read_text(encoding="utf-8") == "line,price_per_unit\n2,20.0000\n"
    )


def test_first_step_dividend_uses_an_extended_grid() -> None:
    """A day-one payment can push both first-step nodes below the grid."""
    put = dataclasses.replace(_AT_MONEY, risk_free_rate=decimal.Decimal(0))
    controls = settings.GreeksSettings(crr_steps=512)
    schedule = [(decimal.Decimal(1) / 365, decimal.Decimal(2))]
    result = crr_american.CrrAmericanPricer(settings=controls).price(
        put, discrete_dividends=schedule
    )
    # At zero rates a put need not exercise early. Integrating the European
    # value over the lognormal stock price just before payment gives this
    # reference. The tree still rounds the ex-date to the nearest step.
    reference = decimal.Decimal("8.9264166059961")
    assert abs(result.theo_price - reference) < decimal.Decimal(".01")
    assert result.theo_price == result.european_price


@pytest.mark.parametrize(
    "volatility,reference",
    [(".001", "0.03909855007876"), (".004", "0.15639410255777")],
)
def test_low_volatility_cash_grid(volatility: str, reference: str) -> None:
    """Compare a narrow tree with integration over the pre-payment spot."""
    put = dataclasses.replace(
        _AT_MONEY,
        strike=decimal.Decimal(98),
        risk_free_rate=decimal.Decimal(0),
        volatility=decimal.Decimal(volatility),
    )
    controls = settings.GreeksSettings(crr_steps=1024)
    schedule = [(decimal.Decimal(1) / 365, decimal.Decimal(2))]
    result = crr_american.CrrAmericanPricer(settings=controls).price(
        put, discrete_dividends=schedule
    )
    # At zero rates the option can wait until expiry. The references use
    # Gauss-Hermite integration of the post-payment Black-Scholes put.
    assert abs(
        result.theo_price - decimal.Decimal(reference)
    ) < decimal.Decimal(".0001")


@pytest.mark.parametrize("amount", [2, 20])
def test_recover_low_volatility_with_cash(amount: int) -> None:
    """The low endpoint of the search needs a wider grid than the root.

    Args:
        amount: Cash per share. At 20 the default IV floor cannot fit.
    """
    put = dataclasses.replace(
        _AT_MONEY,
        strike=decimal.Decimal(100 - amount),
        risk_free_rate=decimal.Decimal(0),
        volatility=decimal.Decimal(".001"),
    )
    schedule = [(decimal.Decimal(1) / 365, decimal.Decimal(amount))]
    price = crr_american.CrrAmericanPricer().price(
        put, discrete_dividends=schedule
    )
    controls = settings.GreeksSettings(crr_iv_price_tol=decimal.Decimal("1e-6"))
    result = crr_iv_solver.CrrAmericanIvSolver(settings=controls).solve(
        spot=put.spot,
        strike=put.strike,
        right=put.right,
        time_to_expiry_years=put.time_to_expiry_years,
        risk_free_rate=put.risk_free_rate,
        market_price=price.theo_price,
        discrete_dividends=schedule,
    )
    assert result.residual <= controls.crr_iv_price_tol
    # Node interpolation can give multiple nearby roots. Check recovery
    # within 0.5% of the input volatility as well as the price residual.
    assert abs(
        result.implied_volatility / put.volatility - 1
    ) < decimal.Decimal(".005")


def test_oversized_cash_grid_rejected_before_allocation() -> None:
    """Fail if the drop cannot fit, unless paid directly at expiry."""
    put = dataclasses.replace(
        _AT_MONEY,
        strike=decimal.Decimal(98),
        risk_free_rate=decimal.Decimal(0),
        volatility=decimal.Decimal(".000001"),
    )
    pricer = crr_american.CrrAmericanPricer()
    with pytest.raises(
        crr_american.LatticeConvergenceError, match="grid limit"
    ):
        pricer.price(
            put,
            discrete_dividends=[(decimal.Decimal(1) / 365, decimal.Decimal(2))],
        )
    result = pricer.price(
        put, discrete_dividends=[(decimal.Decimal(1), decimal.Decimal(2))]
    )
    assert result.theo_price > 0


@pytest.mark.parametrize("payment_time", [".5", "2"])
def test_iv_rejects_mixed_dividends(payment_time: str) -> None:
    """Reject a nonzero yield even when the sole payment is after expiry.

    Args:
        payment_time: Years to the cash payment.
    """
    with pytest.raises(ValueError, match="double-count"):
        crr_iv_solver.CrrAmericanIvSolver().solve(
            spot=_AT_MONEY.spot,
            strike=_AT_MONEY.strike,
            right=_AT_MONEY.right,
            time_to_expiry_years=_AT_MONEY.time_to_expiry_years,
            risk_free_rate=_AT_MONEY.risk_free_rate,
            market_price=decimal.Decimal(8),
            dividend_yield=decimal.Decimal(".02"),
            discrete_dividends=[
                (decimal.Decimal(payment_time), decimal.Decimal(1))
            ],
        )
