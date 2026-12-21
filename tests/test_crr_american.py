# SPDX-License-Identifier: Apache-2.0
"""American exercise, binomial convergence and cash dividends."""

from __future__ import annotations

import decimal
import re

import pytest

from falak_options import black_scholes, crr_american
from falak_options import settings as config

_DIVIDEND_TOL = decimal.Decimal("0.03")


def _settings(steps: int = 2000) -> config.GreeksSettings:
    return config.GreeksSettings(
        mpmath_dps=30, crr_steps=steps, crr_max_steps=8000
    )


def _quarterly_call() -> black_scholes.PricingInputs:
    return black_scholes.PricingInputs(
        spot=decimal.Decimal("100"),
        strike=decimal.Decimal("100"),
        time_to_expiry_years=decimal.Decimal("0.25"),
        risk_free_rate=decimal.Decimal("0.05"),
        volatility=decimal.Decimal("0.25"),
        right=black_scholes.OptionRight.CALL,
    )


def test_crr_deep_itm_put_geq_bsm() -> None:
    """Early exercise adds value to a deep in-the-money put."""
    pricer = crr_american.CrrAmericanPricer(settings=_settings())
    inputs = black_scholes.PricingInputs(
        spot=decimal.Decimal("70"),
        strike=decimal.Decimal("100"),
        time_to_expiry_years=decimal.Decimal("45") / decimal.Decimal("252"),
        risk_free_rate=decimal.Decimal("0.045"),
        volatility=decimal.Decimal("0.30"),
        right=black_scholes.OptionRight.PUT,
    )
    res = pricer.price(inputs)
    assert isinstance(res, crr_american.CrrResult)
    assert res.theo_price >= res.european_price
    assert res.early_exercise_premium > decimal.Decimal("0")
    assert res.exercised_early is True


def test_two_step_put_discounts_early_exercise() -> None:
    """Check a tree where exercise at the first down node is optimal."""
    pricer = crr_american.CrrAmericanPricer(settings=_settings(steps=2))
    inputs = black_scholes.PricingInputs(
        spot=decimal.Decimal(100),
        strike=decimal.Decimal(100),
        time_to_expiry_years=decimal.Decimal(2),
        risk_free_rate=decimal.Decimal("1.1").ln(),
        volatility=decimal.Decimal("1.25").ln(),
        right=black_scholes.OptionRight.PUT,
    )
    # Annual up and down factors of 1.25 and 0.8 imply p(down) = 1/3.
    # At 80, exercise pays 20 and holding pays 36 / (3 * 1.1). At 125,
    # both terminal payoffs are zero. Discount the first payment once.
    result = pricer.price(inputs)
    expected = decimal.Decimal(200) / 33
    assert result.exercised_early
    assert abs(result.theo_price - expected) < decimal.Decimal("1e-20")


def test_crr_converges_to_bsm_european_limit() -> None:
    """A call without dividends approaches its European value."""
    settings = _settings(steps=2000)
    crr = crr_american.CrrAmericanPricer(settings=settings)
    bsm = black_scholes.BlackScholesPricer(settings=settings)
    inputs = black_scholes.PricingInputs(
        spot=decimal.Decimal("100"),
        strike=decimal.Decimal("100"),
        time_to_expiry_years=decimal.Decimal("0.5"),
        risk_free_rate=decimal.Decimal("0.05"),
        volatility=decimal.Decimal("0.20"),
        right=black_scholes.OptionRight.CALL,
        dividend_yield=decimal.Decimal("0"),
    )
    res = crr.price(inputs)
    bsm_price = bsm.price(inputs).theo_price
    rel = abs(res.theo_price - bsm_price) / bsm_price
    assert rel < decimal.Decimal("1e-3")
    assert res.early_exercise_premium == decimal.Decimal("0")


def test_crr_no_arb_lattice_guard() -> None:
    """An invalid risk-neutral probability rules out the lattice."""
    settings = config.GreeksSettings(
        mpmath_dps=30, crr_steps=8, crr_max_steps=8
    )
    pricer = crr_american.CrrAmericanPricer(settings=settings)
    inputs = black_scholes.PricingInputs(
        spot=decimal.Decimal("100"),
        strike=decimal.Decimal("100"),
        time_to_expiry_years=decimal.Decimal("1.0"),
        risk_free_rate=decimal.Decimal("50"),
        volatility=decimal.Decimal("0.0001"),
        right=black_scholes.OptionRight.CALL,
    )
    with pytest.raises(ValueError):
        pricer.price(inputs)


def test_crr_zero_vol_short_circuit() -> None:
    """Expiry and zero volatility both bypass the lattice."""
    pricer = crr_american.CrrAmericanPricer(settings=_settings())
    bsm = black_scholes.BlackScholesPricer(settings=_settings())
    zero_vol = black_scholes.PricingInputs(
        spot=decimal.Decimal("90"),
        strike=decimal.Decimal("100"),
        time_to_expiry_years=decimal.Decimal("0.25"),
        risk_free_rate=decimal.Decimal("0.045"),
        volatility=decimal.Decimal("0"),
        right=black_scholes.OptionRight.PUT,
    )
    res = pricer.price(zero_vol)
    bsm_put = bsm.price(zero_vol).theo_price
    assert res.theo_price == decimal.Decimal("10")
    assert res.european_price == bsm_put
    with decimal.localcontext(prec=30):
        assert res.early_exercise_premium == res.theo_price - bsm_put
    assert res.exercised_early
    assert res.steps == 0
    at_expiry = black_scholes.PricingInputs(
        spot=decimal.Decimal("110"),
        strike=decimal.Decimal("100"),
        time_to_expiry_years=decimal.Decimal("0"),
        risk_free_rate=decimal.Decimal("0.045"),
        volatility=decimal.Decimal("0.30"),
        right=black_scholes.OptionRight.CALL,
    )
    res2 = pricer.price(at_expiry)
    assert res2.theo_price == decimal.Decimal("10")
    assert res2.european_price == res2.theo_price
    assert res2.steps == 0


def test_near_zero_vol_preserves_european_and_intrinsic_floors() -> None:
    """Tiny volatility preserves the exercise and European value floors."""
    settings = _settings()
    pricer = crr_american.CrrAmericanPricer(settings=settings)
    bsm = black_scholes.BlackScholesPricer(settings=settings)
    inputs = black_scholes.PricingInputs(
        spot=decimal.Decimal("70"),
        strike=decimal.Decimal("100"),
        time_to_expiry_years=decimal.Decimal("1.0"),
        risk_free_rate=decimal.Decimal("0.05"),
        volatility=decimal.Decimal("1e-9"),
        right=black_scholes.OptionRight.PUT,
        dividend_yield=decimal.Decimal("0.02"),
    )
    res = pricer.price(inputs)
    bsm_floor = bsm.price(inputs).theo_price
    assert res.steps == 0
    assert res.exercised_early
    assert res.theo_price == decimal.Decimal("30")
    assert res.european_price == bsm_floor
    with decimal.localcontext(prec=30):
        assert res.early_exercise_premium == res.theo_price - bsm_floor
    call_inputs = black_scholes.PricingInputs(
        spot=decimal.Decimal("130"),
        strike=decimal.Decimal("100"),
        time_to_expiry_years=decimal.Decimal("1.0"),
        risk_free_rate=decimal.Decimal("0.05"),
        volatility=decimal.Decimal("1e-9"),
        right=black_scholes.OptionRight.CALL,
        dividend_yield=decimal.Decimal("0.02"),
    )
    call_res = pricer.price(call_inputs)
    call_floor = bsm.price(call_inputs).theo_price
    assert call_res.theo_price == call_floor
    assert call_res.european_price == call_floor
    assert call_res.steps == 0


def test_american_never_below_european() -> None:
    """The right to exercise early cannot reduce the option value."""
    pricer = crr_american.CrrAmericanPricer(settings=config.GreeksSettings())
    inputs = black_scholes.PricingInputs(
        spot=decimal.Decimal("100"),
        strike=decimal.Decimal("100"),
        time_to_expiry_years=decimal.Decimal("1"),
        risk_free_rate=decimal.Decimal("0.05"),
        volatility=decimal.Decimal("0.30"),
        right=black_scholes.OptionRight.CALL,
        dividend_yield=decimal.Decimal("0"),
    )
    res = pricer.price(inputs)
    assert res.steps == 128
    assert res.theo_price >= res.european_price
    assert res.early_exercise_premium >= decimal.Decimal("0")
    assert res.theo_price == res.european_price
    assert res.early_exercise_premium == decimal.Decimal("0")
    put = pricer.price(
        black_scholes.PricingInputs(
            spot=decimal.Decimal("70"),
            strike=decimal.Decimal("100"),
            time_to_expiry_years=decimal.Decimal("45") / decimal.Decimal("252"),
            risk_free_rate=decimal.Decimal("0.045"),
            volatility=decimal.Decimal("0.30"),
            right=black_scholes.OptionRight.PUT,
        )
    )
    assert put.theo_price > put.european_price
    assert put.early_exercise_premium > decimal.Decimal("0")


def test_dividend_call_captures_ex_date_drop() -> None:
    """A cash dividend creates a premium for exercise before the ex-date."""
    pricer = crr_american.CrrAmericanPricer(settings=config.GreeksSettings())
    inputs = _quarterly_call()
    res = pricer.price(
        inputs,
        discrete_dividends=(
            (decimal.Decimal("0.20"), decimal.Decimal("3.00")),
        ),
    )
    assert res.steps == 128
    assert abs(res.theo_price - decimal.Decimal("5.0874")) < _DIVIDEND_TOL
    assert abs(res.european_price - decimal.Decimal("4.1809")) < _DIVIDEND_TOL
    assert res.early_exercise_premium > decimal.Decimal("0.8")
    assert res.exercised_early is True
    smear = pricer.price(
        black_scholes.PricingInputs(
            spot=decimal.Decimal("100"),
            strike=decimal.Decimal("100"),
            time_to_expiry_years=decimal.Decimal("0.25"),
            risk_free_rate=decimal.Decimal("0.05"),
            volatility=decimal.Decimal("0.25"),
            right=black_scholes.OptionRight.CALL,
            dividend_yield=decimal.Decimal("0.12"),
        )
    )
    assert res.theo_price - smear.theo_price > decimal.Decimal("0.75")


def test_dividend_put_matches_spot_drop() -> None:
    """The put price reflects the stock price drop on the ex-date."""
    pricer = crr_american.CrrAmericanPricer(settings=config.GreeksSettings())
    res = pricer.price(
        black_scholes.PricingInputs(
            spot=decimal.Decimal("100"),
            strike=decimal.Decimal("100"),
            time_to_expiry_years=decimal.Decimal(30) / decimal.Decimal(365),
            risk_free_rate=decimal.Decimal("0.045"),
            volatility=decimal.Decimal("0.22"),
            right=black_scholes.OptionRight.PUT,
        ),
        discrete_dividends=(
            (
                decimal.Decimal(15) / decimal.Decimal(365),
                decimal.Decimal("0.60"),
            ),
        ),
    )
    assert abs(res.theo_price - decimal.Decimal("2.6575")) < _DIVIDEND_TOL
    assert res.theo_price >= res.european_price
    assert res.early_exercise_premium >= decimal.Decimal("0")


def test_discrete_dividend_multi_dividend_year_horizon() -> None:
    """A one-year call includes all four quarterly cash payments."""
    pricer = crr_american.CrrAmericanPricer(settings=config.GreeksSettings())
    divs = tuple(
        (
            (decimal.Decimal(t), decimal.Decimal("0.60"))
            for t in ("0.10", "0.35", "0.60", "0.85")
        )
    )
    res = pricer.price(
        black_scholes.PricingInputs(
            spot=decimal.Decimal("100"),
            strike=decimal.Decimal("100"),
            time_to_expiry_years=decimal.Decimal("1.0"),
            risk_free_rate=decimal.Decimal("0.045"),
            volatility=decimal.Decimal("0.25"),
            right=black_scholes.OptionRight.CALL,
        ),
        discrete_dividends=divs,
    )
    assert abs(res.theo_price - decimal.Decimal("10.7838")) < decimal.Decimal(
        "0.08"
    )


def test_dividend_call_beats_blind_bsm() -> None:
    """Including the cash dividend lowers the call price in this example."""
    settings = config.GreeksSettings()
    pricer = crr_american.CrrAmericanPricer(settings=settings)
    bsm = black_scholes.BlackScholesPricer(settings=settings)
    inputs = _quarterly_call()
    res = pricer.price(
        inputs,
        discrete_dividends=(
            (decimal.Decimal("0.20"), decimal.Decimal("3.00")),
        ),
    )
    dividend_blind_bsm = bsm.price(inputs).theo_price
    assert res.theo_price < dividend_blind_bsm - decimal.Decimal("0.4")


def test_discrete_dividend_double_count_refused() -> None:
    """Combining a yield and cash schedule would count dividends twice."""
    pricer = crr_american.CrrAmericanPricer(settings=config.GreeksSettings())
    inputs = black_scholes.PricingInputs(
        spot=decimal.Decimal("100"),
        strike=decimal.Decimal("100"),
        time_to_expiry_years=decimal.Decimal("0.25"),
        risk_free_rate=decimal.Decimal("0.05"),
        volatility=decimal.Decimal("0.25"),
        right=black_scholes.OptionRight.CALL,
        dividend_yield=decimal.Decimal("0.02"),
    )
    with pytest.raises(ValueError, match="double-count"):
        pricer.price(
            inputs,
            discrete_dividends=(
                (decimal.Decimal("0.20"), decimal.Decimal("3.00")),
            ),
        )


def test_discrete_dividend_schedule_validation_fails_closed() -> None:
    """Malformed dividends are rejected before lattice construction."""
    pricer = crr_american.CrrAmericanPricer(settings=config.GreeksSettings())
    inputs = _quarterly_call()
    with pytest.raises(ValueError, match="ex-time"):
        pricer.price(
            inputs,
            discrete_dividends=((decimal.Decimal("0"), decimal.Decimal("1")),),
        )
    with pytest.raises(ValueError, match="amount"):
        pricer.price(
            inputs,
            discrete_dividends=(
                (decimal.Decimal("0.1"), decimal.Decimal("0")),
            ),
        )
    with pytest.raises(ValueError, match="spot"):
        pricer.price(
            inputs,
            discrete_dividends=(
                (decimal.Decimal("0.1"), decimal.Decimal("100")),
            ),
        )
    with pytest.raises(TypeError, match="Decimal"):
        pricer.price(inputs, discrete_dividends=((0.1, decimal.Decimal("1")),))


def test_dividend_beyond_expiry_ignored() -> None:
    """Cash payments after expiry leave the price unchanged."""
    pricer = crr_american.CrrAmericanPricer(settings=config.GreeksSettings())
    inputs = _quarterly_call()
    with_future_div = pricer.price(
        inputs,
        discrete_dividends=(
            (decimal.Decimal("0.30"), decimal.Decimal("3.00")),
        ),
    )
    plain = pricer.price(inputs)
    assert with_future_div == plain


def test_zero_vol_dividend_bound_conservative() -> None:
    """Immediate exercise protects the put value at tiny volatility."""
    pricer = crr_american.CrrAmericanPricer(settings=config.GreeksSettings())
    res = pricer.price(
        black_scholes.PricingInputs(
            spot=decimal.Decimal("70"),
            strike=decimal.Decimal("100"),
            time_to_expiry_years=decimal.Decimal("1.0"),
            risk_free_rate=decimal.Decimal("0.05"),
            volatility=decimal.Decimal("1e-9"),
            right=black_scholes.OptionRight.PUT,
        ),
        discrete_dividends=((decimal.Decimal("0.5"), decimal.Decimal("2.00")),),
    )
    assert res.steps == 0
    assert res.theo_price == decimal.Decimal("30")
    assert res.european_price < decimal.Decimal("30")
    with decimal.localcontext(prec=30):
        assert res.early_exercise_premium == res.theo_price - res.european_price
    assert res.exercised_early is True


def test_docstring_cites_configured_step_default() -> None:
    """The documented tree depth matches the default settings."""
    doc = crr_american.__doc__ or ""
    cited = re.findall("crr_steps=(\\d+)", doc)
    assert cited, "docstring must cite the configured crr_steps default"
    shipped = config.GreeksSettings().crr_steps
    non_oracle = [int(c) for c in cited if int(c) != 2000]
    assert non_oracle, "docstring must cite the configured default explicitly"
    assert all(c == shipped for c in non_oracle)
