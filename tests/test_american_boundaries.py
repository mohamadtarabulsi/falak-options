# SPDX-License-Identifier: Apache-2.0
"""Cash stock exhaustion and volatility search boundaries."""

import dataclasses
import decimal

import pytest

from falak_options import black_scholes
from falak_options import crr_american
from falak_options import crr_iv_solver
from falak_options import settings
from falak_options import style_router

_D = decimal.Decimal


@pytest.mark.parametrize("rate", ["-.02", "0", ".1"])
def test_absorbing_stock_at_cash_payment(rate: str) -> None:
    """A first down move exhausts the stock and a first up move pays zero.

    Args:
        rate: Annual rate governing whether to exercise the put at zero.
    """
    controls = settings.GreeksSettings(crr_steps=2)
    put = black_scholes.PricingInputs(
        _D(100), _D(10), _D(1), _D(rate), _D(1), black_scholes.OptionRight.PUT
    )
    price = crr_american.CrrAmericanPricer(settings=controls).price(
        put, discrete_dividends=[(_D(".5"), _D(60))]
    )
    up = _D(".5").sqrt().exp()
    down_probability = (up - (_D(rate) / 2).exp()) / (up - 1 / up)
    # A zero-price stock stays at zero. The American holder chooses the
    # better discount factor for receiving the full strike.
    european = down_probability * put.strike * (-_D(rate)).exp()
    immediate = down_probability * put.strike * (-_D(rate) / 2).exp()
    assert abs(price.european_price - european) < _D("1e-24")
    assert abs(price.theo_price - max(european, immediate)) < _D("1e-24")
    assert price.exercised_early == (_D(rate) > 0)


def test_no_volatility_at_discounted_call_floor() -> None:
    """The option's deterministic price can exceed immediate exercise."""
    terms = black_scholes.PricingInputs(
        _D(100), _D(90), _D(1), _D(".05"), _D(0), black_scholes.OptionRight.CALL
    )
    floor = crr_american.CrrAmericanPricer().price(terms).theo_price
    assert floor > terms.spot - terms.strike
    for price in (floor, _D("14.38")):
        with pytest.raises(ValueError, match="zero-volatility"):
            crr_iv_solver.CrrAmericanIvSolver().solve(
                spot=terms.spot,
                strike=terms.strike,
                time_to_expiry_years=terms.time_to_expiry_years,
                risk_free_rate=terms.risk_free_rate,
                market_price=price,
                right=terms.right,
            )


def test_ambiguous_cash_put_price() -> None:
    """A terminal cash payment can leave a positive deterministic payoff."""
    with pytest.raises(ValueError, match="zero-volatility"):
        crr_iv_solver.CrrAmericanIvSolver().solve(
            spot=_D(100),
            strike=_D(100),
            time_to_expiry_years=_D(1),
            risk_free_rate=_D(0),
            market_price=_D(2),
            right=black_scholes.OptionRight.PUT,
            discrete_dividends=[(_D(1), _D(2))],
        )


def test_upper_limit_unattainable() -> None:
    """A finite tree must not identify volatility at the price ceiling."""
    with pytest.raises(ValueError, match="upper bound"):
        crr_iv_solver.CrrAmericanIvSolver().solve(
            spot=_D(100),
            strike=_D(100),
            time_to_expiry_years=_D(1),
            risk_free_rate=_D(0),
            market_price=_D(100),
            right=black_scholes.OptionRight.PUT,
        )


def test_pricer_cutoff_excluded_from_iv_search() -> None:
    """The search must skip the injected model's deterministic interval."""
    controls = settings.GreeksSettings(min_volatility=_D(".2"))
    model = crr_american.CrrAmericanPricer(settings=controls)
    solver = crr_iv_solver.CrrAmericanIvSolver(pricer=model)
    with pytest.raises(crr_iv_solver.CrrIvSolverError) as caught:
        solver.solve(
            spot=_D(100),
            strike=_D(100),
            time_to_expiry_years=_D(1),
            risk_free_rate=_D(0),
            market_price=_D(".00005"),
            right=black_scholes.OptionRight.CALL,
        )
    assert caught.value.last_volatility > controls.min_volatility


def test_search_controls_can_differ_but_tree_must_match() -> None:
    """Keep custom search tolerances while sharing pricing settings."""
    model = crr_american.CrrAmericanPricer()
    custom = dataclasses.replace(model.settings, crr_iv_xtol=_D(".00001"))
    crr_iv_solver.CrrAmericanIvSolver(pricer=model, settings=custom)
    with pytest.raises(ValueError, match="crr_steps"):
        crr_iv_solver.CrrAmericanIvSolver(
            pricer=model, settings=dataclasses.replace(custom, crr_steps=2)
        )


def test_bracket_below_cutoff_cannot_trigger_fallback() -> None:
    """A configured search cutoff is independent of tree feasibility."""
    controls = settings.GreeksSettings(
        min_volatility=_D(".2"), bisection_vol_high=_D(".2")
    )
    router = style_router.StyleAwareIvSolver(
        settings=controls, allow_european_fallback=True
    )
    with pytest.raises(crr_iv_solver.CrrIvSolverError, match="deterministic"):
        router.solve(
            symbol="ABC",
            spot=_D(100),
            strike=_D(100),
            time_to_expiry_years=_D(1),
            risk_free_rate=_D(0),
            market_price=_D(5),
            right=black_scholes.OptionRight.CALL,
        )
