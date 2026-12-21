# SPDX-License-Identifier: Apache-2.0
"""Numerical regressions for short maturities and low-vega premiums."""

import decimal

import pytest

from falak_options import black_scholes
from falak_options import iv_solver
from falak_options import iv_vec
from falak_options import settings

_D = decimal.Decimal
_RIGHT = black_scholes.OptionRight


def test_expiry_preserves_strike_difference() -> None:
    """The expiry payoff must use the sign of the unrounded spread."""
    pricer = black_scholes.BlackScholesPricer(
        settings=settings.GreeksSettings(mpmath_dps=15)
    )
    inputs = black_scholes.PricingInputs(
        _D(100), _D("99.99999999999999"), _D(0), _D(0), _D(".2"), _RIGHT.CALL
    )
    result = pricer.price(inputs)
    assert result.theo_price == _D("1e-14")
    assert result.delta == 1


@pytest.mark.parametrize("right", [_RIGHT.CALL, _RIGHT.PUT])
def test_small_total_volatility(right: black_scholes.OptionRight) -> None:
    """Check the short-time ATM limit at minimum configured precision.

    Args:
        right: Contract type, with identical price and vega at zero carry.
    """
    pricer = black_scholes.BlackScholesPricer(
        settings=settings.GreeksSettings(mpmath_dps=15)
    )
    inputs = black_scholes.PricingInputs(
        _D(100), _D(100), _D("1e-10"), _D(0), _D("1e-7"), right
    )
    result = pricer.price(inputs)
    # Linearizing Phi around zero costs less than 1e-24 in relative
    # error at sigma * sqrt(T) = 1e-12.
    density = _D("0.39894228040143267794")
    expected_vega = inputs.spot * _D("1e-5") * density
    expected_price = expected_vega * inputs.volatility
    assert abs(result.theo_price / expected_price - 1) < _D("1e-14")
    assert abs(result.vega / expected_vega - 1) < _D("1e-14")


def test_discounted_floor_cannot_imply_positive_volatility() -> None:
    """A deterministic price must round exactly like the solver's bound."""
    inputs = black_scholes.PricingInputs(
        _D(100), _D(56), _D(".5"), _D(".042"), _D(0), _RIGHT.CALL, _D(".019")
    )
    price = black_scholes.BlackScholesPricer().price(inputs).theo_price
    with pytest.raises(ValueError, match="European bounds"):
        iv_solver.IVSolver().solve(
            spot=inputs.spot,
            strike=inputs.strike,
            time_to_expiry_years=inputs.time_to_expiry_years,
            risk_free_rate=inputs.risk_free_rate,
            market_price=price,
            right=inputs.right,
            dividend_yield=inputs.dividend_yield,
        )


@pytest.mark.parametrize(
    ("spot", "strike", "sigma", "rate", "right"),
    [
        (100, 110, ".013", "0", _RIGHT.CALL),
        (100, 90, ".014", "0", _RIGHT.PUT),
        # Multiplying two small residuals can underflow to zero here.
        (100, 110, ".00325", "0", _RIGHT.CALL),
        # The volatility tolerance alone is too loose at this scale.
        (100000, 100000, ".29765743", ".05", _RIGHT.CALL),
    ],
)
def test_iv_round_trip(
    spot: int,
    strike: int,
    sigma: str,
    rate: str,
    right: black_scholes.OptionRight,
) -> None:
    """Verify the recovered volatility even for very small time values.

    Args:
        spot: Asset price.
        strike: Exercise price.
        sigma: Annual volatility as a fraction.
        rate: Annual risk-free rate as a fraction.
        right: Contract type.
    """
    inputs = black_scholes.PricingInputs(
        _D(spot), _D(strike), _D(1), _D(rate), _D(sigma), right
    )
    price = black_scholes.BlackScholesPricer().price(inputs).theo_price
    scalar = iv_solver.IVSolver().solve(
        spot=inputs.spot,
        strike=inputs.strike,
        time_to_expiry_years=inputs.time_to_expiry_years,
        risk_free_rate=inputs.risk_free_rate,
        market_price=price,
        right=inputs.right,
    )
    vector = iv_vec.solve_iv_vec(
        spot=spot,
        strike=strike,
        tte_years=1,
        rate=float(rate),
        price=float(price),
        is_call=right == _RIGHT.CALL,
    )
    assert abs(scalar.implied_volatility - inputs.volatility) <= _D("1e-10")
    assert abs(vector[0] - float(sigma)) <= 1e-10


def test_nonfinite_start_rejected() -> None:
    """A NaN seed must fail before Decimal comparisons take place."""
    with pytest.raises(ValueError, match="initial_volatility must be finite"):
        iv_solver.IVSolver().solve(
            spot=_D(100),
            strike=_D(100),
            time_to_expiry_years=_D(1),
            risk_free_rate=_D(0),
            market_price=_D(10),
            right=_RIGHT.CALL,
            initial_volatility=_D("NaN"),
        )
