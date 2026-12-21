# SPDX-License-Identifier: Apache-2.0
"""Regression tests for unattainable European premiums."""

import decimal

import numpy as np
import pytest

from falak_options import black_scholes
from falak_options import iv_solver
from falak_options import iv_vec


@pytest.mark.parametrize(
    ("strike", "premium", "call", "rate", "yield_rate"),
    [
        (110, "0", True, "0", "0"),
        (90, "10", True, "0", "0"),
        (90, "9.999999999", True, "0", "0"),
        (90, "100", True, "0", "0"),
        (110, "10", False, "0", "0"),
        (110, "110", False, "0", "0"),
        (100, "98", True, "0", ".05"),
        (100, "98", False, ".05", "0"),
        (100, "4", False, "-.05", "0"),
        (100, "4", True, "0", "-.05"),
    ],
)
def test_unidentifiable_quotes(
    strike: int, premium: str, call: bool, rate: str, yield_rate: str
) -> None:
    """Scalar and batch APIs reject premiums beyond or on the limits.

    Args:
        strike: Exercise price.
        premium: Invalid price per share.
        call: Whether the contract is a call.
        rate: Continuous annual interest rate.
        yield_rate: Continuous annual dividend yield.
    """
    right = black_scholes.OptionRight
    with pytest.raises(ValueError, match="European bounds"):
        iv_solver.IVSolver().solve(
            spot=decimal.Decimal(100),
            strike=decimal.Decimal(strike),
            time_to_expiry_years=decimal.Decimal(1),
            risk_free_rate=decimal.Decimal(rate),
            dividend_yield=decimal.Decimal(yield_rate),
            right=right.CALL if call else right.PUT,
            market_price=decimal.Decimal(premium),
        )
    result, stats = iv_vec.solve_iv_vec(
        spot=100,
        strike=strike,
        tte_years=1,
        rate=float(rate),
        q=float(yield_rate),
        price=float(premium),
        is_call=call,
        with_stats=True,
    )
    assert np.isnan(result[0])
    assert stats.n_arb_refused == 1
    assert stats.n_nonconverged == 0
