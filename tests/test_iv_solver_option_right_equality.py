# SPDX-License-Identifier: Apache-2.0
"""Call and put recognition across compatible string enums."""

from __future__ import annotations

import decimal
import enum

import pytest

from falak_options import black_scholes, iv_solver


class AlternateRight(enum.StrEnum):
    """Independent enum with the same wire values as the pricing API."""

    CALL = "C"
    PUT = "P"


def test_rights_are_equal_not_identical() -> None:
    """The alternate call has equal value but distinct identity."""
    assert AlternateRight.CALL == black_scholes.OptionRight.CALL
    assert AlternateRight.CALL is not black_scholes.OptionRight.CALL


def test_foreign_call_right_hits_upper_bound() -> None:
    """The call price ceiling also applies to equivalent enum values."""
    with pytest.raises(ValueError, match="upper bound"):
        iv_solver.IVSolver().solve(
            spot=decimal.Decimal("100"),
            strike=decimal.Decimal("100"),
            time_to_expiry_years=decimal.Decimal("0.5"),
            risk_free_rate=decimal.Decimal("0.04"),
            market_price=decimal.Decimal("140"),
            right=AlternateRight.CALL,
        )


def test_foreign_put_right_hits_upper_bound() -> None:
    """The put price ceiling also applies to equivalent enum values."""
    with pytest.raises(ValueError, match="upper bound"):
        iv_solver.IVSolver().solve(
            spot=decimal.Decimal("100"),
            strike=decimal.Decimal("100"),
            time_to_expiry_years=decimal.Decimal("0.5"),
            risk_free_rate=decimal.Decimal("0.04"),
            market_price=decimal.Decimal("140"),
            right=AlternateRight.PUT,
        )
