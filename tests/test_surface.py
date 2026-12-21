# SPDX-License-Identifier: Apache-2.0
"""Static shape constraints and independent Black inversion checks."""

import dataclasses
import decimal
import math

import hypothesis
from hypothesis import strategies as st
import pytest

from falak_options import iv_solver
from falak_options import settings as config
from falak_options import surface

_D = decimal.Decimal


def _slice(time, pairs, forward=100, discount="1"):
    return [
        surface.CallQuote(
            _D(time), _D(strike), _D(price), _D(forward), _D(discount)
        )
        for strike, price in pairs
    ]


_EARLY = _slice("0.5", [(80, 22), (100, 6), (120, 1)])
_LATE = _slice(1, [(88, "26.125"), (110, "10.45"), (132, "3.135")], 110, ".95")
_QUOTES = _EARLY + _LATE


def _price(grid, time, strike, forward=100, discount=1):
    return grid.call_price(
        _D(time),
        strike=_D(strike),
        forward=_D(forward),
        discount_factor=_D(discount),
    )


def test_reconstructs_nodes_and_interpolates_in_normalized_coordinates():
    grid = surface.VolatilitySurface(reversed(_QUOTES))
    for row in _QUOTES:
        assert (
            _price(
                grid,
                row.time_to_expiry_years,
                row.strike,
                row.forward,
                row.discount_factor,
            )
            == row.price
        )
    assert _price(grid, ".75", 105, 105, ".975") == _D("8.19")
    assert _price(grid, ".75", "94.5", 105, ".975") == _D("16.1240625")
    assert _price(grid, ".5", 90) == _D("14")


@pytest.mark.parametrize("strike", [84, 90, 105, 117, 126])
def test_inverted_volatility_reprices_against_normal_cdf(strike):
    grid = surface.VolatilitySurface(_QUOTES)
    sigma = grid.volatility(_D(".75"), strike=_D(strike), forward=_D(105))
    deviation = float(sigma) * math.sqrt(0.75)
    d1 = math.log(105 / strike) / deviation + deviation / 2
    d2 = d1 - deviation
    price = (
        0.975
        * (
            105 * math.erfc(-d1 / math.sqrt(2))
            - strike * math.erfc(-d2 / math.sqrt(2))
        )
        / 2
    )
    assert price == pytest.approx(
        float(_price(grid, ".75", strike, 105, ".975")), abs=1e-8
    )


def test_surface_uses_working_precision_and_preserves_caller_context():
    grid = surface.VolatilitySurface(_QUOTES)
    expected = grid.volatility(_D(".75"), strike=_D(105), forward=_D(105))
    with decimal.localcontext() as context:
        context.prec = 3
        context.traps[decimal.Inexact] = True
        actual = grid.volatility(_D(".75"), strike=_D(105), forward=_D(105))
        assert actual == expected
        assert _price(grid, ".75", "94.5", 105, ".975") == _D("16.1240625")
        assert context.prec == 3
        assert context.traps[decimal.Inexact]


def test_intrinsic_slices_and_zero_tail_have_zero_volatility():
    grid = surface.VolatilitySurface(
        _slice(1, [(75, 25), (100, 0), (110, 0), (120, 0)])
    )
    for strike in (75, 90, 100, 115):
        assert grid.volatility(_D(1), strike=_D(strike), forward=_D(100)) == 0


def test_solver_bracket_failure_propagates():
    controls = config.GreeksSettings(bisection_vol_high=_D(".01"))
    grid = surface.VolatilitySurface(_EARLY, settings=controls)
    with pytest.raises(iv_solver.IVSolverError):
        grid.volatility(_D(".5"), strike=_D(100), forward=_D(100))


@pytest.mark.parametrize(
    ("pairs", "rule", "location"),
    [
        ([(80, 19), (100, 6)], "bounds", ".8"),
        ([(100, 100), (120, 94)], "bounds", "1"),
        ([(100, 1), (110, -1)], "bounds", "1.1"),
        ([(90, 18), (100, 6)], "vertical", "1"),
        ([(100, 6), (120, 7)], "vertical", "1.2"),
        ([(100, 6), (120, 6)], "positive_plateau", "1.2"),
        ([(80, 30), (100, 11)], "butterfly", ".8"),
        ([(80, 22), (100, 12), (110, 6)], "butterfly", "1"),
    ],
)
def test_strike_diagnostics_reject_invalid_surface(pairs, rule, location):
    rows = _slice(1, pairs)
    issue = surface.Violation(rule, _D(1), _D(location))
    assert issue in surface.screen_quotes(rows)
    with pytest.raises(ValueError, match="screen failed"):
        surface.VolatilitySurface(rows)


def test_repeating_decimals_and_tiny_butterfly_survive_low_precision():
    with decimal.localcontext() as context:
        context.prec = 3
        context.traps[decimal.Inexact] = True
        rows = _slice(1, [(2, 1), (3, ".5"), (4, 0)], 3)
        assert not surface.screen_quotes(rows)
        rows[1] = dataclasses.replace(
            rows[1], price=_D(".50000000000000000000000000000000000001")
        )
        assert surface.screen_quotes(rows) == (
            surface.Violation("butterfly", _D(1), _D(1)),
        )


def test_calendar_uses_forward_and_discount_even_without_shared_strikes():
    # All three raw premiums rise, but the forward-adjusted ATM call falls.
    late = _slice(1, [(160, "39.6"), (200, "9.9"), (240, "5.4")], 200, ".9")
    assert surface.screen_quotes(late + _EARLY) == (
        surface.Violation("calendar", _D(1), _D(1), _D(".5")),
    )


def test_calendar_catches_crossing_inside_linked_intervals():
    rows = [_EARLY[0], _EARLY[2], *_LATE]
    assert surface.screen_quotes(rows) == (
        surface.Violation("calendar_interpolated", _D(1), _D(1), _D(".5")),
    )
    with pytest.raises(ValueError, match="calendar_interpolated"):
        surface.VolatilitySurface(rows)


def test_nonadjacent_expiries_can_overlap_outside_middle_slice():
    middle = _slice(".75", [(105, "6.5"), (130, 1)])
    late = _slice(1, [(80, 21), (100, 8), (120, 4)])
    assert surface.screen_quotes(_EARLY + middle + late) == (
        surface.Violation("calendar", _D(1), _D(".8"), _D(".5")),
    )


def test_screening_disjoint_intervals_cannot_build_a_time_surface():
    rows = _EARLY + _slice(1, [(125, 4), (130, 2)])
    assert not surface.screen_quotes(rows)
    with pytest.raises(ValueError, match="overlapping"):
        surface.VolatilitySurface(rows)


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ([], "at least one"),
        (_EARLY[:1], "at least two"),
        (_EARLY * 2, "duplicate strike"),
        (_EARLY + _slice(".5", [(90, 12)], 110), "inconsistent"),
        (_EARLY + _slice(".5", [(90, 12)], 100, ".95"), "inconsistent"),
    ],
)
def test_invalid_geometry(rows, message):
    with pytest.raises(ValueError, match=message):
        surface.screen_quotes(rows)


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("price", 1.0, TypeError),
        ("price", _D("NaN"), ValueError),
        ("strike", _D("Infinity"), ValueError),
        ("strike", _D("0"), ValueError),
        ("time_to_expiry_years", _D("-1"), ValueError),
        ("forward", _D("1e9999999"), ValueError),
        ("discount_factor", _D("-0"), ValueError),
    ],
)
def test_invalid_quote(field, value, error):
    with pytest.raises(error, match=field):
        dataclasses.replace(_EARLY[0], **{field: value})


def test_invalid_input_types():
    with pytest.raises(TypeError, match="CallQuote"):
        surface.screen_quotes([None])
    with pytest.raises(TypeError, match="GreeksSettings"):
        surface.VolatilitySurface(_EARLY, settings=False)


def test_domain_depends_on_both_bracketing_expiries():
    rows = _EARLY + _slice(1, [(90, 18), (120, 5)])
    grid = surface.VolatilitySurface(rows)
    assert _price(grid, ".5", 80) == 22
    assert _price(grid, ".75", 90) == 16
    for time, strike in [(".49", 100), (2, 100), (".75", 89), (".75", 121)]:
        with pytest.raises(ValueError, match="outside"):
            _price(grid, time, strike)
    with pytest.raises(ValueError, match="forward"):
        _price(grid, ".75", 100, forward=0)
    with pytest.raises(ValueError, match="discount_factor"):
        _price(grid, ".75", 100, discount="-1")


@hypothesis.given(
    day=st.integers(50, 99),
    center=st.integers(81, 119),
    step=st.integers(1, 20),
)
def test_interpolated_prices_preserve_strike_and_calendar_constraints(
    day, center, step
):
    grid = surface.VolatilitySurface(_QUOTES)
    time = _D(day) / 100
    middle = _price(grid, time, center)
    left = _price(grid, time, max(80, center - step))
    right = _price(grid, time, min(120, center + step))
    left_width = min(step, center - 80)
    right_width = min(step, 120 - center)
    assert 0 <= left - middle <= left_width
    assert 0 <= middle - right <= right_width
    assert (left - middle) * right_width >= (middle - right) * left_width
    assert middle >= max(0, 100 - center)
    assert middle <= _price(grid, time + _D(".01"), center)
