# SPDX-License-Identifier: Apache-2.0
"""Valuation, finite-difference sensitivity and scenario checks."""

import dataclasses
import decimal

import pytest

from falak_options import black_scholes
from falak_options import portfolio

_D = decimal.Decimal
_CALL = black_scholes.PricingInputs(
    _D(100),
    _D(95),
    _D("0.8"),
    _D("-0.01"),
    _D(".3"),
    black_scholes.OptionRight.CALL,
    _D(".02"),
)
_PUT = dataclasses.replace(
    _CALL, spot=_D(60), strike=_D(65), right=black_scholes.OptionRight.PUT
)
_BOOK = (
    portfolio.Position("A", _CALL, 2, 100),
    portfolio.Position("B", _PUT, -3, 50),
)


def test_signed_totals(pricer: black_scholes.BlackScholesPricer) -> None:
    with decimal.localcontext(prec=60):
        result = portfolio.evaluate(iter(_BOOK)).base
        call = pricer.price(_CALL)
        put = pricer.price(_PUT)
        assert result.net_price == 200 * call.theo_price - 150 * put.theo_price
        assert result.net_theta == 200 * call.theta - 150 * put.theta
        assert result.net_vega == 200 * call.vega - 150 * put.vega
        assert result.net_rho == 200 * call.rho - 150 * put.rho
        assert result.by_underlying["A"].net_charm == 200 * call.charm
        assert result.by_underlying["B"].net_vanna == -150 * put.vanna
        assert result.by_underlying["B"].net_delta == -150 * put.delta
        assert result.by_underlying["A"].net_gamma == 200 * call.gamma


def test_cash_sensitivities_match_common_spot_move() -> None:
    step = _D("1e-7")
    shifts = [
        portfolio.Scenario("up", spot_return=step),
        portfolio.Scenario("down", spot_return=-step),
    ]
    with decimal.localcontext(prec=6):
        report = portfolio.evaluate(_BOOK, scenarios=shifts)
    up = report.scenarios["up"].pnl
    down = report.scenarios["down"].pnl
    assert abs(report.base.cash_delta - (up - down) / (2 * step)) < _D("1e-7")
    assert abs(report.base.cash_gamma - (up + down) / step**2) < _D("1e-7")


def test_shocks_reprice_independently_and_copy_mappings() -> None:
    moves = {"A": _D("-.15"), "B": _D(".2")}
    shocks = [
        portfolio.Scenario(
            "stress",
            spot_return=moves,
            volatility_shift={"A": _D(".1")},
            rate_shift=_D(".03"),
            elapsed_years=_D(".2"),
        ),
        portfolio.Scenario("flat"),
    ]
    moves.clear()
    result = portfolio.evaluate(_BOOK, scenarios=iter(shocks))
    assert result.scenarios["flat"].pnl == 0
    assert result.scenarios["flat"].greeks == result.base
    stress = result.scenarios["stress"]
    call = dataclasses.replace(
        _CALL,
        spot=_D(85),
        volatility=_D(".4"),
        risk_free_rate=_D(".02"),
        time_to_expiry_years=_D(".6"),
    )
    put = dataclasses.replace(
        _PUT,
        spot=_D(72),
        risk_free_rate=_D(".02"),
        time_to_expiry_years=_D(".6"),
    )
    repriced = portfolio.evaluate(
        [
            dataclasses.replace(_BOOK[0], inputs=call),
            dataclasses.replace(_BOOK[1], inputs=put),
        ]
    )
    assert stress.greeks == repriced.base
    with decimal.localcontext(prec=60):
        assert stress.pnl == repriced.base.net_price - result.base.net_price


def test_expiry_scenario_and_offsetting_holdings() -> None:
    offset = portfolio.Position("A", _CALL, -10, 20)
    expiry = portfolio.Scenario("expiry", elapsed_years=_D(".8"))
    result = portfolio.evaluate((*_BOOK, offset), scenarios=[expiry])
    assert result.base.by_underlying["A"].net_price == 0
    assert result.base.by_underlying["A"].net_delta == 0
    assert result.scenarios["expiry"].greeks.net_price == -750
    assert result.scenarios["expiry"].greeks.net_theta == 0


@pytest.mark.parametrize(
    "args,error",
    [
        (("", _CALL, 1), ValueError),
        ((" A", _CALL, 1), ValueError),
        (("A", None, 1), TypeError),
        (("A", _CALL, True), TypeError),
        (("A", _CALL, 1, 1.5), TypeError),
        (("A", _CALL, 0), ValueError),
        (("A", _CALL, 1, -5), ValueError),
    ],
)
def test_invalid_position(args, error) -> None:
    with pytest.raises(error):
        portfolio.Position(*args)


@pytest.mark.parametrize(
    "kwargs,error",
    [
        (dict(spot_return=_D("-1")), ValueError),
        (dict(spot_return={"A": _D("NaN")}), ValueError),
        (dict(volatility_shift={"": _D(0)}), ValueError),
        (dict(rate_shift=0.1), TypeError),
        (dict(elapsed_years=_D("-1")), ValueError),
    ],
)
def test_invalid_shock(kwargs, error) -> None:
    with pytest.raises(error):
        portfolio.Scenario("stress", **kwargs)


@pytest.mark.parametrize(
    "scenarios,match",
    [
        (
            [portfolio.Scenario("stress", volatility_shift={"C": _D(0)})],
            "Unknown",
        ),
        ([portfolio.Scenario("stress", volatility_shift=_D("-.31"))], "stress"),
        ([portfolio.Scenario("stress", elapsed_years=_D(".81"))], "stress"),
        ([portfolio.Scenario("stress")] * 2, "Duplicate"),
    ],
)
def test_inapplicable_scenarios(scenarios, match) -> None:
    with pytest.raises(ValueError, match=match):
        portfolio.evaluate(_BOOK, scenarios=scenarios)


def test_bad_book() -> None:
    with pytest.raises(ValueError, match="one position"):
        portfolio.evaluate([])
    with pytest.raises(TypeError, match="Position"):
        portfolio.evaluate([_CALL])
    with pytest.raises(TypeError, match="Scenario"):
        portfolio.evaluate(_BOOK, scenarios=["flat"])
    with pytest.raises(ValueError, match="spot"):
        portfolio.evaluate(
            [_BOOK[0], dataclasses.replace(_BOOK[1], underlying="A")]
        )
