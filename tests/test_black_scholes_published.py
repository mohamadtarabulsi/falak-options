# SPDX-License-Identifier: Apache-2.0
"""European price, Greek and volatility examples from Hull and Haug."""

from __future__ import annotations

import dataclasses
import decimal

import pytest

from falak_options import black_scholes, iv_solver
from falak_options import settings as config

CALL = black_scholes.OptionRight.CALL
PUT = black_scholes.OptionRight.PUT


@dataclasses.dataclass(frozen=True)
class Instrument:
    """Contract terms and source for a published pricing example.

    Attributes:
        source: Textbook reference.
        spot: Underlying price.
        strike: Exercise price.
        years: Time to expiry in years.
        rate: Annual risk-free rate.
        carry_yield: Annual yield on the underlying.
        vol: Annualized volatility."""

    source: str
    spot: decimal.Decimal
    strike: decimal.Decimal
    years: decimal.Decimal
    rate: decimal.Decimal
    carry_yield: decimal.Decimal
    vol: decimal.Decimal


HULL_15_6 = Instrument(
    "Hull 10e Example 15.6",
    decimal.Decimal("42"),
    decimal.Decimal("40"),
    decimal.Decimal("0.5"),
    decimal.Decimal("0.10"),
    decimal.Decimal("0"),
    decimal.Decimal("0.20"),
)
HULL_19 = Instrument(
    "Hull 10e chapter 19 running example",
    decimal.Decimal("49"),
    decimal.Decimal("50"),
    decimal.Decimal("0.3846"),
    decimal.Decimal("0.05"),
    decimal.Decimal("0"),
    decimal.Decimal("0.20"),
)
HAUG_BS = Instrument(
    "Haug 2e 1.1.1",
    decimal.Decimal("60"),
    decimal.Decimal("65"),
    decimal.Decimal("0.25"),
    decimal.Decimal("0.08"),
    decimal.Decimal("0"),
    decimal.Decimal("0.30"),
)
HAUG_MERTON = Instrument(
    "Haug 2e 1.1.2",
    decimal.Decimal("100"),
    decimal.Decimal("95"),
    decimal.Decimal("0.5"),
    decimal.Decimal("0.10"),
    decimal.Decimal("0.05"),
    decimal.Decimal("0.20"),
)
HAUG_BLACK76 = Instrument(
    "Haug 2e 1.1.3",
    decimal.Decimal("19"),
    decimal.Decimal("19"),
    decimal.Decimal("0.75"),
    decimal.Decimal("0.10"),
    decimal.Decimal("0.10"),
    decimal.Decimal("0.28"),
)
HAUG_GK = Instrument(
    "Haug 2e 1.1.6",
    decimal.Decimal("1.56"),
    decimal.Decimal("1.60"),
    decimal.Decimal("0.5"),
    decimal.Decimal("0.06"),
    decimal.Decimal("0.08"),
    decimal.Decimal("0.12"),
)
HAUG_DELTA = Instrument(
    "Haug 2e chapter 2 delta example",
    decimal.Decimal("105"),
    decimal.Decimal("100"),
    decimal.Decimal("0.5"),
    decimal.Decimal("0.10"),
    decimal.Decimal("0.10"),
    decimal.Decimal("0.36"),
)
HAUG_GAMMA = Instrument(
    "Haug 2e chapter 2 gamma example",
    decimal.Decimal("55"),
    decimal.Decimal("60"),
    decimal.Decimal("0.75"),
    decimal.Decimal("0.10"),
    decimal.Decimal("0"),
    decimal.Decimal("0.30"),
)
HAUG_THETA = Instrument(
    "Haug 2e chapter 2 theta example",
    decimal.Decimal("430"),
    decimal.Decimal("405"),
    decimal.Decimal("0.0833"),
    decimal.Decimal("0.07"),
    decimal.Decimal("0.05"),
    decimal.Decimal("0.20"),
)
HAUG_RHO = Instrument(
    "Haug 2e chapter 2 rho example",
    decimal.Decimal("72"),
    decimal.Decimal("75"),
    decimal.Decimal("1"),
    decimal.Decimal("0.09"),
    decimal.Decimal("0"),
    decimal.Decimal("0.19"),
)
PUBLISHED: tuple[
    tuple[Instrument, black_scholes.OptionRight, str, decimal.Decimal], ...
] = (
    (HULL_15_6, CALL, "theo_price", decimal.Decimal("4.76")),
    (HULL_15_6, PUT, "theo_price", decimal.Decimal("0.81")),
    (HULL_15_6, CALL, "d1", decimal.Decimal("0.7693")),
    (HULL_15_6, CALL, "d2", decimal.Decimal("0.6278")),
    (HULL_19, CALL, "theo_price", decimal.Decimal("2.40")),
    (HULL_19, CALL, "delta", decimal.Decimal("0.522")),
    (HULL_19, CALL, "theta", decimal.Decimal("-4.31")),
    (HULL_19, CALL, "gamma", decimal.Decimal("0.066")),
    (HULL_19, CALL, "vega", decimal.Decimal("12.1")),
    (HULL_19, CALL, "rho", decimal.Decimal("8.91")),
    (HAUG_BS, CALL, "theo_price", decimal.Decimal("2.1334")),
    (HAUG_MERTON, PUT, "theo_price", decimal.Decimal("2.4648")),
    (HAUG_BLACK76, CALL, "theo_price", decimal.Decimal("1.7011")),
    (HAUG_BLACK76, PUT, "theo_price", decimal.Decimal("1.7011")),
    (HAUG_GK, CALL, "theo_price", decimal.Decimal("0.0291")),
    (HAUG_DELTA, CALL, "delta", decimal.Decimal("0.5946")),
    (HAUG_DELTA, PUT, "delta", decimal.Decimal("-0.3566")),
    (HAUG_GAMMA, CALL, "gamma", decimal.Decimal("0.0278")),
    (HAUG_THETA, PUT, "theta", decimal.Decimal("-31.1924")),
    (HAUG_RHO, CALL, "rho", decimal.Decimal("38.7325")),
)
HULL_IV = (
    Instrument(
        "Hull 10e chapter 15 implied volatility",
        decimal.Decimal("21"),
        decimal.Decimal("20"),
        decimal.Decimal("0.25"),
        decimal.Decimal("0.10"),
        decimal.Decimal("0"),
        decimal.Decimal("0"),
    ),
    decimal.Decimal("1.875"),
    decimal.Decimal("0.235"),
)


def _half_unit(printed: decimal.Decimal) -> decimal.Decimal:
    return decimal.Decimal(1).scaleb(printed.as_tuple().exponent) / 2


def _inputs(
    inst: Instrument,
    right: black_scholes.OptionRight,
    vol: decimal.Decimal | None = None,
) -> black_scholes.PricingInputs:
    return black_scholes.PricingInputs(
        spot=inst.spot,
        strike=inst.strike,
        time_to_expiry_years=inst.years,
        risk_free_rate=inst.rate,
        volatility=inst.vol if vol is None else vol,
        right=right,
        dividend_yield=inst.carry_yield,
    )


@pytest.mark.parametrize(
    ("inst", "right", "field", "printed"),
    PUBLISHED,
    ids=[f"{c[0].source}-{c[1].value}-{c[2]}" for c in PUBLISHED],
)
def test_price_and_greeks_match_print(
    inst: Instrument,
    right: black_scholes.OptionRight,
    field: str,
    printed: decimal.Decimal,
) -> None:
    """Prices and Greeks agree within half the last printed unit.

    Args:
        inst: Published contract terms and source.
        right: Call or put.
        field: Name of the quoted price or Greek.
        printed: Rounded value as printed in the reference.
    """
    got = getattr(
        black_scholes.BlackScholesPricer(
            settings=config.GreeksSettings(mpmath_dps=30)
        ).price(_inputs(inst, right)),
        field,
    )
    assert abs(got - printed) <= _half_unit(
        printed
    ), f"{inst.source} {right.value} {field}: {got} vs {printed}"


PRICE_ROWS = tuple(row for row in PUBLISHED if row[2] == "theo_price")


@pytest.mark.parametrize(
    ("inst", "right", "field", "printed"),
    PRICE_ROWS,
    ids=[f"{c[0].source}-{c[1].value}" for c in PRICE_ROWS],
)
def test_printed_price_inverts_to_volatility(
    inst: Instrument,
    right: black_scholes.OptionRight,
    field: str,
    printed: decimal.Decimal,
) -> None:
    """Inverting a rounded price recovers volatility within its error band.

    Args:
        inst: Published contract terms and source.
        right: Call or put.
        field: Name of the quoted price or Greek.
        printed: Rounded value as printed in the reference.
    """
    assert field == "theo_price"
    vega = (
        black_scholes.BlackScholesPricer(
            settings=config.GreeksSettings(mpmath_dps=30)
        )
        .price(_inputs(inst, right))
        .vega
    )
    solved = iv_solver.IVSolver().solve(
        spot=inst.spot,
        strike=inst.strike,
        time_to_expiry_years=inst.years,
        risk_free_rate=inst.rate,
        market_price=printed,
        right=right,
        dividend_yield=inst.carry_yield,
    )
    band = _half_unit(printed) / vega * decimal.Decimal("1.05")
    assert solved.converged
    assert (
        abs(solved.implied_volatility - inst.vol) <= band
    ), f"{inst.source}: {solved.implied_volatility}"


def test_hull_implied_volatility_example() -> None:
    """Hull's example reproduces the quoted implied volatility."""
    inst, price, printed_vol = HULL_IV
    solved = iv_solver.IVSolver().solve(
        spot=inst.spot,
        strike=inst.strike,
        time_to_expiry_years=inst.years,
        risk_free_rate=inst.rate,
        market_price=price,
        right=CALL,
    )
    assert solved.converged
    assert abs(solved.implied_volatility - printed_vol) <= _half_unit(
        printed_vol
    )
