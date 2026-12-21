# SPDX-License-Identifier: Apache-2.0
"""Single-currency European portfolio Greeks and full scenario repricing."""

from __future__ import annotations

from collections import abc
import dataclasses
import decimal
import types

from falak_options import black_scholes
from falak_options import settings as config
from falak_options import spread_greeks

_ZERO = decimal.Decimal(0)
_Shift = decimal.Decimal | abc.Mapping[str, decimal.Decimal]


def _check_name(name: str) -> None:
    if not isinstance(name, str) or not name or name.strip() != name:
        raise ValueError("Use a nonempty name without surrounding whitespace")


def _check_decimal(value: decimal.Decimal, name: str) -> None:
    if not isinstance(value, decimal.Decimal):
        raise TypeError(f"{name} must be Decimal")
    if not value.is_finite():
        raise ValueError(f"{name} must be finite")


@dataclasses.dataclass(frozen=True)
class Position:
    """Signed holding in one European contract.

    Attributes:
        underlying: Case-sensitive identifier for a common spot risk factor.
        inputs: Terms and market data for one unit.
        quantity: Contract count, negative for a short position.
        multiplier: Units of the underlying per contract.
    """

    underlying: str
    inputs: black_scholes.PricingInputs
    quantity: int
    multiplier: int = 1

    def __post_init__(self) -> None:
        _check_name(self.underlying)
        if not isinstance(self.inputs, black_scholes.PricingInputs):
            raise TypeError("inputs must be PricingInputs")
        for value in (self.quantity, self.multiplier):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError("quantity and multiplier must be integers")
        if not self.quantity or self.multiplier < 1:
            raise ValueError("Require nonzero quantity and positive multiplier")


@dataclasses.dataclass(frozen=True)
class Scenario:
    """Simultaneous changes from the original market.

    Attributes:
        name: Unique scenario identifier.
        spot_return: Relative spot move, globally or by underlying.
        volatility_shift: Absolute volatility change, globally or by underlying.
        rate_shift: Parallel absolute shift in continuously compounded rates.
        elapsed_years: Calendar roll, at most the shortest remaining maturity.
    """

    name: str
    spot_return: _Shift = _ZERO
    volatility_shift: _Shift = _ZERO
    rate_shift: decimal.Decimal = _ZERO
    elapsed_years: decimal.Decimal = _ZERO

    def __post_init__(self) -> None:
        _check_name(self.name)
        _check_decimal(self.rate_shift, "rate_shift")
        _check_decimal(self.elapsed_years, "elapsed_years")
        if self.elapsed_years < 0:
            raise ValueError("elapsed_years must be nonnegative")
        for field in ("spot_return", "volatility_shift"):
            shift = getattr(self, field)
            if isinstance(shift, abc.Mapping):
                shift = types.MappingProxyType(dict(shift))
                for symbol in shift:
                    _check_name(symbol)
                object.__setattr__(self, field, shift)
                values = shift.values()
            else:
                values = (shift,)
            for value in values:
                _check_decimal(value, field)
                if field == "spot_return" and value <= -1:
                    raise ValueError("spot_return must exceed -1")


@dataclasses.dataclass(frozen=True)
class PortfolioGreeks:
    """Aggregate sensitivities and signed totals by underlying.

    Attributes:
        net_price: Market value including all multipliers.
        cash_delta: First derivative for a common proportional spot move.
        cash_gamma: Second derivative for that move.
        net_theta: Change per year of calendar time.
        net_vega: Change per unit parallel volatility shift.
        net_rho: Change per unit parallel rate shift.
        by_underlying: Spread Greeks with quantities in underlying units.
    """

    net_price: decimal.Decimal
    cash_delta: decimal.Decimal
    cash_gamma: decimal.Decimal
    net_theta: decimal.Decimal
    net_vega: decimal.Decimal
    net_rho: decimal.Decimal
    by_underlying: abc.Mapping[str, spread_greeks.SpreadGreeks]


@dataclasses.dataclass(frozen=True)
class ScenarioResult:
    """Repriced portfolio and change in value from the base market."""

    greeks: PortfolioGreeks
    pnl: decimal.Decimal


@dataclasses.dataclass(frozen=True)
class PortfolioReport:
    """Base valuation and independent outcomes indexed by scenario name."""

    base: PortfolioGreeks
    scenarios: abc.Mapping[str, ScenarioResult]


def _shift(value: _Shift, symbol: str) -> decimal.Decimal:
    if isinstance(value, abc.Mapping):
        return value.get(symbol, _ZERO)
    return value


def _reprice(
    positions: abc.Sequence[Position],
    calculator: spread_greeks.SpreadGreeksCalculator,
    scenario: Scenario | None = None,
) -> PortfolioGreeks:
    groups: dict[str, list[spread_greeks.SpreadLeg]] = {}
    for position in positions:
        symbol = position.underlying
        inputs = position.inputs
        if scenario is not None:
            inputs = dataclasses.replace(
                inputs,
                spot=inputs.spot * (1 + _shift(scenario.spot_return, symbol)),
                volatility=inputs.volatility
                + _shift(scenario.volatility_shift, symbol),
                risk_free_rate=inputs.risk_free_rate + scenario.rate_shift,
                time_to_expiry_years=inputs.time_to_expiry_years
                - scenario.elapsed_years,
            )
        units = position.quantity * position.multiplier
        groups.setdefault(symbol, []).append(
            spread_greeks.SpreadLeg(inputs, units)
        )
    totals = {key: calculator.compute(legs) for key, legs in groups.items()}
    # Delta and gamma are in different underlying units across symbols.
    # Convert to derivatives in a common fractional spot move before summing.
    cash_delta = cash_gamma = _ZERO
    for group in totals.values():
        spot = group.legs[0].inputs.spot
        cash_delta += group.net_delta * spot
        cash_gamma += group.net_gamma * spot**2
    return PortfolioGreeks(
        net_price=sum((item.net_price for item in totals.values()), _ZERO),
        cash_delta=cash_delta,
        cash_gamma=cash_gamma,
        net_theta=sum((item.net_theta for item in totals.values()), _ZERO),
        net_vega=sum((item.net_vega for item in totals.values()), _ZERO),
        net_rho=sum((item.net_rho for item in totals.values()), _ZERO),
        by_underlying=types.MappingProxyType(totals),
    )


def evaluate(
    positions: abc.Iterable[Position],
    *,
    scenarios: abc.Iterable[Scenario] = (),
    settings: config.GreeksSettings | None = None,
) -> PortfolioReport:
    """Price the base book, then reprice every position for each scenario.

    Args:
        positions: Holdings in one currency as of a common valuation time.
        scenarios: Independent shocks. Omitted symbols in mappings stay flat
            for that factor. A scalar shift affects every underlying.
        settings: Optional European pricer precision and boundary controls.

    Returns:
        Values and Greeks including signed contract counts and multipliers.
        Scenario P&L excludes funding, trading costs and realized cash flows.

    Raises:
        TypeError: An entry has the wrong type.
        ValueError: The book is empty, a symbol has inconsistent spots, a
            scenario repeats a name or names an unknown symbol, or a shock
            would produce invalid terms such as negative remaining maturity.
    """
    book = tuple(positions)
    if not book:
        raise ValueError("At least one position is required")
    spots: dict[str, decimal.Decimal] = {}
    for position in book:
        if not isinstance(position, Position):
            raise TypeError("Expected a Position")
        spot = position.inputs.spot
        if spots.setdefault(position.underlying, spot) != spot:
            raise ValueError(f"Inconsistent spot for {position.underlying}")

    calculator = spread_greeks.SpreadGreeksCalculator(settings=settings)
    outcomes: dict[str, ScenarioResult] = {}
    with decimal.localcontext(prec=60):
        base = _reprice(book, calculator)
        for scenario in scenarios:
            if not isinstance(scenario, Scenario):
                raise TypeError("Expected a Scenario")
            if scenario.name in outcomes:
                raise ValueError(f"Duplicate scenario {scenario.name}")
            for shift in (scenario.spot_return, scenario.volatility_shift):
                if isinstance(shift, abc.Mapping):
                    unknown = shift.keys() - spots.keys()
                    if unknown:
                        raise ValueError(f"Unknown symbols {sorted(unknown)}")
            try:
                stressed = _reprice(book, calculator, scenario)
            except ValueError as exc:
                raise ValueError(f"Scenario {scenario.name!r}: {exc}") from exc
            outcomes[scenario.name] = ScenarioResult(
                stressed, stressed.net_price - base.net_price
            )
    return PortfolioReport(base, types.MappingProxyType(outcomes))
