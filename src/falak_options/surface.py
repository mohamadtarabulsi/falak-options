# SPDX-License-Identifier: Apache-2.0
"""Screen and interpolate European calls in forward moneyness and time.

See docs/surface.md for the assumptions, domain and meaning of each check.
"""

import bisect
from collections.abc import Iterable, Iterator
import dataclasses
import decimal
import fractions
import itertools

from falak_options import black_scholes
from falak_options import iv_solver
from falak_options import settings as config


def _validate(value: decimal.Decimal, field: str) -> None:
    if not isinstance(value, decimal.Decimal):
        raise TypeError(f"{field} must be Decimal")
    if not value.is_finite():
        raise ValueError(f"{field} must be finite")
    if field != "price" and value <= 0:
        raise ValueError(f"{field} must be positive")
    # An extreme exponent in a tiny input string can produce an enormous
    # integer when the quote is converted to an exact fraction.
    parts = value.as_tuple()
    if len(parts.digits) > 4096 or abs(parts.exponent) > 4096:
        raise ValueError(f"{field} exceeds the surface precision limits")


def _decimal(value: fractions.Fraction, precision: int) -> decimal.Decimal:
    with decimal.localcontext(decimal.Context(prec=precision)):
        return decimal.Decimal(value.numerator) / value.denominator


@dataclasses.dataclass(frozen=True)
class CallQuote:
    """One European call at a common observation time.

    Attributes:
        time_to_expiry_years: Positive year fraction to maturity.
        strike: Positive exercise price per underlying unit.
        price: Finite premium per unit. Screening reports price violations.
        forward: Positive forward price for this expiry.
        discount_factor: Present value of one unit paid at this expiry.
    """

    time_to_expiry_years: decimal.Decimal
    strike: decimal.Decimal
    price: decimal.Decimal
    forward: decimal.Decimal
    discount_factor: decimal.Decimal

    def __post_init__(self) -> None:
        for field in dataclasses.fields(self):
            _validate(getattr(self, field.name), field.name)


@dataclasses.dataclass(frozen=True)
class Violation:
    """One failed price, spread, butterfly or calendar check.

    Attributes:
        rule: Check name as listed in docs/surface.md.
        time_to_expiry_years: Affected expiry, the later one for calendars.
        moneyness: Strike divided by forward, rounded to 30 significant
            digits. Spreads reference the right endpoint, butterflies the
            central knot.
        earlier_expiry_years: Earlier expiry for calendar checks only.
    """

    rule: str
    time_to_expiry_years: decimal.Decimal
    moneyness: decimal.Decimal
    earlier_expiry_years: decimal.Decimal | None = None


def _linear(
    left: fractions.Fraction,
    right: fractions.Fraction,
    weight: fractions.Fraction,
) -> fractions.Fraction:
    return left + weight * (right - left)


@dataclasses.dataclass(frozen=True)
class _Slice:
    """Piecewise linear normalized calls at one expiry."""

    time: decimal.Decimal
    strikes: tuple[fractions.Fraction, ...]
    calls: tuple[fractions.Fraction, ...]

    def at(self, x: fractions.Fraction) -> fractions.Fraction:
        """Return the normalized premium within the quoted interval."""
        if not self.strikes[0] <= x <= self.strikes[-1]:
            raise ValueError(f"strike/forward outside quotes at T={self.time}")
        index = bisect.bisect_left(self.strikes, x)
        if self.strikes[index] == x:
            return self.calls[index]
        left = self.strikes[index - 1]
        weight = (x - left) / (self.strikes[index] - left)
        return _linear(self.calls[index - 1], self.calls[index], weight)


def _slices(quotes: Iterable[CallQuote]) -> tuple[_Slice, ...]:
    grouped: dict[decimal.Decimal, list[CallQuote]] = {}
    for quote in quotes:
        if not isinstance(quote, CallQuote):
            raise TypeError("quotes must contain CallQuote instances")
        grouped.setdefault(quote.time_to_expiry_years, []).append(quote)
    if not grouped:
        raise ValueError("at least one expiry is required")

    result = []
    for time, rows in sorted(grouped.items()):
        rows.sort(key=lambda row: row.strike)
        if len(rows) < 2:
            raise ValueError(f"need at least two strikes at T={time}")
        if len({row.strike for row in rows}) != len(rows):
            raise ValueError(f"duplicate strike at T={time}")
        if len({(row.forward, row.discount_factor) for row in rows}) > 1:
            raise ValueError(f"inconsistent forward or discount at T={time}")
        forward = fractions.Fraction(rows[0].forward)
        scale = forward * fractions.Fraction(rows[0].discount_factor)
        result.append(
            _Slice(
                time,
                tuple(fractions.Fraction(q.strike) / forward for q in rows),
                tuple(fractions.Fraction(q.price) / scale for q in rows),
            )
        )
    return tuple(result)


def _strike_checks(smile: _Slice) -> Iterator[Violation]:
    # Include the known zero-strike call in the first butterfly.
    left, previous = fractions.Fraction(0), fractions.Fraction(1)
    last_slope = None
    for x, call in zip(smile.strikes, smile.calls, strict=True):
        if not max(1 - x, 0) <= call < 1:
            yield Violation("bounds", smile.time, _decimal(x, 30))
        slope = (call - previous) / (x - left)
        if not -1 <= slope <= 0:
            yield Violation("vertical", smile.time, _decimal(x, 30))
        if slope == 0 and call > 0:
            yield Violation("positive_plateau", smile.time, _decimal(x, 30))
        if last_slope is not None and slope < last_slope:
            yield Violation("butterfly", smile.time, _decimal(left, 30))
        left, previous, last_slope = x, call, slope


def _checks(slices: tuple[_Slice, ...]) -> Iterator[Violation]:
    for smile in slices:
        yield from _strike_checks(smile)
    # Adjacent pairs can miss overlaps on irregular grids. For each pair,
    # the difference is affine between consecutive knots of the union.
    grids = [set(smile.strikes) for smile in slices]
    pairs = itertools.combinations(zip(slices, grids, strict=True), 2)
    for (early, first), (late, second) in pairs:
        lower = max(early.strikes[0], late.strikes[0])
        upper = min(early.strikes[-1], late.strikes[-1])
        for x in sorted(first | second):
            if lower <= x <= upper and early.at(x) > late.at(x):
                rule = (
                    "calendar"
                    if x in first and x in second
                    else "calendar_interpolated"
                )
                yield Violation(rule, late.time, _decimal(x, 30), early.time)


def screen_quotes(quotes: Iterable[CallQuote]) -> tuple[Violation, ...]:
    """Check European call slices and their pairwise overlapping domains.

    Args:
        quotes: Calls on one underlying with deterministic proportional carry,
            at least two distinct strikes per expiry. Order is immaterial.

    Returns:
        Violations in expiry order, then calendar violations by expiry pair.
        Disjoint domains have no calendar comparisons.

    Raises:
        TypeError: An entry is not a CallQuote.
        ValueError: Empty input, duplicate or insufficient strikes, or
            conflicting forwards or discount factors at the same expiry.
    """
    return tuple(_checks(_slices(quotes)))


class VolatilitySurface:
    """Linear interpolation of screened normalized European call premiums."""

    def __init__(
        self,
        quotes: Iterable[CallQuote],
        *,
        settings: config.GreeksSettings | None = None,
    ) -> None:
        """Build a snapshot from European call quotes.

        Args:
            quotes: Same inputs as screen_quotes. Consecutive expiries must
                have a common interval of strike divided by forward.
            settings: Decimal precision and implied volatility search limits.

        Raises:
            TypeError: An input has the wrong type.
            ValueError: Invalid geometry or a failed screen. Use screen_quotes
                to collect all price violations before construction.
        """
        self._slices = _slices(quotes)
        if settings is not None and not isinstance(
            settings, config.GreeksSettings
        ):
            raise TypeError("settings must be GreeksSettings")
        self._settings = settings or config.GreeksSettings()
        self._times = tuple(smile.time for smile in self._slices)
        for early, late in itertools.pairwise(self._slices):
            if max(early.strikes[0], late.strikes[0]) >= min(
                early.strikes[-1], late.strikes[-1]
            ):
                raise ValueError(
                    "consecutive expiries need overlapping intervals"
                )
        issue = next(_checks(self._slices), None)
        if issue:
            raise ValueError(f"surface screen failed: {issue}")

    def _normalized(
        self,
        time: decimal.Decimal,
        strike: decimal.Decimal,
        forward: decimal.Decimal,
    ) -> tuple[fractions.Fraction, fractions.Fraction]:
        _validate(time, "time_to_expiry_years")
        _validate(strike, "strike")
        _validate(forward, "forward")
        if not self._times[0] <= time <= self._times[-1]:
            raise ValueError("time outside quoted expiries")
        x = fractions.Fraction(strike) / fractions.Fraction(forward)
        index = bisect.bisect_left(self._times, time)
        late = self._slices[index]
        if time == late.time:
            return x, late.at(x)
        early = self._slices[index - 1]
        start = fractions.Fraction(early.time)
        weight = (fractions.Fraction(time) - start) / (
            fractions.Fraction(late.time) - start
        )
        return x, _linear(early.at(x), late.at(x), weight)

    def call_price(
        self,
        time_to_expiry_years: decimal.Decimal,
        *,
        strike: decimal.Decimal,
        forward: decimal.Decimal,
        discount_factor: decimal.Decimal,
    ) -> decimal.Decimal:
        """Interpolate and scale by the supplied discount factor and forward.

        Args:
            time_to_expiry_years: Remaining life in years.
            strike: Exercise price per unit.
            forward: Forward price at the query expiry.
            discount_factor: Discount factor at the query expiry.

        Returns:
            European premium per unit rounded to settings.mpmath_dps digits.

        Raises:
            TypeError: A number is not Decimal.
            ValueError: Invalid inputs or extrapolation in time or moneyness.
        """
        _validate(discount_factor, "discount_factor")
        _, call = self._normalized(time_to_expiry_years, strike, forward)
        scale = fractions.Fraction(forward) * fractions.Fraction(
            discount_factor
        )
        return _decimal(call * scale, self._settings.mpmath_dps)

    def volatility(
        self,
        time_to_expiry_years: decimal.Decimal,
        *,
        strike: decimal.Decimal,
        forward: decimal.Decimal,
    ) -> decimal.Decimal:
        """Recover annualized Black volatility from the interpolated premium.

        Args:
            time_to_expiry_years: Remaining life in years.
            strike: Exercise price per unit.
            forward: Forward price at the query expiry.

        Returns:
            Annualized fraction, or zero for exact intrinsic value.

        Raises:
            TypeError: A number is not Decimal.
            ValueError: Invalid inputs, extrapolation, or a solver boundary.
            iv_solver.IVSolverError: No root resolved within the search limits.
        """
        x, call = self._normalized(time_to_expiry_years, strike, forward)
        # Convert in-the-money calls to puts before rounding to preserve the
        # time value even when the intrinsic part is many orders larger.
        premium = call - max(1 - x, 0)
        if not premium:
            return decimal.Decimal(0)
        precision = self._settings.mpmath_dps
        right = black_scholes.OptionRight
        solver = iv_solver.IVSolver(settings=self._settings)
        with decimal.localcontext(decimal.Context(prec=precision)):
            result = solver.solve(
                spot=decimal.Decimal(1),
                strike=_decimal(x, precision),
                time_to_expiry_years=time_to_expiry_years,
                risk_free_rate=decimal.Decimal(0),
                market_price=_decimal(premium, precision),
                right=right.PUT if x < 1 else right.CALL,
            )
        return result.implied_volatility
