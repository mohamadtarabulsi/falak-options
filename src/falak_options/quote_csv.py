# SPDX-License-Identifier: Apache-2.0
"""Price European and American contracts from a UTF-8 CSV file."""

import csv
import dataclasses
import decimal
import pathlib
import re

from falak_options import black_scholes
from falak_options import crr_american
from falak_options import settings as config

_NUMBERS = (
    "spot",
    "strike",
    "time_to_expiry_years",
    "risk_free_rate",
    "volatility",
    "dividend_yield",
)
_COLUMNS = ("style", "right", *_NUMBERS)
_DECIMAL = re.compile(
    r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
)


@dataclasses.dataclass(frozen=True)
class QuotePrice:
    """Model price linked to the original CSV record.

    Attributes:
        line: First physical line of the record, counting the header as line 1.
        price_per_unit: Price per unit of the underlying in the spot currency.
    """

    line: int
    price_per_unit: decimal.Decimal


@dataclasses.dataclass(frozen=True)
class QuoteAudit:
    """Full-precision model results and optional market comparison.

    Attributes:
        line: First physical CSV line of the record.
        quote_id: User's unique identifier if supplied.
        style: Normalized exercise style.
        price_per_unit: Unrounded model price in the spot currency.
        european_price: European value for the same contract.
        early_exercise_premium: Additional value of the exercise right.
        steps: Actual lattice depth. Zero for a deterministic American price
            and None when pricing a European contract.
        price_change: Maximum price change across successive valid lattice
            depths, if a comparison was made.
        bid: Observed bid per unit, if requested.
        ask: Observed ask per unit, if requested.
        position: "below_bid", "inside" or "above_ask" for market comparisons.
        gap_per_unit: Signed distance to the nearest edge outside the spread,
            zero inside the spread, or None without a comparison.
    """

    line: int
    quote_id: str | None
    style: str
    price_per_unit: decimal.Decimal
    european_price: decimal.Decimal
    early_exercise_premium: decimal.Decimal
    steps: int | None
    price_change: decimal.Decimal | None
    bid: decimal.Decimal | None = None
    ask: decimal.Decimal | None = None
    position: str | None = None
    gap_per_unit: decimal.Decimal | None = None


def _compare(row: dict[str, str], result: QuoteAudit) -> QuoteAudit:
    """Classify before rounding so sub-tick discrepancies stay visible."""
    bid = _number("bid", row["bid"])
    ask = _number("ask", row["ask"])
    if not 0 <= bid <= ask:
        raise ValueError("expected 0 <= bid <= ask")
    price = result.price_per_unit
    with decimal.localcontext() as context:
        # Align widely separated decimal places without allocating an
        # unbounded result for inputs such as a bid of 1e900000.
        context.prec = 4096
        context.traps[decimal.Inexact] = True
        if price < bid:
            position, gap = "below_bid", price - bid
        elif price > ask:
            position, gap = "above_ask", price - ask
        else:
            position, gap = "inside", decimal.Decimal(0)
    return dataclasses.replace(
        result, bid=bid, ask=ask, position=position, gap_per_unit=gap
    )


def _identifier(row: dict[str, str], seen: set[str]) -> str | None:
    if "quote_id" not in row:
        return None
    key = row["quote_id"].strip()
    if not key or not key.isprintable() or key[0] in "=+-@":
        raise ValueError("expected a nonempty, printable, safe quote_id")
    if key in seen:
        raise ValueError("duplicate quote_id")
    seen.add(key)
    return key


def _headers(fields: list[str]) -> list[str]:
    """Normalize column names and reject ambiguous or incomplete headers."""
    names = [field.strip().lower() for field in fields]
    if not names or "" in names:
        raise ValueError("expected a header with nonempty column names")
    if len(set(names)) != len(names):
        raise ValueError("duplicate column names")
    missing = [field for field in _COLUMNS if field not in names]
    if missing:
        raise ValueError("missing columns: " + ", ".join(missing))
    return names


def _number(field: str, text: str) -> decimal.Decimal:
    """Accept decimal or scientific notation without separators or units."""
    text = text.strip()
    if not _DECIMAL.fullmatch(text):
        raise ValueError(f"expected a finite decimal in {field}")
    try:
        value = decimal.Decimal(text)
    except decimal.InvalidOperation as error:
        raise ValueError(f"{field} is outside the decimal range") from error
    context = decimal.getcontext()
    if (
        not value.is_finite()
        or not context.Emin <= value.adjusted() <= context.Emax
    ):
        raise ValueError(f"{field} is outside the decimal range")
    return value


def _price(
    line: int,
    row: dict[str, str],
    key: str | None,
    european: black_scholes.BlackScholesPricer,
    american: crr_american.CrrAmericanPricer,
) -> QuoteAudit:
    """Use the requested model and propagate any lattice failure."""
    style = row["style"].strip().lower()
    if style not in ("european", "american"):
        raise ValueError("style must be European or American")
    right = row["right"].strip().lower()
    if right not in ("c", "call", "p", "put"):
        raise ValueError("right must be call or put (C or P)")

    terms = black_scholes.PricingInputs(
        right=black_scholes.OptionRight(right[0].upper()),
        **{field: _number(field, row[field]) for field in _NUMBERS},
    )
    if style == "european":
        price = european.price(terms).theo_price
        result = QuoteAudit(
            line, key, style, price, price, decimal.Decimal(0), None, None
        )
    else:
        tree = american.price(terms)
        result = QuoteAudit(
            line,
            key,
            style,
            tree.theo_price,
            tree.european_price,
            tree.early_exercise_premium,
            tree.steps,
            tree.price_change,
        )
    if not result.price_per_unit.is_finite():
        raise ValueError("model returned a nonfinite price")
    return result


def price_csv(
    path: str | pathlib.Path, *, settings: config.GreeksSettings | None = None
) -> list[QuotePrice]:
    """Price every contract in a CSV file using the specified scalar models.

    Args:
        path: UTF-8 CSV with columns style, right, spot, strike,
            time_to_expiry_years, risk_free_rate, volatility and dividend_yield.
            Rates, annual volatility and continuous yield are fractions.
            Extra columns are ignored.
        settings: Optional precision, tree depth and convergence controls.

    Returns:
        Prices in input order, with the full precision of the model.

    Raises:
        OSError: The file cannot be read.
        ValueError: The CSV is invalid, empty or contains an unpriceable row.
    """
    return [
        QuotePrice(item.line, item.price_per_unit)
        for item in _read(path, settings, audit=False, market=False)
    ]


def audit_csv(
    path: str | pathlib.Path,
    *,
    settings: config.GreeksSettings | None = None,
    market: bool = False,
) -> list[QuoteAudit]:
    """Price with diagnostics and optionally reconcile against a bid and ask.

    Args:
        path: Same CSV as price_csv. If present, quote_id must be a unique
            printable identifier per record.
        settings: Optional precision, tree depth and convergence controls.
        market: Require bid and ask per unit and compare unrounded values.

    Returns:
        Results in input order. Unavailable diagnostics are None.

    Raises:
        OSError: The file cannot be read.
        ValueError: Invalid CSV, quote, identifier, spread or model result.
    """
    return _read(path, settings, audit=True, market=market)


def _read(
    path: str | pathlib.Path,
    settings: config.GreeksSettings | None,
    *,
    audit: bool,
    market: bool,
) -> list[QuoteAudit]:
    seen: set[str] = set()
    european = black_scholes.BlackScholesPricer(settings=settings)
    american = crr_american.CrrAmericanPricer(settings=settings)
    prices = []
    line = 1
    with pathlib.Path(path).open(encoding="utf-8-sig", newline="") as source:
        rows = csv.reader(source, strict=True)
        try:
            names = _headers(next(rows, []))
            if market and not {"bid", "ask"}.issubset(names):
                raise ValueError("market comparison requires bid and ask")
            # A quoted field can span several physical lines.
            line = rows.line_num + 1
            for fields in rows:
                if len(fields) != len(names):
                    raise ValueError(
                        f"expected {len(names)} fields, got {len(fields)}"
                    )
                row = dict(zip(names, fields, strict=True))
                key = _identifier(row, seen) if audit else None
                result = _price(line, row, key, european, american)
                prices.append(_compare(row, result) if market else result)
                line = rows.line_num + 1
            if not prices:
                raise ValueError("no contracts after the header")
        except UnicodeDecodeError as error:
            raise ValueError(f"{path}: expected a UTF-8 CSV file") from error
        except (csv.Error, ValueError) as error:
            raise ValueError(f"{path}, line {line}: {error}") from error
        except ArithmeticError as error:
            raise ValueError(
                f"{path}, line {line}: pricing exceeded numeric range"
            ) from error
    return prices
