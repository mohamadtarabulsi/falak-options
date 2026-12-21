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
    row: dict[str, str],
    european: black_scholes.BlackScholesPricer,
    american: crr_american.CrrAmericanPricer,
) -> decimal.Decimal:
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
    pricer = european if style == "european" else american
    price = pricer.price(terms).theo_price
    if not price.is_finite():
        raise ValueError("model returned a nonfinite price")
    return price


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
    european = black_scholes.BlackScholesPricer(settings=settings)
    american = crr_american.CrrAmericanPricer(settings=settings)
    prices = []
    line = 1
    with pathlib.Path(path).open(encoding="utf-8-sig", newline="") as source:
        rows = csv.reader(source, strict=True)
        try:
            names = _headers(next(rows, []))
            # A quoted field can span several physical lines.
            line = rows.line_num + 1
            for fields in rows:
                if len(fields) != len(names):
                    raise ValueError(
                        f"expected {len(names)} fields, got {len(fields)}"
                    )
                row = dict(zip(names, fields, strict=True))
                prices.append(QuotePrice(line, _price(row, european, american)))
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
