# SPDX-License-Identifier: Apache-2.0
"""Midpoint implied volatility and European Greeks for pandas quote chains."""

from __future__ import annotations

from collections import abc
import decimal
import importlib
import math
import typing

from falak_options import black_scholes
from falak_options import iv_solver
from falak_options import settings

if typing.TYPE_CHECKING:
    import pandas

_POSITIVE = ("spot", "strike", "time_to_expiry_years")
_REQUIRED = ("right", "bid", "ask", *_POSITIVE, "risk_free_rate")
_OPTIONAL = ("dividend_yield", "style", "quote_id")
_VALUES = ("mid", "iv", "delta", "gamma", "theta_day", "vega_1pt", "rho_1pt")
_OUTPUTS = ("status", "reason", *_VALUES)
_RIGHTS = {
    "call": black_scholes.OptionRight.CALL,
    "c": black_scholes.OptionRight.CALL,
    "put": black_scholes.OptionRight.PUT,
    "p": black_scholes.OptionRight.PUT,
}


def _select_inputs(
    frame: pandas.DataFrame, columns: abc.Mapping[str, str]
) -> pandas.DataFrame:
    """Resolve input names without renaming or replacing any source data."""
    if not frame.columns.is_unique:
        raise ValueError("duplicate column names")
    names = set(frame.columns)
    conflicts = names.intersection(_OUTPUTS)
    if conflicts:
        raise ValueError(
            "existing output columns: " + ", ".join(sorted(conflicts))
        )
    if not isinstance(columns, abc.Mapping):
        raise TypeError("columns must map input fields to source column names")
    for field, source in columns.items():
        if field not in _REQUIRED + _OPTIONAL:
            raise ValueError(f"unknown input field: {field}")
        if not isinstance(source, str):
            raise TypeError(f"expected a source column name for {field}")
    sources = {
        field: columns.get(field, field)
        for field in _REQUIRED + _OPTIONAL
        if field in _REQUIRED or field in columns or field in names
    }
    missing = [name for name in sources.values() if name not in names]
    if missing:
        raise ValueError("missing columns: " + ", ".join(missing))
    if len(set(sources.values())) != len(sources):
        raise ValueError("each input field needs a distinct source column")
    return frame[list(sources.values())].set_axis(list(sources), axis=1)


def _number(field: str, raw: object) -> decimal.Decimal:
    """Read numbers and decimal strings, including scientific notation."""
    text = str(raw).strip()
    try:
        value = decimal.Decimal(text)
    except decimal.InvalidOperation:
        raise ValueError(f"expected a finite decimal in {field}") from None
    if "_" in text or not value.is_finite():
        raise ValueError(f"expected a finite decimal in {field}")
    as_float = float(value)
    if not math.isfinite(as_float) or (value and as_float == 0):
        raise ValueError(f"{field} is outside the floating-point range")
    return value


def _analyze_quote(
    row: dict[str, object],
    solver: iv_solver.IVSolver,
    pricer: black_scholes.BlackScholesPricer,
) -> dict[str, str | float]:
    """Validate a spread, then keep its midpoint even if inversion fails."""
    try:
        if str(row.get("style", "European")).strip().lower() != "european":
            raise ValueError("European exercise required")
        right = _RIGHTS.get(str(row["right"]).strip().lower())
        if right is None:
            raise ValueError("right must be call or put")
        bid, ask = _number("bid", row["bid"]), _number("ask", row["ask"])
        if min(bid, ask) < 0:
            raise ValueError("negative bid or ask")
        if bid > ask:
            return {"status": "crossed", "reason": "bid exceeds ask"}
        terms = {field: _number(field, row[field]) for field in _POSITIVE}
        for field, value in terms.items():
            if value <= 0:
                raise ValueError(f"{field} must be positive")
        terms["risk_free_rate"] = _number(
            "risk_free_rate", row["risk_free_rate"]
        )
        terms["dividend_yield"] = _number(
            "dividend_yield", row.get("dividend_yield", 0)
        )
        mid = (bid + ask) / 2
    except (ValueError, ArithmeticError) as error:
        return {"status": "invalid", "reason": str(error)}

    try:
        fit = solver.solve(**terms, right=right, market_price=mid)
        iv = fit.implied_volatility
        greeks = pricer.price(
            black_scholes.PricingInputs(**terms, right=right, volatility=iv)
        )
        values = {
            "iv": float(iv),
            "delta": float(greeks.delta),
            "gamma": float(greeks.gamma),
            "theta_day": float(greeks.theta / 365),
            "vega_1pt": float(greeks.vega / 100),
            "rho_1pt": float(greeks.rho / 100),
        }
        if not all(map(math.isfinite, values.values())):
            raise ValueError("sensitivity outside the floating-point range")
    except (ValueError, ArithmeticError, iv_solver.IVSolverError) as error:
        return {"status": "no_iv", "reason": str(error), "mid": float(mid)}
    return {"status": "ok", "reason": "", "mid": float(mid), **values}


def analyze_chain(
    frame: pandas.DataFrame,
    *,
    columns: abc.Mapping[str, str] | None = None,
) -> pandas.DataFrame:
    """Infer European IV and Black-Scholes Greeks at each bid/ask midpoint.

    Install pandas with `python -m pip install 'pandas>=2,<4'`.
    The solver and pricer use Decimal arithmetic. Read CSV values as strings
    to preserve decimal inputs and leading zeros in quote IDs.

    Args:
        frame: A pandas DataFrame with right (call, put, C or P), bid, ask,
            spot, strike, time_to_expiry_years and risk_free_rate. Prices are
            per underlying unit. Rates and dividend_yield (default zero) are
            continuously compounded annual fractions. If supplied, style must
            be European and quote_id must be nonblank and unique after trimming.
        columns: Optional mapping from the above field names to source column
            names, e.g. {"strike": "K", "time_to_expiry_years": "T"}.

    Returns:
        A new DataFrame preserving the input columns, index and row order.
        Appended float columns are mid, iv (annual fraction), delta and gamma
        (price and delta sensitivities per unit of spot), theta_day (calendar
        time passing, annual theta divided by 365), vega_1pt and rho_1pt
        (per percentage point of volatility and interest rate, respectively).
        Status is "ok", "invalid" for bad data, "crossed" for bid above ask,
        or "no_iv" for a valid spread that could not be priced. The status and
        reason columns explain failures. Unavailable values are NaN.

    Raises:
        ImportError: The optional pandas dependency is missing.
        TypeError: The input is not a DataFrame or the mapping has a bad type.
        ValueError: Missing, duplicate, conflicting or unknown column names.
    """
    try:
        pd = importlib.import_module("pandas")
    except ModuleNotFoundError as error:
        if error.name != "pandas":
            raise
        raise ImportError(
            "To analyze a chain, run python -m pip install 'pandas>=2,<4'"
        ) from error
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame")
    inputs = _select_inputs(frame, {} if columns is None else columns)
    bad_ids = [False] * len(inputs)
    if "quote_id" in inputs:
        ids = inputs["quote_id"].astype("string").fillna("").str.strip()
        bad_ids = (ids.eq("") | ids.duplicated(keep=False)).tolist()

    controls = settings.GreeksSettings()
    pricer = black_scholes.BlackScholesPricer(settings=controls)
    solver = iv_solver.IVSolver(pricer=pricer, settings=controls)
    rows = []
    with decimal.localcontext(prec=controls.mpmath_dps):
        for row, bad_id in zip(inputs.to_dict("records"), bad_ids, strict=True):
            if bad_id:
                rows.append(
                    {
                        "status": "invalid",
                        "reason": "missing or duplicate quote ID",
                    }
                )
            else:
                rows.append(_analyze_quote(row, solver, pricer))

    # Assign by position to preserve duplicate index labels and row order.
    result = frame.copy()
    for name in _OUTPUTS:
        values = [row.get(name, math.nan) for row in rows]
        result[name] = pd.array(
            values, dtype="float64" if name in _VALUES else "string"
        )
    return result
