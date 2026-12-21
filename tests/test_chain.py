# SPDX-License-Identifier: Apache-2.0
"""DataFrame alignment, inverse pricing and diagnostics for quote chains."""

import decimal
import math
import statistics
import sys
from unittest import mock

import pandas as pd
import pytest

from falak_options import chain

_QUOTE = {
    "right": "call",
    "bid": "7.90",
    "ask": "8.10",
    "spot": 100,
    "strike": 100,
    "time_to_expiry_years": 1,
    "risk_free_rate": 0,
}
_RESULTS = ["iv", "delta", "gamma", "theta_day", "vega_1pt", "rho_1pt"]


@pytest.mark.parametrize(("right", "sign"), [(" c ", 1), ("Put", -1)])
def test_midpoint_and_greek_units(right: str, sign: int) -> None:
    """At zero carry and equal strikes, both rights have the same premium.

    Args:
        right: Option right in a supported spelling.
        sign: Positive for a call and negative for a put.
    """
    normal = statistics.NormalDist()
    # For T = 1 and volatility 0.20, d1 = 0.1 and d2 = -0.1.
    premium = 100 * (2 * normal.cdf(0.1) - 1)
    quote = dict(_QUOTE, right=right, bid=premium - 1, ask=premium + 1)
    with decimal.localcontext(prec=4):
        row = chain.analyze_chain(pd.DataFrame([quote])).iloc[0]
    assert row["status"] == "ok" and row["reason"] == ""
    assert row["mid"] == pytest.approx(premium, abs=1e-13)
    assert row["iv"] == pytest.approx(0.20, abs=1e-10)
    assert row["delta"] == pytest.approx(sign * normal.cdf(sign * 0.1))
    assert row["gamma"] == pytest.approx(normal.pdf(0.1) / 20)
    assert row["theta_day"] == pytest.approx(-10 * normal.pdf(0.1) / 365)
    assert row["vega_1pt"] == pytest.approx(normal.pdf(0.1))
    assert row["rho_1pt"] == pytest.approx(sign * normal.cdf(-sign * 0.1))


def test_mixed_markets() -> None:
    """Keep the good prices, repeated index labels and every source column."""
    quotes = pd.DataFrame(
        [
            _QUOTE,
            dict(_QUOTE, bid=10),
            dict(_QUOTE, ask=pd.NA),
            dict(_QUOTE, strike=80),
            dict(_QUOTE, right="P", bid=6, ask=7),
        ],
        index=pd.Index([9, 3, 9, 2, 3], name="tick"),
    ).assign(
        quote_id=["001", "002", "003", "004", "005"],
        desk=pd.Categorical(["a", "a", "a", "b", "b"]),
    )
    original = quotes.copy()
    result = chain.analyze_chain(quotes)
    pd.testing.assert_frame_equal(quotes, original)
    pd.testing.assert_frame_equal(result[quotes.columns], original)
    assert result["status"].tolist() == [
        "ok",
        "crossed",
        "invalid",
        "no_iv",
        "ok",
    ]
    assert result["reason"].str.len().gt(0).tolist() == [
        False,
        True,
        True,
        True,
        False,
    ]
    assert "ask" in result["reason"].iloc[2]
    assert "bounds" in result["reason"].iloc[3]
    assert result["mid"].iloc[1:3].isna().all()
    assert result["mid"].iloc[3] == 8
    assert result[_RESULTS].iloc[1:4].isna().all().all()
    assert result["delta"].iloc[0] > 0 > result["delta"].iloc[4]


def test_vendor_columns_and_dividends() -> None:
    """Use a dividend-paying put with a negative rate and a repeated index."""
    rate = -0.02
    premium = math.exp(-rate) * 100 * math.erf(0.1 / math.sqrt(2))
    contract = dict(
        _QUOTE, risk_free_rate=rate, right="P", bid=premium, ask=premium
    )
    quotes = pd.DataFrame([contract, contract]).rename(columns={"strike": "K"})
    quotes["q"] = [decimal.Decimal("-0.02"), decimal.Decimal("0.03")]
    quotes.index = pd.MultiIndex.from_tuples([("A", 4), ("A", 4)])
    columns = {"strike": "K", "dividend_yield": "q"}
    result = chain.analyze_chain(quotes, columns=columns)
    pd.testing.assert_frame_equal(result[quotes.columns], quotes)
    assert "strike" not in result and "dividend_yield" not in result
    assert result["iv"].iloc[0] == pytest.approx(0.20, abs=1e-10)
    assert 0 < result["iv"].iloc[1] < result["iv"].iloc[0]


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("right", "straddle", "right"),
        ("style", "American", "European"),
        ("spot", 0, "spot"),
        ("strike", -1, "strike"),
        ("time_to_expiry_years", 0, "time_to_expiry_years"),
        ("risk_free_rate", "3%", "risk_free_rate"),
        ("dividend_yield", math.inf, "dividend_yield"),
        ("ask", "1_0", "ask"),
        ("ask", "", "ask"),
        ("bid", "NaN", "bid"),
        ("bid", -0.01, "negative"),
        ("bid", "1e-900", "bid"),
        ("ask", "1e900", "ask"),
    ],
)
def test_invalid_quote(field: str, value: object, reason: str) -> None:
    """Reject malformed fields with a useful reason.

    Args:
        field: Input column name.
        value: Malformed input.
        reason: Expected diagnostic fragment.
    """
    result = chain.analyze_chain(pd.DataFrame([{**_QUOTE, field: value}]))
    assert result["status"].iloc[0] == "invalid"
    assert reason in result["reason"].iloc[0]
    assert result[["mid", *_RESULTS]].isna().all().all()


def test_optional_identifiers() -> None:
    """Reject every copy of a duplicate ID, blanks and missing values."""
    quotes = pd.DataFrame([_QUOTE] * 5).assign(
        code=["A", " A ", " ", None, "B"],
        style=" european ",
    )
    result = chain.analyze_chain(quotes, columns={"quote_id": "code"})
    assert result["status"].tolist() == ["invalid"] * 4 + ["ok"]
    assert result["reason"].iloc[:4].str.contains("quote ID").all()
    assert result["code"].equals(quotes["code"])


@pytest.mark.parametrize("right", ["call", "put"])
def test_limiting_prices_and_search_range(right: str) -> None:
    """Distinguish limiting prices from a root beyond the volatility cap.

    Args:
        right: Option right to invert.
    """
    prices = [0, 100, 101, 99.99, 8]
    quotes = pd.DataFrame(
        [dict(_QUOTE, right=right, bid=p, ask=p) for p in prices]
    )
    result = chain.analyze_chain(quotes)
    assert result["status"].tolist() == ["no_iv"] * 4 + ["ok"]
    assert result["mid"].tolist() == prices
    assert result["reason"].iloc[:3].str.contains("bound").all()
    assert "converge" in result["reason"].iloc[3]
    assert result[_RESULTS].iloc[:4].isna().all().all()


def test_sensitivity_overflow() -> None:
    """Keep unrepresentable gamma out of a downstream risk calculation."""
    tiny = dict(
        _QUOTE, spot="1e-308", strike="1e-308", bid="8e-310", ask="8e-310"
    )
    result = chain.analyze_chain(pd.DataFrame([tiny, _QUOTE]))
    assert result["status"].tolist() == ["no_iv", "ok"]
    assert "sensitivity" in result["reason"].iloc[0]
    assert result[_RESULTS].iloc[0].isna().all()


def test_empty_frame() -> None:
    """Even with no rows the result has all output columns and float types."""
    quotes = pd.DataFrame(columns=list(_QUOTE))
    result = chain.analyze_chain(quotes)
    assert result.empty
    assert result.columns.tolist() == [
        *_QUOTE,
        "status",
        "reason",
        "mid",
        *_RESULTS,
    ]
    assert result[["mid", *_RESULTS]].dtypes.eq("float64").all()


def test_structure_errors() -> None:
    """Raise before pricing if source columns would be ambiguous or lost."""
    quotes = pd.DataFrame([_QUOTE])
    with pytest.raises(TypeError, match="DataFrame"):
        chain.analyze_chain([_QUOTE])
    with pytest.raises(ValueError, match="missing columns: spot"):
        chain.analyze_chain(quotes.drop(columns=["spot"]))
    with pytest.raises(ValueError, match="duplicate column"):
        chain.analyze_chain(quotes.rename(columns={"ask": "bid"}))
    for name in ("status", "reason", "mid", *_RESULTS):
        with pytest.raises(
            ValueError, match=f"existing output columns: {name}"
        ):
            chain.analyze_chain(quotes.assign(**{name: 1}))
    with pytest.raises(TypeError, match="map"):
        chain.analyze_chain(quotes, columns=["bid"])
    with pytest.raises(TypeError, match="column name"):
        chain.analyze_chain(quotes, columns={"bid": 1})
    with pytest.raises(ValueError, match="unknown input field"):
        chain.analyze_chain(quotes, columns={"K": "strike"})
    with pytest.raises(ValueError, match="distinct source"):
        chain.analyze_chain(quotes, columns={"bid": "ask"})
    with pytest.raises(ValueError, match="missing columns: id"):
        chain.analyze_chain(quotes, columns={"quote_id": "id"})


def test_missing_pandas() -> None:
    """Explain the optional dependency at call time."""
    with mock.patch.dict(sys.modules, {"pandas": None}):
        with pytest.raises(ImportError, match="pandas>=2,<4"):
            chain.analyze_chain(None)


def test_broken_pandas_installation() -> None:
    """Preserve the original error if a dependency of pandas is absent."""
    error = ModuleNotFoundError("missing dependency", name="dependency")
    with mock.patch("importlib.import_module", side_effect=error):
        with pytest.raises(ModuleNotFoundError, match="missing dependency"):
            chain.analyze_chain(None)
