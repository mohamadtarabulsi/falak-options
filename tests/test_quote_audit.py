# SPDX-License-Identifier: Apache-2.0
"""Exercise full-precision comparisons through the API and command line."""

import csv
import decimal
import io
import pathlib

import pytest

from falak_options import __main__ as cli
from falak_options import quote_csv
from falak_options import settings

_EXAMPLES = pathlib.Path(__file__).resolve().parents[1] / "examples"
_HEADER = (
    "style,right,spot,strike,time_to_expiry_years,risk_free_rate,"
    "volatility,dividend_yield,quote_id,bid,ask\n"
)
_EXPIRED = "European,C,110,100,0,0,0.3,0,"
_D = decimal.Decimal


def test_market_spreads_and_lattice() -> None:
    """Report the actual refined depth and retain all model digits."""
    path = _EXAMPLES / "market.csv"
    controls = settings.GreeksSettings(crr_price_tolerance=_D("0.01"))
    results = quote_csv.audit_csv(path, settings=controls, market=True)
    assert len(results) == 3
    european, american, call = results[0], results[1], results[2]
    assert european.position == "inside" and european.gap_per_unit == 0
    assert european.early_exercise_premium == 0
    assert european.steps is None and european.price_change is None
    assert american.european_price == european.price_per_unit
    assert american.steps == 256 and 0 < american.price_change <= _D("0.01")
    assert american.position == "above_ask"
    assert american.early_exercise_premium > 0
    assert call.position == "below_bid"
    with decimal.localcontext() as context:
        context.prec = 45
        assert american.gap_per_unit == american.price_per_unit - american.ask
        assert call.gap_per_unit == call.price_per_unit - call.bid


def test_without_market_data(capsys) -> None:
    """Audit requires neither a quote ID nor market quotes."""
    path = _EXAMPLES / "quotes.csv"
    cli.main([str(path), "--audit"])
    rows = list(csv.DictReader(io.StringIO(capsys.readouterr().out)))
    for original, row in zip(quote_csv.price_csv(path), rows, strict=True):
        assert row["quote_id"] == row["bid"] == row["position"] == ""
        assert _D(row["price_per_unit"]) == original.price_per_unit
    with pytest.raises(ValueError, match="requires bid and ask"):
        quote_csv.audit_csv(path, market=True)


@pytest.mark.parametrize(
    ("bid", "ask", "position", "gap"),
    [
        ("10", "10", "inside", "0"),
        ("9", "10", "inside", "0"),
        ("10", "11", "inside", "0"),
        ("10.000001", "11", "below_bid", "-0.000001"),
        ("9", "9.999999", "above_ask", "0.000001"),
    ],
)
def test_exact_boundaries(tmp_path, capsys, bid, ask, position, gap) -> None:
    """Classify at full precision and quote identifiers containing commas."""
    path = tmp_path / "input.csv"
    path.write_text(
        _HEADER + _EXPIRED + f'"abc,123",{bid},{ask}\n', encoding="utf-8"
    )
    cli.main([str(path), "--market"])
    (row,) = csv.DictReader(io.StringIO(capsys.readouterr().out))
    assert row["quote_id"] == "abc,123"
    assert row["position"] == position
    assert _D(row["gap_per_unit"]) == _D(gap)


@pytest.mark.parametrize(
    "tail",
    [
        " same ,0,1",
        ",0,1",
        "=SUM(A1),0,1",
        "bad\tname,0,1",
        "id,-1,1",
        "id,2,1",
        "id,0,",
        "id,NaN,1",
        "id,0,Infinity",
    ],
)
def test_invalid_comparison_is_atomic(tmp_path, capsys, tail) -> None:
    """Reject the whole market run while keeping legacy imports permissive."""
    path, output = tmp_path / "input.csv", tmp_path / "out.csv"
    path.write_text(
        _HEADER + _EXPIRED + "same,0,1\n" + _EXPIRED + tail + "\n",
        encoding="utf-8",
    )
    with pytest.raises(SystemExit) as error:
        cli.main([str(path), "--market", "--output", str(output)])
    captured = capsys.readouterr()
    assert error.value.code == 2
    assert "line 3" in captured.err
    assert not output.exists() and not captured.out
    assert len(quote_csv.price_csv(path)) == 2


def test_distant_decimal_places(tmp_path) -> None:
    """Retain a tiny model price when comparing with a much larger bid."""
    path = tmp_path / "tiny.csv"
    path.write_text(
        _HEADER + "European,C,100,120,1,0,.03,0,tiny,.01,.02\n",
        encoding="utf-8",
    )
    quotes = quote_csv.audit_csv(path, market=True)
    assert len(quotes) == 1
    quote = quotes[0]
    with decimal.localcontext() as context:
        context.prec = 80
        assert quote.position == "below_bid"
        assert quote.gap_per_unit + quote.bid == quote.price_per_unit


def test_extreme_gap_rejected(tmp_path) -> None:
    """Reject a gap that cannot be represented exactly within the limit."""
    path = tmp_path / "huge.csv"
    path.write_text(
        _HEADER + _EXPIRED + "huge,1e900000,1e900000\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="line 2: pricing exceeded"):
        quote_csv.audit_csv(path, market=True)
