# SPDX-License-Identifier: Apache-2.0
"""Tests for CSV pricing, source locations and command output."""

import decimal
import os
import pathlib
import subprocess
import sys
from unittest import mock

import pytest

from falak_options import __main__ as cli
from falak_options import quote_csv

_TEMPLATE = (
    pathlib.Path(__file__).resolve().parents[1] / "examples" / "quotes.csv"
)
_HEADER = (
    "style,right,spot,strike,time_to_expiry_years,"
    "risk_free_rate,volatility,dividend_yield\n"
)
_ROW = "European,put,100,100,0.5,0.04,0.20,0\n"
_OUTPUT = "line,price_per_unit\n2,4.6469\n3,4.8222\n4,10.4506\n5,8.6525\n"


def test_template_prices() -> None:
    """The API preserves model precision for all four style and right pairs."""
    prices = quote_csv.price_csv(str(_TEMPLATE))
    assert [price.line for price in prices] == [2, 3, 4, 5]
    assert all(isinstance(p.price_per_unit, decimal.Decimal) for p in prices)
    assert [f"{p.price_per_unit:.10f}" for p in prices] == [
        "4.6469453443",
        "4.8221879381",
        "10.4505835722",
        "8.6525285539",
    ]


def test_custom_columns(tmp_path: pathlib.Path) -> None:
    """Preserve start lines across multiline metadata, BOM and CRLF.

    Args:
        tmp_path: Temporary directory for input data.
    """
    source = tmp_path / "custom.csv"
    source.write_text(
        "id,RIGHT,Style ,strike,spot,risk_free_rate,volatility,"
        "dividend_yield,time_to_expiry_years\r\n"
        '"trade,\r\none", C ,european,100,1.2e2,-.01,0,0,0\r\n'
        "two,p,AMERICAN,100,80,+.04,.2,0,0\r\n",
        encoding="utf-8-sig",
        newline="",
    )
    assert quote_csv.price_csv(source) == [
        quote_csv.QuotePrice(2, decimal.Decimal(20)),
        quote_csv.QuotePrice(4, decimal.Decimal(20)),
    ]


@pytest.mark.parametrize(
    ("text", "problem"),
    [
        ("", "line 1: expected a header"),
        (_HEADER, "line 2: no contracts"),
        (_HEADER.replace("spot", " Strike "), "line 1: duplicate"),
        (_HEADER.replace("spot", ""), "line 1: expected a header"),
        (_HEADER.replace("spot,", ""), "line 1: missing columns: spot"),
        (_HEADER + _ROW + "\n", "line 3: expected 8 fields"),
        (_HEADER + "European,C\n", "line 2: expected 8 fields"),
        (_HEADER + _ROW.strip() + ",extra", "line 2: expected 8 fields"),
        (_HEADER + _ROW + '"European,\ncall', "line 3: unexpected end"),
        (_HEADER + _ROW.replace("European", "other"), "line 2: style"),
        (_HEADER + _ROW.replace("put", "purchase"), "line 2: right"),
        (_HEADER + _ROW.replace("100,", "0,", 1), "line 2: spot"),
        (_HEADER + _ROW.replace("100,0.5", "-1,0.5"), "line 2: strike"),
        (_HEADER + _ROW.replace("0.5", "-1"), "line 2: time_to_expiry_years"),
        (_HEADER + _ROW.replace("0.20", "-.2"), "line 2: volatility"),
        (_HEADER + "American,P,100,100,1,.5,.001,0", "line 2: CRR"),
        (_HEADER + "European,C,100,100,1,-1e7,.2,0", "line 2: pricing"),
    ],
)
def test_bad_records(tmp_path: pathlib.Path, text: str, problem: str) -> None:
    """Report the source path, physical record start and reason for failure.

    Args:
        tmp_path: Temporary directory for input data.
        text: Invalid file contents.
        problem: Expected diagnostic.
    """
    source = tmp_path / "bad.csv"
    source.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError) as caught:
        quote_csv.price_csv(source)
    assert f"{source}, {problem}" in str(caught.value)


@pytest.mark.parametrize(
    "number",
    [
        "",
        "NaN",
        "Inf",
        "-Infinity",
        "0_5",
        "4%",
        '"0,04"',
        "1e9999999",
        "1e-9999999",
    ],
)
def test_invalid_number(tmp_path: pathlib.Path, number: str) -> None:
    """Reject malformed, nonfinite and out-of-range rates before pricing.

    Args:
        tmp_path: Temporary directory for input data.
        number: Invalid rate token.
    """
    source = tmp_path / "invalid.csv"
    source.write_text(_HEADER + _ROW.replace("0.04", number), encoding="utf-8")
    with pytest.raises(ValueError, match="line 2: .*risk_free_rate"):
        quote_csv.price_csv(source)


def test_invalid_encoding(tmp_path: pathlib.Path) -> None:
    """Identify files that cannot be decoded.

    Args:
        tmp_path: Temporary directory for input data.
    """
    source = tmp_path / "bad.csv"
    source.write_bytes(b"\xff\xfe")
    with pytest.raises(ValueError, match="bad.csv.*UTF-8"):
        quote_csv.price_csv(source)


def test_module_command() -> None:
    """Running the package writes only CSV data to standard output."""
    result = subprocess.run(
        [sys.executable, "-m", "falak_options", str(_TEMPLATE)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout == _OUTPUT
    assert not result.stderr


def test_output_file(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Create a fresh output file and refuse to replace an existing file.

    Args:
        tmp_path: Temporary directory for output data.
        capsys: Captured command streams.
    """
    target = tmp_path / "prices.csv"
    args = [str(_TEMPLATE), "--output", str(target)]
    cli.main(args)
    assert target.read_bytes() == _OUTPUT.encode("utf-8")
    assert not capsys.readouterr().out
    target.write_bytes(b"keep")
    with pytest.raises(SystemExit) as caught:
        cli.main(args)
    assert caught.value.code == 2
    assert "already exists" in capsys.readouterr().err
    assert target.read_bytes() == b"keep"
    assert list(tmp_path.iterdir()) == [target]


def test_file_size_limit(tmp_path: pathlib.Path) -> None:
    """A short write must leave neither a truncated price nor a staging file.

    Args:
        tmp_path: Directory for the attempted output.
    """
    pytest.importorskip("resource")
    # The limit would cut the first price to a valid-looking 4.6.
    command = (
        "import resource\n"
        "from falak_options import __main__\n"
        "resource.setrlimit(resource.RLIMIT_FSIZE, (25, 25))\n"
        "__main__.main()\n"
    )
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            command,
            str(_TEMPLATE),
            "--output",
            str(tmp_path / "prices.csv"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2
    assert "error:" in result.stderr
    assert not result.stdout
    assert not list(tmp_path.iterdir())


def test_link_failure(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Remove staged prices when the filesystem cannot create hard links.

    Args:
        tmp_path: Directory for the attempted output.
        capsys: Captured command streams.
    """
    target = tmp_path / "prices.csv"
    with mock.patch.object(os, "link", side_effect=OSError("no hard links")):
        with pytest.raises(SystemExit) as caught:
            cli.main([str(_TEMPLATE), "-o", str(target)])
    assert caught.value.code == 2
    assert "no hard links" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("to_file", [False, True])
def test_late_error(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str], to_file: bool
) -> None:
    """A later invalid row prevents earlier results from being published.

    Args:
        tmp_path: Temporary directory for input and output files.
        capsys: Captured command streams.
        to_file: Whether to request an output file.
    """
    source = tmp_path / "contracts.csv"
    source.write_text(
        _HEADER + _ROW + _ROW.replace("0.20", ""), encoding="utf-8"
    )
    target = tmp_path / "prices.csv"
    args = [str(source), "-o", str(target)] if to_file else [str(source)]
    with pytest.raises(SystemExit) as caught:
        cli.main(args)
    assert caught.value.code == 2
    streams = capsys.readouterr()
    assert not streams.out
    assert not target.exists()
    assert "contracts.csv, line 3" in streams.err
    assert "volatility" in streams.err


def test_missing_input(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Report file errors through the argument parser.

    Args:
        tmp_path: Temporary directory with no CSV.
        capsys: Captured command streams.
    """
    with pytest.raises(SystemExit) as caught:
        cli.main([str(tmp_path / "missing.csv")])
    assert caught.value.code == 2
    streams = capsys.readouterr()
    assert not streams.out
    assert "missing.csv" in streams.err
    assert "Traceback" not in streams.err
