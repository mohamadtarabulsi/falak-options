# SPDX-License-Identifier: Apache-2.0
"""Compare the offline calculator with the Decimal pricing implementation."""

import ast
import decimal
import json
import pathlib
import shutil
import subprocess

import pytest

from falak_options import black_scholes

_NODE = shutil.which("node")
_PAGE = pathlib.Path(__file__).resolve().parents[1] / "docs" / "index.html"


@pytest.mark.skipif(_NODE is None, reason="Node.js runs the site JavaScript")
def test_browser_prices_and_greeks_match_decimal_model():
    """Exercise both rights, rates, yield and the model cutoffs."""
    source = _PAGE.read_text(encoding="utf-8")
    script = source.split('<script id="pricing">')[1].split("</script>")[0]
    script += """
const cases = JSON.parse(require("fs").readFileSync(0, "utf8"));
console.log(JSON.stringify(cases.map(p => [price(p), pythonExample(p)])));
"""
    cases = [
        {
            "spot": spot,
            "strike": 100,
            "time": time,
            "vol": vol,
            "rate": rate,
            "yield": dividend,
            "right": right,
        }
        for spot in (20, 90, 100, 110, 200)
        for time, vol, rate, dividend in (
            (1, 20, 5, 0),
            (0.15, 35, -3, 2.5),
            (20, 300, -10, 30),
            (0, 20, 5, 0),
            (1e-12, 20, 5, 0),
            (1, 1e-6, 0, 0),
            (1, 0, -10, 1),
        )
        for right in ("CALL", "PUT")
    ]
    result = subprocess.run(
        [_NODE, "-e", script],
        input=json.dumps(cases),
        text=True,
        check=True,
        capture_output=True,
        timeout=15,
    )
    model = black_scholes.BlackScholesPricer()
    for terms, output in zip(cases, json.loads(result.stdout), strict=True):
        prices, example = output
        ast.parse(example)
        contract = black_scholes.PricingInputs(
            spot=decimal.Decimal(terms["spot"]),
            strike=decimal.Decimal(terms["strike"]),
            time_to_expiry_years=decimal.Decimal(str(terms["time"])),
            volatility=decimal.Decimal(str(terms["vol"])) / 100,
            risk_free_rate=decimal.Decimal(terms["rate"]) / 100,
            dividend_yield=decimal.Decimal(str(terms["yield"])) / 100,
            right=black_scholes.OptionRight[terms["right"]],
        )
        reference = model.price(contract)
        assert prices == pytest.approx(
            {
                "value": float(reference.theo_price),
                "delta": float(reference.delta),
                "gamma": float(reference.gamma),
                "vega": float(reference.vega / 100),
            },
            abs=1e-10,
            rel=1e-9,
        ), terms
