# SPDX-License-Identifier: Apache-2.0
"""Cross-validate interpolated SPXW calls on Cboe's 2023-08-25 sample."""

import argparse
import collections
import csv
import datetime
from decimal import Decimal
import hashlib
import io
import pathlib
import statistics
import zipfile

from falak_options import surface

_SHA256 = "981be1aafe6970e798d5be42f049e6c5b6e507f01cb1509ab513e9bc2e08da24"
_FILE = "UnderlyingOptionsEODCalcs_2023-08-25_cgi_or_historical.csv"


def _chains(rows):
    result = collections.defaultdict(dict)
    for row in rows:
        if row["root"] != "SPXW":
            continue
        days = (
            datetime.date.fromisoformat(row["expiration"])
            - datetime.date.fromisoformat(row["quote_date"])
        ).days
        strike = Decimal(row["strike"])
        spot = Decimal(row["active_underlying_price_1545"])
        if not (7 <= days <= 90 and abs(strike / spot - 1) <= Decimal("0.03")):
            continue
        bid, ask = Decimal(row["bid_1545"]), Decimal(row["ask_1545"])
        if 0 < bid <= ask:
            result[days][strike, row["option_type"]] = bid, ask
    return result


def _mid(quote):
    return sum(quote) / 2


def _carry(chain, strikes):
    # C - P = DF * (F - K). Fit the slope from all pairs of training
    # strikes, then the intercept, using medians to limit outlier influence.
    spreads = {k: _mid(chain[k, "C"]) - _mid(chain[k, "P"]) for k in strikes}
    discount = statistics.median(
        (spreads[a] - spreads[b]) / (b - a)
        for a in strikes
        for b in strikes
        if a < b
    )
    if discount <= 0:
        raise ValueError("Nonpositive fitted discount factor")
    forward = statistics.median(k + spreads[k] / discount for k in strikes)
    return forward, discount


def _evaluate(chains):
    errors = []
    inside = rejected = 0
    training = []
    for days, chain in chains.items():
        strikes = sorted(
            k for k, side in chain if side == "C" and (k, "P") in chain
        )
        if len(strikes) < 5:
            raise ValueError("At least five paired strikes required")
        fit = strikes[::2]
        forward, discount = _carry(chain, fit)
        time = Decimal(days) / 365
        quotes = [
            surface.CallQuote(time, k, _mid(chain[k, "C"]), forward, discount)
            for k in fit
        ]
        training.extend(quotes)
        for left, test, right in zip(quotes, strikes[1::2], quotes[1:]):
            if surface.screen_quotes([left, right]):
                rejected += 1
                continue
            estimate = surface.VolatilitySurface([left, right]).call_price(
                time, strike=test, forward=forward, discount_factor=discount
            )
            bid, ask = chain[test, "C"]
            errors.append(abs(estimate - _mid((bid, ask))))
            inside += int(bid <= estimate <= ask)
    print(
        "Training grid flags",
        dict(
            collections.Counter(
                issue.rule for issue in surface.screen_quotes(training)
            )
        ),
    )
    print(
        f"{len(chains)} expiries, {len(training)} training calls, "
        f"{len(errors)} scored, {rejected} rejected, {inside} inside spread"
    )
    print(
        f"MAE {statistics.mean(errors):.6f}, "
        f"median {statistics.median(errors):.6f}, max {max(errors):.6f}"
    )
    return len(errors), rejected, inside


def main() -> None:
    """Read a local, hash-checked ZIP. See docs/market.md for acquisition."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=pathlib.Path)
    payload = parser.parse_args().archive.read_bytes()
    if hashlib.sha256(payload).hexdigest() != _SHA256:
        raise SystemExit("Unexpected sample. Review the data before use.")
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        with archive.open(_FILE) as stream:
            chains = _chains(csv.DictReader(io.TextIOWrapper(stream, "utf-8")))
    if _evaluate(chains) != (549, 0, 536):
        raise SystemExit("Unexpected coverage on the pinned SPXW sample.")


if __name__ == "__main__":
    main()
