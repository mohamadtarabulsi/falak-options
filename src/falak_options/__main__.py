# SPDX-License-Identifier: Apache-2.0
"""Command line interface for pricing an options CSV."""

# Python requires __main__.py for execution with python -m falak_options.
# pylint: disable=invalid-name

import argparse
from collections import abc
import csv
import dataclasses
import io
import os
import pathlib
import sys
import tempfile

from falak_options import quote_csv
from falak_options import settings as config

# pylint: enable=invalid-name


def _write_output(path: pathlib.Path, output: str) -> None:
    """Publish a complete CSV without replacing another writer's file."""
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        pending = pathlib.Path(folder) / "prices.csv"
        with pending.open("x", encoding="utf-8", newline="") as target:
            target.write(output)
            target.flush()
            os.fsync(target.fileno())
        # Creating a hard link fails atomically if the destination exists.
        os.link(pending, path)


def _audit_output(prices: list[quote_csv.QuoteAudit]) -> str:
    """Keep a stable header and leave unavailable measurements empty."""
    stream = io.StringIO(newline="")
    fields = [field.name for field in dataclasses.fields(quote_csv.QuoteAudit)]
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(fields)
    for price in prices:
        writer.writerow(dataclasses.astuple(price))
    return stream.getvalue()


def main(argv: abc.Sequence[str] | None = None) -> None:
    """Price a CSV and write the result only after all contracts succeed.

    Args:
        argv: Arguments without the program name. Defaults to sys.argv[1:].

    Raises:
        SystemExit: The user requested help or the command failed.
    """
    parser = argparse.ArgumentParser(
        description="Price European and American options from a UTF-8 CSV.",
        allow_abbrev=False,
    )
    parser.add_argument("quotes", type=pathlib.Path, help="input CSV path")
    parser.add_argument(
        "-o",
        "--output",
        type=pathlib.Path,
        help="new CSV path (default: stdout)",
    )
    parser.add_argument(
        "--audit",
        action="store_true",
        help="include quote_id when present, unrounded prices and diagnostics",
    )
    parser.add_argument(
        "--market",
        action="store_true",
        help="include audit columns and compare each price with bid and ask",
    )
    defaults = config.GreeksSettings()
    parser.add_argument(
        "--steps",
        type=int,
        default=defaults.crr_steps,
        help="initial American tree depth (default: %(default)s)",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=defaults.crr_max_steps,
        help="maximum American tree depth (default: %(default)s)",
    )
    parser.add_argument(
        "--price-tolerance",
        metavar="AMOUNT",
        help="check successive American prices to within AMOUNT per unit",
    )
    args = parser.parse_args(argv)
    try:
        controls = config.GreeksSettings(
            crr_steps=args.steps,
            crr_max_steps=args.max_steps,
            crr_price_tolerance=args.price_tolerance,
        )
        if args.audit or args.market:
            output = _audit_output(
                quote_csv.audit_csv(
                    args.quotes, settings=controls, market=args.market
                )
            )
        else:
            prices = quote_csv.price_csv(args.quotes, settings=controls)
            output = "line,price_per_unit\n" + "".join(
                f"{price.line},{price.price_per_unit:.4f}\n" for price in prices
            )
        if args.output is None:
            sys.stdout.write(output)
        else:
            _write_output(args.output, output)
    except FileExistsError:
        parser.error(f"{args.output} already exists. Choose a new output path.")
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
