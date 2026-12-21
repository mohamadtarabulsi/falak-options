# SPDX-License-Identifier: Apache-2.0
"""Stress European batch pricing across tails, cutoffs and negative rates."""

import argparse
import decimal
import time

import numpy as np

from falak_options import batch
from falak_options import black_scholes

_SEED = 85031


def _contracts(size: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(_SEED)
    spot = 10.0 ** rng.uniform(-4, 6, size)
    strike = spot * 10.0 ** rng.uniform(-2, 2, size)
    expiry = 10.0 ** rng.uniform(-14, 2, size)
    rate = rng.uniform(-0.1, 0.25, size)
    volatility = 10.0 ** rng.uniform(-10, 1, size)
    dividend = rng.uniform(-0.05, 0.15, size)
    # Interleave exact boundary, at-the-money and ordinary diffusion cases.
    expiry[::12] = 0
    volatility[1::12] = 0
    expiry[2::12] = 1e-12
    volatility[3::12] = 1e-8
    strike[4::12] = spot[4::12]
    dividend[4::12] = rate[4::12]
    strike[5::12] = spot[5::12] * np.exp(
        (rate[5::12] - dividend[5::12]) * expiry[5::12]
    )
    expiry[6::12] = 100
    volatility[6::12] = 10
    for group in (slice(7, None, 12), slice(8, None, 12)):
        count = len(spot[group])
        expiry[group] = rng.uniform(0.05, 5, count)
        volatility[group] = rng.uniform(0.1, 1.5, count)
        strike[group] = spot[group] * rng.uniform(0.5, 2, count)
    return dict(
        spot=spot,
        strike=strike,
        time_to_expiry_years=expiry,
        risk_free_rate=rate,
        volatility=volatility,
        dividend_yield=dividend,
        is_call=rng.random(size) < 0.5,
    )


def _check_bounds(
    data: dict[str, np.ndarray], prices: np.ndarray, workers: int
) -> np.ndarray:
    opposite = batch.european_prices(
        **{**data, "is_call": ~data["is_call"]}, workers=workers
    )
    expiry = data["time_to_expiry_years"]
    stock = data["spot"] * np.exp(-data["dividend_yield"] * expiry)
    bond = data["strike"] * np.exp(-data["risk_free_rate"] * expiry)
    scale = np.maximum(stock, bond)
    tolerance = 8 * np.finfo(float).eps * scale
    calls = np.where(data["is_call"], prices, opposite)
    puts = np.where(data["is_call"], opposite, prices)
    if not np.all(
        np.isfinite(calls)
        & np.isfinite(puts)
        & (calls >= np.maximum(stock - bond, 0))
        & (puts >= np.maximum(bond - stock, 0))
        & (calls <= stock + tolerance)
        & (puts <= bond + tolerance)
        & (np.abs((calls - puts) - (stock - bond)) <= tolerance)
    ):
        raise ArithmeticError("Nonfinite price, bound or parity failure")
    return scale


def _compare_scalar(
    data: dict[str, np.ndarray], prices: np.ndarray, scale: np.ndarray
) -> None:
    pricer = black_scholes.BlackScholesPricer()
    sample = min(1200, prices.size)
    # Draw across all twelve groups, including the deliberate stress cases.
    rng = np.random.default_rng(_SEED)
    rows = np.concatenate(
        [
            group
            + 12
            * rng.choice(
                (prices.size - group + 11) // 12,
                (sample - group + 11) // 12,
                replace=False,
            )
            for group in range(min(sample, 12))
        ]
    )
    worst = 0.0
    for row in rows:
        values = {
            key: decimal.Decimal(str(float(array[row])))
            for key, array in data.items()
            if key != "is_call"
        }
        right = (
            black_scholes.OptionRight.CALL
            if data["is_call"][row]
            else black_scholes.OptionRight.PUT
        )
        inputs = black_scholes.PricingInputs(**values, right=right)
        expected = float(pricer.price(inputs).theo_price)
        error = abs(prices[row] - expected) / scale[row]
        if not error <= 1e-13:
            raise ArithmeticError(f"Scaled error {error} at {inputs}")
        worst = max(worst, error)
    print(f"{sample} scalar checks, maximum scaled error {worst:.4g}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=2_000_000)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.size < 1 or args.workers < 1:
        parser.error("size and workers must be positive")
    data = _contracts(args.size)
    print(f"{args.size:,} contracts, seed {_SEED}")
    start = time.perf_counter()
    serial = batch.european_prices(**data)
    split = time.perf_counter()
    parallel = batch.european_prices(**data, workers=args.workers)
    end = time.perf_counter()
    print(
        f"1 worker {split - start:.3f}s, "
        f"{args.workers} workers {end - split:.3f}s"
    )
    np.testing.assert_array_equal(serial, parallel)
    scale = _check_bounds(data, parallel, args.workers)
    _compare_scalar(data, parallel, scale)
    print("All checks passed")


if __name__ == "__main__":
    main()
