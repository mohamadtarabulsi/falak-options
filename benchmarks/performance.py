# SPDX-License-Identifier: Apache-2.0
"""Check scalar pricing results and wall time on a fixed synthetic put."""

import decimal
import statistics
import time

from falak_options import black_scholes
from falak_options import crr_american
from falak_options import settings

_MAX_SECONDS = 0.5
_PUT = black_scholes.PricingInputs(
    spot=decimal.Decimal(100),
    strike=decimal.Decimal(100),
    time_to_expiry_years=decimal.Decimal("0.5"),
    risk_free_rate=decimal.Decimal("0.04"),
    volatility=decimal.Decimal("0.20"),
    right=black_scholes.OptionRight.PUT,
)


def _measure(steps: int, count: int, expected: str) -> None:
    """Use zero steps for the analytical price and positive depths for CRR."""
    if steps:
        name = f"American {steps} steps"
        pricer = crr_american.CrrAmericanPricer(
            settings=settings.GreeksSettings(crr_steps=steps)
        )
    else:
        name = "European"
        pricer = black_scholes.BlackScholesPricer()
    samples = []
    for trial in range(6):
        start = time.perf_counter()
        results = [pricer.price(_PUT) for _ in range(count)]
        elapsed = time.perf_counter() - start
        for result in results:
            price = f"{result.theo_price:.8f}"
            depth = getattr(result, "steps", 0)
            if price != expected or depth != steps:
                raise SystemExit(f"{name}: got {price} using {depth} steps")
        if trial:  # Check the warm-up batch but exclude it from the median.
            samples.append(elapsed)
    median = statistics.median(samples)
    print(
        f"{name} x {count}: price {expected}, median {median:.6f} s, "
        f"limit {_MAX_SECONDS:.2f} s"
    )
    if median > _MAX_SECONDS:
        raise SystemExit(f"{name} exceeded the time limit")


def main() -> None:
    """Run batches large enough to time the fast analytical path reliably."""
    _measure(0, 500, "4.64694534")
    _measure(128, 10, "4.82218794")
    _measure(512, 1, "4.82635282")


if __name__ == "__main__":
    main()
