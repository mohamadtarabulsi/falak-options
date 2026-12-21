# SPDX-License-Identifier: Apache-2.0
"""Cash schedules and interpolation at lattice ex-dividend dates."""

import bisect
from collections import abc
import decimal

from falak_options import black_scholes

_ZERO = decimal.Decimal(0)
MAX_PADDING = 8192
DividendSchedule = abc.Sequence[tuple[decimal.Decimal, decimal.Decimal]]


def validated(
    inputs: black_scholes.PricingInputs, dividends: DividendSchedule
) -> DividendSchedule:
    """Validate cash payments and return those on or before expiry.

    Args:
        inputs: Contract and market assumptions.
        dividends: Pairs of years to ex-date and cash per share.

    Returns:
        Active payments in chronological order.

    Raises:
        ValueError: Invalid payments, insufficient spot or a simultaneous yield.
        TypeError: An ex-date or amount is not a Decimal.
    """
    if dividends and inputs.dividend_yield:
        raise ValueError(
            "A yield and cash dividends would double-count payouts"
        )
    cleaned = []
    for time, amount in dividends:
        for value in (time, amount):
            if not isinstance(value, decimal.Decimal):
                raise TypeError("Dividend dates and amounts must be Decimal")
            if not value.is_finite():
                raise ValueError("Dividend dates and amounts must be finite")
        if time <= 0:
            raise ValueError("Dividend ex-time must be positive")
        if amount <= 0:
            raise ValueError("Dividend amount must be positive")
        if amount >= inputs.spot:
            raise ValueError("Individual dividends must be smaller than spot")
        if time <= inputs.time_to_expiry_years:
            cleaned.append((time, amount))
    total = sum(
        amount * (-inputs.risk_free_rate * time).exp()
        for time, amount in cleaned
    )
    if total >= inputs.spot:
        raise ValueError("Dividend present value exceeds available spot")
    return sorted(cleaned)


def by_step(
    dividends: DividendSchedule, dt: decimal.Decimal, steps: int
) -> dict[int, decimal.Decimal]:
    """Combine cash payments assigned to the same nearest ex-date step.

    Args:
        dividends: Validated schedule.
        dt: Years per step.
        steps: Tree depth.

    Returns:
        Total cash per share paid at each affected step.
    """
    drops = {}
    for time, amount in dividends:
        step = max(1, min(round(time / dt), steps))
        drops[step] = drops.get(step, _ZERO) + amount
    return drops


def shift(
    nodes: list[decimal.Decimal],
    values: list[decimal.Decimal],
    drop: decimal.Decimal,
    at_zero: decimal.Decimal,
) -> list[decimal.Decimal]:
    """Evaluate holding values at the stock prices after a cash payment.

    Args:
        nodes: Ascending stock prices before the payment.
        values: Option values on the same grid after the payment.
        drop: Cash per share due on this step.
        at_zero: Exact option value if the payment exhausts the stock.

    Returns:
        Nonnegative holding values interpolated on the shifted grid.
    """
    shifted = []
    for node in nodes:
        target = max(_ZERO, node - drop)
        # Zero is absorbing. Extrapolating the first two positive nodes
        # can invent a large early-exercise premium at this boundary.
        high = bisect.bisect_left(nodes, target)
        low_price = nodes[high - 1] if high else _ZERO
        low_value = values[high - 1] if high else at_zero
        weight = (target - low_price) / (nodes[high] - low_price)
        shifted.append(low_value + weight * (values[high] - low_value))
    return shifted


def log_drop(
    spot: decimal.Decimal,
    drops: dict[int, decimal.Decimal],
    steps: int,
) -> decimal.Decimal:
    """Measure the log-price range required for cash interpolation.

    Args:
        spot: Current stock price.
        drops: Total cash per share at each payment step.
        steps: Tree depth.

    Returns:
        Log-price decrease after all preterminal drops, or infinity if the
        remaining spot is nonpositive. Terminal payoffs need no interpolation.
    """
    total = sum(amount for step, amount in drops.items() if step < steps)
    if total >= spot:
        return decimal.Decimal("Infinity")
    return -((spot - total) / spot).ln()


def padding(
    spot: decimal.Decimal,
    drops: dict[int, decimal.Decimal],
    steps: int,
    up: decimal.Decimal,
) -> int | None:
    """Count the extra grid intervals needed to span pre-expiry payouts.

    Args:
        spot: Current stock price.
        drops: Total cash per share at each payment step.
        steps: Tree depth.
        up: One-step stock price multiplier on an up move.

    Returns:
        Extra nodes per level, or None if the grid would exceed 8192 extra
        nodes. Terminal payments use exact payoffs without interpolation.
    """
    width = log_drop(spot, drops, steps)
    if not width:
        return 0
    # Adjacent nodes differ by up squared. Truncating the extension can
    # put the entire post-dividend distribution below the interpolation grid.
    intervals = width / (2 * up.ln())
    if intervals > MAX_PADDING:
        return None
    # The first down move lowers the post-payment spot slightly more than
    # the same percentage move on the already reduced stock. Reserve one
    # more interpolation cell to avoid a jump when the grid gains a node.
    count = int(intervals.to_integral_value(decimal.ROUND_CEILING))
    return min(MAX_PADDING, count + 1)
