# SPDX-License-Identifier: Apache-2.0
"""Chunked float64 European pricing with the optional vector dependencies."""

from __future__ import annotations

from concurrent import futures
import math

import numpy as np
from numpy import typing as npt
from scipy import special

from falak_options import settings as config

_DEFAULTS = config.GreeksSettings()
_MIN_TIME = float(_DEFAULTS.min_time_to_expiry_years)
_MIN_VOL = float(_DEFAULTS.min_volatility)


def _vectors(**inputs: npt.ArrayLike) -> dict[str, np.ndarray]:
    vectors = {}
    size = None
    for name, raw in inputs.items():
        if np.ma.isMaskedArray(raw):
            raise TypeError(f"{name} cannot be a masked array")
        array = np.asarray(raw)
        if array.ndim > 1:
            raise ValueError(f"{name} must be scalar or one-dimensional")
        if array.ndim:
            if size is not None and size != array.size:
                raise ValueError(f"Length mismatch at {name}")
            size = array.size
        if name == "is_call":
            if array.dtype.kind != "b":
                raise TypeError("is_call must be boolean")
        else:
            if array.dtype.kind not in "iuf":
                raise TypeError(f"{name} must be real numeric data")
            array = array.astype(np.float64, copy=False)
            if not np.isfinite(array).all():
                raise ValueError(f"{name} must be finite")
            if name in ("spot", "strike") and (array <= 0).any():
                raise ValueError(f"{name} must be positive")
            if (
                name in ("time_to_expiry_years", "volatility")
                and (array < 0).any()
            ):
                raise ValueError(f"{name} must be nonnegative")
        vectors[name] = array
    length = 1 if size is None else size
    return {key: np.broadcast_to(val, length) for key, val in vectors.items()}


def _probability_gap(
    center: np.ndarray, width: np.ndarray, lower_cdf: np.ndarray
) -> np.ndarray:
    gap = special.ndtr(center + width / 2) - lower_cdf
    # Very close CDFs can round to the same float. Integrate the second-order
    # Taylor expansion of the normal density about the interval's midpoint.
    small = (width < 1e-4) & (center > -10)
    if small.any():
        squared = center[small] ** 2
        step = width[small]
        density = np.exp(-squared / 2) / math.sqrt(2 * math.pi)
        gap[small] = step * density * (1 + (squared - 1) * step**2 / 24)
    return gap


def _prices(
    *,
    spot: np.ndarray,
    strike: np.ndarray,
    time_to_expiry_years: np.ndarray,
    risk_free_rate: np.ndarray,
    volatility: np.ndarray,
    is_call: np.ndarray,
    dividend_yield: np.ndarray,
) -> np.ndarray:
    with np.errstate(
        over="raise", invalid="raise", divide="raise", under="ignore"
    ):
        time = time_to_expiry_years
        stock = spot * np.exp(-dividend_yield * time)
        bond = strike * np.exp(-risk_free_rate * time)
        low = np.minimum(stock, bond)
        high = np.maximum(stock, bond)
        if (low == 0).any():
            raise FloatingPointError("Discounted amount underflowed")
        # Evaluate the cheaper right first. Both rights share its time value.
        live = (time > _MIN_TIME) & (volatility > _MIN_VOL)
        width = np.where(live, volatility * np.sqrt(time), 1.0)
        # log1p preserves close strikes. Separate logs avoid underflow of
        # low / high when the two amounts differ by hundreds of orders.
        log_ratio = np.log(low) - np.log(high)
        nearby = low > high / 2
        np.log1p((low - high) / high, where=nearby, out=log_ratio)
        center = log_ratio / width
        lower_cdf = special.ndtr(center - width / 2)
        gap = _probability_gap(center, width, lower_cdf)
        premium = low * gap - (high - low) * lower_cdf
        intrinsic = np.maximum(np.where(is_call, stock - bond, bond - stock), 0)
        return intrinsic + np.where(live, np.clip(premium, 0, low), 0)


def european_prices(
    *,
    spot: npt.ArrayLike,
    strike: npt.ArrayLike,
    time_to_expiry_years: npt.ArrayLike,
    risk_free_rate: npt.ArrayLike,
    volatility: npt.ArrayLike,
    is_call: npt.ArrayLike,
    dividend_yield: npt.ArrayLike = 0.0,
    workers: int = 1,
    chunk_size: int = 65536,
) -> np.ndarray:
    """Calculate Black-Scholes-Merton prices for equal-length vectors.

    Each market input can be a scalar shared by all rows. Keep inputs
    unchanged until this call returns. Uses the default scalar expiry and
    volatility thresholds and discounted intrinsic value at the boundaries.

    Args:
        spot: Positive prices per underlying unit.
        strike: Positive exercise prices.
        time_to_expiry_years: Nonnegative remaining lives.
        risk_free_rate: Continuously compounded annual rates as fractions.
        volatility: Nonnegative annualized fractions.
        is_call: Booleans, True for calls and False for puts.
        dividend_yield: Annual continuous yields as fractions.
        workers: Maximum concurrent threads. One runs in the calling thread.
        chunk_size: Maximum rows per block per worker.

    Returns:
        One float64 price per row in input order, or a one-element array
        if all inputs are scalar. Deep tail premiums can round to zero.

    Raises:
        TypeError: A vector has an unsupported dtype or a mask.
        ValueError: Inputs are nonfinite, inconsistent or outside their domain.
        FloatingPointError: Discounts or intermediates exceed float64 range.
    """
    for count in (workers, chunk_size):
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError("workers and chunk_size must be positive integers")
    vectors = _vectors(
        spot=spot,
        strike=strike,
        time_to_expiry_years=time_to_expiry_years,
        risk_free_rate=risk_free_rate,
        volatility=volatility,
        is_call=is_call,
        dividend_yield=dividend_yield,
    )
    size = vectors["spot"].size
    prices = np.empty(size, dtype=np.float64)
    threads = min(workers, (size + chunk_size - 1) // chunk_size)

    def fill(worker: int) -> None:
        # Round-robin chunks keep writes disjoint with one future per worker.
        for start in range(worker * chunk_size, size, threads * chunk_size):
            block = slice(start, start + chunk_size)
            prices[block] = _prices(
                **{key: val[block] for key, val in vectors.items()}
            )

    if threads == 1:
        fill(0)
    elif threads > 1:
        with futures.ThreadPoolExecutor(max_workers=threads) as pool:
            list(pool.map(fill, range(threads)))
    return prices
