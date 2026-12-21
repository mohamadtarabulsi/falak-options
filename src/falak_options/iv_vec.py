# SPDX-License-Identifier: Apache-2.0
"""Optional float64 batch solver for European implied volatility."""

from __future__ import annotations

import dataclasses
import typing

import numpy as np
from scipy import special

VOL_LOW = 0.0001
VOL_HIGH = 5.0
VOL_INIT = 0.3
PRICE_TOL = 1e-12
NEWTON_MAX_ITERS = 60
BISECTION_VOL_TOL = 1e-10
BISECTION_MAX_ITERS = 200
MIN_VEGA = 1e-12
MIN_VEGA_ACCEPT = 1e-06


@dataclasses.dataclass(frozen=True)
class IVVecStats:
    """Counts of mutually exclusive outcomes for a batch of quotes.

    Attributes:
        n: Total number of rows.
        n_converged: Rows with a finite volatility estimate.
        n_arb_refused: Rows rejected for invalid inputs or price bounds.
        n_nonconverged: Rows that passed validation but yielded no root.
    """

    n: int
    n_converged: int
    n_arb_refused: int
    n_nonconverged: int

    @property
    def n_refused(self) -> int:
        """Count rows without a usable result.

        Returns:
            The sum of rejected quotes and failed solves.
        """
        return self.n_arb_refused + self.n_nonconverged


def _norm_cdf(x: np.ndarray) -> np.ndarray:
    return special.ndtr(x)


def _norm_pdf(x: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * x * x) / np.sqrt(2.0 * np.pi)


def _bsm_price(
    *,
    spot: np.ndarray,
    strike: np.ndarray,
    tte: np.ndarray,
    rate: np.ndarray,
    q: np.ndarray,
    sigma: np.ndarray,
    is_call: np.ndarray,
) -> np.ndarray:
    sqrt_t = np.sqrt(tte)
    sig_sqrt_t = sigma * sqrt_t
    d1 = (
        np.log(spot / strike) + (rate - q + 0.5 * sigma * sigma) * tte
    ) / sig_sqrt_t
    d2 = d1 - sig_sqrt_t
    disc_r = np.exp(-rate * tte)
    disc_q = np.exp(-q * tte)
    call = spot * disc_q * _norm_cdf(d1) - strike * disc_r * _norm_cdf(d2)
    put = strike * disc_r * _norm_cdf(-d2) - spot * disc_q * _norm_cdf(-d1)
    return np.where(is_call, call, put)


def _bsm_vega(
    *,
    spot: np.ndarray,
    strike: np.ndarray,
    tte: np.ndarray,
    rate: np.ndarray,
    q: np.ndarray,
    sigma: np.ndarray,
) -> np.ndarray:
    sqrt_t = np.sqrt(tte)
    sig_sqrt_t = sigma * sqrt_t
    d1 = (
        np.log(spot / strike) + (rate - q + 0.5 * sigma * sigma) * tte
    ) / sig_sqrt_t
    return spot * np.exp(-q * tte) * _norm_pdf(d1) * sqrt_t


def _as_float_array(value: typing.Any, size: int, name: str) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim == 0:
        arr = np.full(size, float(arr), dtype=np.float64)
    if arr.shape[0] != size:
        raise ValueError(
            f"solve_iv_vec: {name} length {arr.shape[0]} != {size}"
        )
    return arr


@dataclasses.dataclass(frozen=True)
class _VecBatch:
    """Validated vectors with scalar parameters broadcast to the batch size."""

    n: int
    spot: np.ndarray
    strike: np.ndarray
    tte: np.ndarray
    rate: np.ndarray
    price: np.ndarray
    q: np.ndarray
    is_call: np.ndarray

    def price_at(self, idx: np.ndarray, sigma: np.ndarray) -> np.ndarray:
        """Compute European prices at selected rows and volatilities.

        Args:
            idx: Rows to evaluate.
            sigma: Annualized volatilities for the selected rows.

        Returns:
            European option prices in selection order.
        """
        return _bsm_price(
            spot=self.spot[idx],
            strike=self.strike[idx],
            tte=self.tte[idx],
            rate=self.rate[idx],
            q=self.q[idx],
            sigma=sigma,
            is_call=self.is_call[idx],
        )

    def vega_at(self, idx: np.ndarray, sigma: np.ndarray) -> np.ndarray:
        """Return raw price derivatives per unit change in volatility.

        Args:
            idx: Rows to evaluate.
            sigma: Annualized volatilities for the selected rows.

        Returns:
            Price derivatives per unit volatility in selection order.
        """
        return _bsm_vega(
            spot=self.spot[idx],
            strike=self.strike[idx],
            tte=self.tte[idx],
            rate=self.rate[idx],
            q=self.q[idx],
            sigma=sigma,
        )


def _batch(
    *,
    spot: typing.Any,
    strike: typing.Any,
    tte_years: typing.Any,
    rate: typing.Any,
    price: typing.Any,
    is_call: typing.Any,
    q: typing.Any,
) -> _VecBatch:
    n = 1
    for v in (spot, strike, tte_years, rate, price, is_call, q):
        arr = np.asarray(v)
        if arr.ndim > 1:
            raise ValueError("Expected scalars or one-dimensional arrays")
        if arr.ndim and arr.shape[0] > n:
            n = int(arr.shape[0])
    is_call_arr = np.asarray(is_call)
    if is_call_arr.ndim == 0:
        is_call_arr = np.full(n, bool(is_call_arr))
    elif is_call_arr.shape[0] != n:
        raise ValueError(
            f"solve_iv_vec: is_call length {is_call_arr.shape[0]} != {n}"
        )
    return _VecBatch(
        n=n,
        spot=_as_float_array(spot, n, "spot"),
        strike=_as_float_array(strike, n, "strike"),
        tte=_as_float_array(tte_years, n, "tte_years"),
        rate=_as_float_array(rate, n, "rate"),
        price=_as_float_array(price, n, "price"),
        q=_as_float_array(q, n, "q"),
        is_call=is_call_arr.astype(bool),
    )


def _newton_pass(batch: _VecBatch, iv: np.ndarray, live: np.ndarray) -> None:
    sigma = np.full(batch.n, VOL_INIT, dtype=np.float64)
    for _ in range(NEWTON_MAX_ITERS):
        idx = np.where(live)[0]
        if idx.size == 0:
            break
        vega = batch.vega_at(idx, sigma[idx])
        resid = batch.price_at(idx, sigma[idx]) - batch.price[idx]
        # Require a small volatility correction even for a cheap option.
        converged = (
            (np.abs(resid) <= np.minimum(PRICE_TOL, vega * BISECTION_VOL_TOL))
            & (vega > MIN_VEGA_ACCEPT)
            & ((sigma[idx] > VOL_LOW) | (resid <= 0))
            & ((sigma[idx] < VOL_HIGH) | (resid >= 0))
        )
        if converged.any():
            done = idx[converged]
            iv[done] = sigma[done]
            live[done] = False
            keep = ~converged
            idx = idx[keep]
            resid = resid[keep]
            vega = vega[keep]
        if idx.size == 0:
            break
        steppable = vega > MIN_VEGA
        step_idx = idx[steppable]
        if not step_idx.size:
            break
        step = resid[steppable] / vega[steppable]
        sigma[step_idx] = np.clip(sigma[step_idx] - step, VOL_LOW, VOL_HIGH)


def _bisection_pass(batch: _VecBatch, iv: np.ndarray, live: np.ndarray) -> None:
    fb_idx = np.where(live)[0]
    if not fb_idx.size:
        return
    lo = np.full(fb_idx.size, VOL_LOW, dtype=np.float64)
    hi = np.full(fb_idx.size, VOL_HIGH, dtype=np.float64)
    target = batch.price[fb_idx]
    f_lo = batch.price_at(fb_idx, lo) - target
    f_hi = batch.price_at(fb_idx, hi) - target
    # Prices increase with volatility. Multiplying residuals to check
    # signs can underflow and move the bracket away from a tiny premium.
    bracketed = (f_lo <= 0.0) & (f_hi >= 0.0)
    for _ in range(BISECTION_MAX_ITERS):
        mid = 0.5 * (lo + hi)
        f_mid = batch.price_at(fb_idx, mid) - target
        # A narrow interval can still span several price ticks for a
        # high-vega contract. Refine until both tolerances hold.
        accept = (
            bracketed & (hi - lo <= BISECTION_VOL_TOL) & (np.abs(f_mid) <= 1e-8)
        )
        iv[fb_idx[accept]] = mid[accept]
        bracketed &= ~accept & (mid > lo) & (mid < hi)
        if not bracketed.any():
            break
        go_left = f_mid >= 0.0
        hi = np.where(go_left, mid, hi)
        lo = np.where(go_left, lo, mid)


def _valid_quotes(batch: _VecBatch) -> np.ndarray:
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        stock = batch.spot * np.exp(-batch.q * batch.tte)
        cash = batch.strike * np.exp(-batch.rate * batch.tte)
        upper = np.where(batch.is_call, stock, cash)
        spread = np.where(batch.is_call, stock - cash, cash - stock)
        lower = np.maximum(0.0, spread)
    return (
        np.isfinite(batch.spot)
        & np.isfinite(batch.strike)
        & np.isfinite(batch.price)
        & np.isfinite(batch.rate)
        & np.isfinite(batch.q)
        & np.isfinite(batch.tte)
        & np.isfinite(stock)
        & np.isfinite(cash)
        & (batch.price > lower)
        & (batch.tte > 0.0)
        & (batch.spot > 0.0)
        & (batch.strike > 0.0)
        & (batch.price < upper)
    )


def solve_iv_vec(
    *,
    spot: typing.Any,
    strike: typing.Any,
    tte_years: typing.Any,
    rate: typing.Any,
    price: typing.Any,
    is_call: typing.Any,
    q: typing.Any = 0.0,
    with_stats: bool = False,
) -> np.ndarray | tuple[np.ndarray, IVVecStats]:
    """Invert European prices with vectorized Newton steps and bisection.

    All arrays must be one-dimensional and have the same nonzero length.
    Scalars apply to every row. With only scalars the batch has one row.
    The solver uses float64 arithmetic and accepts absolute pricing errors
    up to 1e-12 for Newton steps and 1e-8 for bracketed bisection roots.
    The Newton correction or bisection bracket must also be at most 1e-10
    in annualized volatility. Prices rounded to a bound are unidentifiable.

    Args:
        spot: Current underlying prices.
        strike: Exercise prices.
        tte_years: Remaining lifetimes in years.
        rate: Continuously compounded annual rates.
        price: European option prices per unit.
        is_call: True for calls and False for puts.
        q: Continuously compounded annual dividend yields.
        with_stats: Include counts of converged and refused rows.

    Returns:
        Annualized volatilities as fractions, with NaN for invalid or
        unresolved rows. If with_stats is true, the return value is a
        pair containing the array and an IVVecStats instance.

    Raises:
        ValueError: If array dimensions or lengths differ from the batch.
    """
    batch = _batch(
        spot=spot,
        strike=strike,
        tte_years=tte_years,
        rate=rate,
        price=price,
        is_call=is_call,
        q=q,
    )
    iv = np.full(batch.n, np.nan, dtype=np.float64)
    arb_ok = _valid_quotes(batch)
    n_arb_refused = int((~arb_ok).sum())
    live = arb_ok.copy()
    _newton_pass(batch, iv, live)
    _bisection_pass(batch, iv, live)
    n_converged = int(np.isfinite(iv).sum())
    stats = IVVecStats(
        n=batch.n,
        n_converged=n_converged,
        n_arb_refused=n_arb_refused,
        n_nonconverged=batch.n - n_converged - n_arb_refused,
    )
    if with_stats:
        return (iv, stats)
    return iv


__all__ = (
    "VOL_LOW",
    "VOL_HIGH",
    "VOL_INIT",
    "PRICE_TOL",
    "IVVecStats",
    "solve_iv_vec",
)
