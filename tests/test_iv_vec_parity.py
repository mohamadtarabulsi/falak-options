# SPDX-License-Identifier: Apache-2.0
"""Vectorized implied volatility recovery and scalar solver parity."""

from __future__ import annotations

# Use the vector kernels to generate quotes and select by vega.
# pylint: disable=protected-access
import decimal

import numpy as np

from falak_options import black_scholes, iv_solver, iv_vec


def _grid(
    seed: int, size: int, *, wide: bool = False
) -> tuple[np.ndarray, ...]:
    rng = np.random.default_rng(seed)
    spot = np.full(size, 100.0)
    span = 0.5 if wide else 0.25
    strike = 100.0 * np.exp(rng.uniform(-span, span, size))
    tte = rng.uniform(0.01 if wide else 0.02, 2.0 if wide else 1.0, size)
    rate = rng.uniform(0.0, 0.06, size)
    true_sigma = rng.uniform(0.05 if wide else 0.1, 1.5 if wide else 0.8, size)
    is_call = rng.integers(0, 2, size).astype(bool)
    price = iv_vec._bsm_price(
        spot=spot,
        strike=strike,
        tte=tte,
        rate=rate,
        q=np.zeros(size),
        sigma=true_sigma,
        is_call=is_call,
    )
    return (spot, strike, tte, rate, true_sigma, is_call, price)


def _identifiable(
    spot: np.ndarray,
    strike: np.ndarray,
    tte: np.ndarray,
    rate: np.ndarray,
    true_sigma: np.ndarray,
) -> np.ndarray:
    """Select contracts with enough vega to recover volatility reliably."""
    vega = iv_vec._bsm_vega(
        spot=spot,
        strike=strike,
        tte=tte,
        rate=rate,
        q=np.zeros(len(spot)),
        sigma=true_sigma,
    )
    return vega > 0.01


def test_roundtrip_recovers_true_sigma_1e_6() -> None:
    """The vector solver recovers volatility where vega is sufficient."""
    spot, strike, tte, rate, true_sigma, is_call, price = _grid(11, 3000)
    identifiable = _identifiable(spot, strike, tte, rate, true_sigma)
    iv = iv_vec.solve_iv_vec(
        spot=spot,
        strike=strike,
        tte_years=tte,
        rate=rate,
        price=price,
        is_call=is_call,
    )
    err = np.abs(iv[identifiable] - true_sigma[identifiable])
    assert np.nanmax(err) <= 1e-06


def test_parity_scalar_ivsolver_on_identifiable_grid() -> None:
    """Scalar and vector solvers agree on roots and convergence."""
    spot, strike, tte, rate, true_sigma, is_call, price = _grid(
        7, 800, wide=True
    )
    identifiable = _identifiable(spot, strike, tte, rate, true_sigma)
    volatilities = iv_vec.solve_iv_vec(
        spot=spot,
        strike=strike,
        tte_years=tte,
        rate=rate,
        price=price,
        is_call=is_call,
    )
    solver = iv_solver.IVSolver()
    iv_s = np.full(len(price), np.nan)
    for i in range(len(price)):
        try:
            res = solver.solve(
                spot=decimal.Decimal(str(spot[i])),
                strike=decimal.Decimal(str(strike[i])),
                time_to_expiry_years=decimal.Decimal(str(tte[i])),
                risk_free_rate=decimal.Decimal(str(rate[i])),
                market_price=decimal.Decimal(str(price[i])),
                right=(
                    black_scholes.OptionRight.CALL
                    if is_call[i]
                    else black_scholes.OptionRight.PUT
                ),
            )
            if res.converged:
                iv_s[i] = float(res.implied_volatility)
        except (iv_solver.IVSolverError, ValueError):
            pass
    both = identifiable & np.isfinite(volatilities) & np.isfinite(iv_s)
    assert both.sum() > 500
    assert np.max(np.abs(volatilities[both] - iv_s[both])) <= 1e-06
    disagree = identifiable & (np.isfinite(volatilities) != np.isfinite(iv_s))
    assert int(disagree.sum()) == 0


def test_arb_bound_rows_nan_and_counted() -> None:
    """Arbitrage violations yield NaN and increment the refusal count."""
    spot = np.array([100.0, 100.0, 100.0, 100.0, 100.0])
    strike = np.array([100.0, 100.0, 90.0, 100.0, 100.0])
    tte = np.array([0.5, 0.5, 0.5, 0.5, 0.0])
    rate = np.array([0.03, 0.03, 0.03, 0.03, 0.03])
    price = np.array([-1.0, 101.0, 95.0, 8.0, 8.0])
    is_call = np.array([True, True, False, True, True])
    iv, stats = iv_vec.solve_iv_vec(
        spot=spot,
        strike=strike,
        tte_years=tte,
        rate=rate,
        price=price,
        is_call=is_call,
        with_stats=True,
    )
    assert (
        np.isnan(iv[0])
        and np.isnan(iv[1])
        and np.isnan(iv[2])
        and np.isnan(iv[4])
    )
    assert np.isfinite(iv[3])
    assert isinstance(stats, iv_vec.IVVecStats)
    assert stats.n == 5
    assert stats.n_arb_refused == 4
    assert stats.n_converged == 1


def test_flat_vega_otm_recovers_monotone_root() -> None:
    """A nearly flat price curve still has a recoverable root."""
    spot, strike, tte, rate, true_sigma = (100.0, 145.0, 1.0 / 365.0, 0.0, 0.8)
    price = float(
        iv_vec._bsm_price(
            spot=np.array([spot]),
            strike=np.array([strike]),
            tte=np.array([tte]),
            rate=np.array([rate]),
            q=np.array([0.0]),
            sigma=np.array([true_sigma]),
            is_call=np.array([True]),
        )[0]
    )
    vega_init = float(
        iv_vec._bsm_vega(
            spot=np.array([spot]),
            strike=np.array([strike]),
            tte=np.array([tte]),
            rate=np.array([rate]),
            q=np.array([0.0]),
            sigma=np.array([iv_vec.VOL_INIT]),
        )[0]
    )
    assert 0.0 < vega_init < 1e-06
    iv, stats = iv_vec.solve_iv_vec(
        spot=spot,
        strike=strike,
        tte_years=tte,
        rate=rate,
        price=price,
        is_call=True,
        with_stats=True,
    )
    sigma = float(iv[0])
    assert abs(sigma - true_sigma) <= 1e-06
    assert abs(sigma - iv_vec.VOL_INIT) > 0.4
    assert stats.n_converged == 1 and stats.n_arb_refused == 0


def test_scalar_broadcast_inputs() -> None:
    """A single spot and rate can price a vector of strikes."""
    strike = np.array([95.0, 100.0, 105.0])
    price = iv_vec._bsm_price(
        spot=np.full(3, 100.0),
        strike=strike,
        tte=np.full(3, 0.5),
        rate=np.full(3, 0.03),
        q=np.zeros(3),
        sigma=np.full(3, 0.25),
        is_call=np.array([True, True, True]),
    )
    iv = iv_vec.solve_iv_vec(
        spot=100.0,
        strike=strike,
        tte_years=0.5,
        rate=0.03,
        price=price,
        is_call=True,
        q=0.0,
    )
    assert np.allclose(iv, 0.25, atol=1e-06)


def test_negative_rate_or_yield_allows_prices_above_undiscounted_bound() -> (
    None
):
    """Negative rates or yields can raise the discounted price ceiling."""
    inputs = dict(
        spot=np.full(2, 100.0),
        strike=np.full(2, 100.0),
        rate=np.array([-0.1, 0.0]),
        q=np.array([0.0, -0.1]),
        is_call=np.array([False, True]),
    )
    years = np.full(2, 8.0)
    sigma = np.full(2, 0.25)
    price = iv_vec._bsm_price(**inputs, tte=years, sigma=sigma)
    assert np.all(price > 100.0)
    result = iv_vec.solve_iv_vec(**inputs, tte_years=years, price=price)
    np.testing.assert_allclose(result, sigma, atol=1e-10)
