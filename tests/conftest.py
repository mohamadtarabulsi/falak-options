# SPDX-License-Identifier: Apache-2.0
"""Pricing and spread fixtures with 30 digits of precision."""

import pytest

from falak_options import black_scholes, iv_solver, spread_greeks
from falak_options import settings as config


@pytest.fixture(name="settings")
def _make_settings() -> config.GreeksSettings:
    return config.GreeksSettings(mpmath_dps=30)


@pytest.fixture(name="pricer")
def _make_pricer(
    settings: config.GreeksSettings,
) -> black_scholes.BlackScholesPricer:
    return black_scholes.BlackScholesPricer(settings=settings)


@pytest.fixture(name="solver")
def _make_solver(
    pricer: black_scholes.BlackScholesPricer, settings: config.GreeksSettings
) -> iv_solver.IVSolver:
    return iv_solver.IVSolver(pricer=pricer, settings=settings)


@pytest.fixture(name="calc")
def _make_calc(
    pricer: black_scholes.BlackScholesPricer,
) -> spread_greeks.SpreadGreeksCalculator:
    return spread_greeks.SpreadGreeksCalculator(pricer=pricer)
