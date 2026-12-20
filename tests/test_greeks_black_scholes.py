# SPDX-License-Identifier: Apache-2.0
"""Black-Scholes reference prices, Greek signs and put-call parity."""

from __future__ import annotations

import decimal
import types

from falak_options import black_scholes


def _approx(
    value: decimal.Decimal, target: decimal.Decimal | str, *, tol: str = "1e-3"
) -> bool:
    return abs(value - decimal.Decimal(str(target))) <= decimal.Decimal(tol)


HULL_15_6_INPUTS = types.MappingProxyType(
    {
        "spot": decimal.Decimal("42"),
        "strike": decimal.Decimal("40"),
        "time_to_expiry_years": decimal.Decimal("0.5"),
        "risk_free_rate": decimal.Decimal("0.10"),
        "volatility": decimal.Decimal("0.20"),
        "dividend_yield": decimal.Decimal("0"),
    }
)


def test_hull_15_6_call_price(pricer: black_scholes.BlackScholesPricer) -> None:
    """Checks the reference call premium in Hull's example.

    Args:
        pricer: Black-Scholes pricer fixture.
    """
    inputs = black_scholes.PricingInputs(
        **HULL_15_6_INPUTS, right=black_scholes.OptionRight.CALL
    )
    result = pricer.price(inputs)
    assert _approx(
        result.theo_price, "4.7594", tol="1e-3"
    ), f"Hull 15.6 call expected 4.7594, got {result.theo_price}"


def test_hull_15_6_put_price(pricer: black_scholes.BlackScholesPricer) -> None:
    """Checks the put premium for the same contract terms.

    Args:
        pricer: Black-Scholes pricer fixture.
    """
    inputs = black_scholes.PricingInputs(
        **HULL_15_6_INPUTS, right=black_scholes.OptionRight.PUT
    )
    result = pricer.price(inputs)
    assert _approx(
        result.theo_price, "0.8086", tol="1e-3"
    ), f"Hull 15.6 put expected 0.8086, got {result.theo_price}"


def test_put_call_parity_no_dividend(
    pricer: black_scholes.BlackScholesPricer,
) -> None:
    """Verifies parity against spot less the discounted strike.

    Args:
        pricer: Black-Scholes pricer fixture.
    """
    call = pricer.price(
        black_scholes.PricingInputs(
            **HULL_15_6_INPUTS, right=black_scholes.OptionRight.CALL
        )
    )
    put = pricer.price(
        black_scholes.PricingInputs(
            **HULL_15_6_INPUTS, right=black_scholes.OptionRight.PUT
        )
    )
    diff = call.theo_price - put.theo_price
    expected = decimal.Decimal(42) - 40 * decimal.Decimal("-0.05").exp()
    assert abs(diff - expected) < decimal.Decimal(
        "1e-23"
    ), f"Put-call parity violated: C-P = {diff}, expected {expected}"


def test_put_call_parity_with_dividend(
    pricer: black_scholes.BlackScholesPricer,
) -> None:
    """Includes the dividend discount on spot in put-call parity.

    Args:
        pricer: Black-Scholes pricer fixture.
    """
    inputs_call = black_scholes.PricingInputs(
        spot=decimal.Decimal("100"),
        strike=decimal.Decimal("100"),
        time_to_expiry_years=decimal.Decimal("1.0"),
        risk_free_rate=decimal.Decimal("0.05"),
        volatility=decimal.Decimal("0.25"),
        dividend_yield=decimal.Decimal("0.03"),
        right=black_scholes.OptionRight.CALL,
    )
    inputs_put = black_scholes.PricingInputs(
        spot=decimal.Decimal("100"),
        strike=decimal.Decimal("100"),
        time_to_expiry_years=decimal.Decimal("1.0"),
        risk_free_rate=decimal.Decimal("0.05"),
        volatility=decimal.Decimal("0.25"),
        dividend_yield=decimal.Decimal("0.03"),
        right=black_scholes.OptionRight.PUT,
    )
    call = pricer.price(inputs_call)
    put = pricer.price(inputs_put)
    diff = call.theo_price - put.theo_price
    expected = 100 * (
        decimal.Decimal("-0.03").exp() - decimal.Decimal("-0.05").exp()
    )
    assert abs(diff - expected) < decimal.Decimal(
        "1e-23"
    ), f"Dividend put-call parity violated: C-P={diff}, expected {expected}"


def test_hull_15_6_call_delta(pricer: black_scholes.BlackScholesPricer) -> None:
    """Compares call delta with the reference value.

    Args:
        pricer: Black-Scholes pricer fixture.
    """
    inputs = black_scholes.PricingInputs(
        **HULL_15_6_INPUTS, right=black_scholes.OptionRight.CALL
    )
    result = pricer.price(inputs)
    assert _approx(
        result.delta, "0.7791", tol="1e-3"
    ), f"Hull 15.6 call delta expected 0.7791, got {result.delta}"


def test_put_delta_relationship(
    pricer: black_scholes.BlackScholesPricer,
) -> None:
    """Checks the unit difference between call and put deltas.

    Args:
        pricer: Black-Scholes pricer fixture.
    """
    call = pricer.price(
        black_scholes.PricingInputs(
            **HULL_15_6_INPUTS, right=black_scholes.OptionRight.CALL
        )
    )
    put = pricer.price(
        black_scholes.PricingInputs(
            **HULL_15_6_INPUTS, right=black_scholes.OptionRight.PUT
        )
    )
    diff = call.delta - put.delta
    assert abs(diff - decimal.Decimal(1)) < decimal.Decimal(
        "1e-6"
    ), f"Call delta minus put delta expected 1 (q=0), got {diff}"


def test_atm_call_delta_approximately_half(
    pricer: black_scholes.BlackScholesPricer,
) -> None:
    """Checks an at-the-money call has delta close to one half.

    Args:
        pricer: Black-Scholes pricer fixture.
    """
    inputs = black_scholes.PricingInputs(
        spot=decimal.Decimal("100"),
        strike=decimal.Decimal("100"),
        time_to_expiry_years=decimal.Decimal("0.25"),
        risk_free_rate=decimal.Decimal("0.0"),
        volatility=decimal.Decimal("0.20"),
        right=black_scholes.OptionRight.CALL,
    )
    result = pricer.price(inputs)
    assert _approx(
        result.delta, "0.5199", tol="1e-3"
    ), f"ATM zero-drift call delta expected 0.5199, got {result.delta}"


def test_gamma_positive_for_calls_and_puts(
    pricer: black_scholes.BlackScholesPricer,
) -> None:
    """Checks convexity of both option prices in spot.

    Args:
        pricer: Black-Scholes pricer fixture.
    """
    call = pricer.price(
        black_scholes.PricingInputs(
            **HULL_15_6_INPUTS, right=black_scholes.OptionRight.CALL
        )
    )
    put = pricer.price(
        black_scholes.PricingInputs(
            **HULL_15_6_INPUTS, right=black_scholes.OptionRight.PUT
        )
    )
    assert call.gamma > 0
    assert put.gamma > 0


def test_gamma_call_equals_put_gamma(
    pricer: black_scholes.BlackScholesPricer,
) -> None:
    """Compares gamma for a matched call and put.

    Args:
        pricer: Black-Scholes pricer fixture.
    """
    call = pricer.price(
        black_scholes.PricingInputs(
            **HULL_15_6_INPUTS, right=black_scholes.OptionRight.CALL
        )
    )
    put = pricer.price(
        black_scholes.PricingInputs(
            **HULL_15_6_INPUTS, right=black_scholes.OptionRight.PUT
        )
    )
    assert abs(call.gamma - put.gamma) < decimal.Decimal(
        "1e-10"
    ), "Matched calls and puts must have the same gamma"


def test_hull_15_6_gamma_value(
    pricer: black_scholes.BlackScholesPricer,
) -> None:
    """Checks gamma against the reference example.

    Args:
        pricer: Black-Scholes pricer fixture.
    """
    inputs = black_scholes.PricingInputs(
        **HULL_15_6_INPUTS, right=black_scholes.OptionRight.CALL
    )
    result = pricer.price(inputs)
    assert _approx(
        result.gamma, "0.0500", tol="2e-3"
    ), f"Hull 15.6 gamma expected ~0.0500, got {result.gamma}"


def test_vega_positive_for_calls_and_puts(
    pricer: black_scholes.BlackScholesPricer,
) -> None:
    """Checks both premiums rise with volatility.

    Args:
        pricer: Black-Scholes pricer fixture.
    """
    call = pricer.price(
        black_scholes.PricingInputs(
            **HULL_15_6_INPUTS, right=black_scholes.OptionRight.CALL
        )
    )
    put = pricer.price(
        black_scholes.PricingInputs(
            **HULL_15_6_INPUTS, right=black_scholes.OptionRight.PUT
        )
    )
    assert call.vega > 0
    assert put.vega > 0


def test_vega_symmetric_call_vs_put(
    pricer: black_scholes.BlackScholesPricer,
) -> None:
    """Checks matched options have identical vega.

    Args:
        pricer: Black-Scholes pricer fixture.
    """
    call = pricer.price(
        black_scholes.PricingInputs(
            **HULL_15_6_INPUTS, right=black_scholes.OptionRight.CALL
        )
    )
    put = pricer.price(
        black_scholes.PricingInputs(
            **HULL_15_6_INPUTS, right=black_scholes.OptionRight.PUT
        )
    )
    assert abs(call.vega - put.vega) < decimal.Decimal(
        "1e-10"
    ), "Matched calls and puts must have the same vega"


def test_hull_15_6_vega_value(pricer: black_scholes.BlackScholesPricer) -> None:
    """Checks the scale of vega in the reference example.

    Args:
        pricer: Black-Scholes pricer fixture.
    """
    inputs = black_scholes.PricingInputs(
        **HULL_15_6_INPUTS, right=black_scholes.OptionRight.CALL
    )
    result = pricer.price(inputs)
    assert _approx(
        result.vega, "8.81", tol="2e-2"
    ), f"Hull 15.6 vega expected ~8.81, got {result.vega}"


def test_theta_negative_for_long_call(
    pricer: black_scholes.BlackScholesPricer,
) -> None:
    """Checks time decay of a long call.

    Args:
        pricer: Black-Scholes pricer fixture.
    """
    inputs = black_scholes.PricingInputs(
        **HULL_15_6_INPUTS, right=black_scholes.OptionRight.CALL
    )
    result = pricer.price(inputs)
    assert (
        result.theta < 0
    ), f"Long call theta should be negative, got {result.theta}"


def test_theta_negative_long_put_normal_case(
    pricer: black_scholes.BlackScholesPricer,
) -> None:
    """Checks time decay of the sample put.

    Args:
        pricer: Black-Scholes pricer fixture.
    """
    inputs = black_scholes.PricingInputs(
        **HULL_15_6_INPUTS, right=black_scholes.OptionRight.PUT
    )
    result = pricer.price(inputs)
    assert (
        result.theta < 0
    ), f"OTM long put theta should be negative, got {result.theta}"


def test_rho_positive_for_call(
    pricer: black_scholes.BlackScholesPricer,
) -> None:
    """Checks the call benefits from a higher interest rate.

    Args:
        pricer: Black-Scholes pricer fixture.
    """
    inputs = black_scholes.PricingInputs(
        **HULL_15_6_INPUTS, right=black_scholes.OptionRight.CALL
    )
    result = pricer.price(inputs)
    assert result.rho > 0


def test_rho_negative_for_put(pricer: black_scholes.BlackScholesPricer) -> None:
    """Checks the put loses value at a higher interest rate.

    Args:
        pricer: Black-Scholes pricer fixture.
    """
    inputs = black_scholes.PricingInputs(
        **HULL_15_6_INPUTS, right=black_scholes.OptionRight.PUT
    )
    result = pricer.price(inputs)
    assert result.rho < 0
