# SPDX-License-Identifier: Apache-2.0
"""Precision and type safety of the mpmath to Decimal conversion."""

from __future__ import annotations

# Exercise the conversion boundary with controlled mpmath output.
# pylint: disable=protected-access
import decimal

import mpmath
import pytest

from falak_options import black_scholes


def test_nstr_text_becomes_the_exact_decimal() -> None:
    """Decimal conversion preserves the displayed precision and zeros."""
    context = mpmath.mp.clone()
    context.dps = 30
    value = context.mpf(1) / context.mpf(3)
    assert black_scholes._mpf_to_decimal(value, 30) == decimal.Decimal(
        mpmath.nstr(value, 30, strip_zeros=False)
    )
    assert str(
        black_scholes._mpf_to_decimal(mpmath.mpf("2.5"), 30)
    ) == mpmath.nstr(mpmath.mpf("2.5"), 30, strip_zeros=False)


@pytest.mark.parametrize(
    "answer", [None, 2.5, b"2.5"], ids=["none", "float", "bytes"]
)
def test_non_text_nstr_answer_is_refused(
    monkeypatch: pytest.MonkeyPatch, answer: object
) -> None:
    """The formatter must supply text to avoid lossy conversion.

    Args:
        monkeypatch: Fixture that restores patched methods after the test.
        answer: Invalid return value from the mpmath formatter.
    """
    monkeypatch.setattr(
        black_scholes.mpmath, "nstr", lambda *_args, **_kwargs: answer
    )
    with pytest.raises(TypeError, match="not str"):
        black_scholes._mpf_to_decimal(mpmath.mpf("2.5"), 30)
