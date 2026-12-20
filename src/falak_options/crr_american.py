# SPDX-License-Identifier: Apache-2.0
"""Cox-Ross-Rubinstein American option lattice with crr_steps=128 by default.

Cash dividends shift the continuation value at the nearest lattice step.
With cash dividends the European benchmark uses the same tree. Otherwise
the analytical European price sets a lower bound on the American price.
"""

import bisect
from collections import abc
import dataclasses
import decimal

from falak_options import black_scholes
from falak_options import settings as config

_ZERO = decimal.Decimal(0)
DividendSchedule = abc.Sequence[tuple[decimal.Decimal, decimal.Decimal]]


class LatticeDegeneracyError(ValueError):
    """A tree whose branches cannot define valid transition probabilities."""


@dataclasses.dataclass(frozen=True)
class CrrResult:
    """American and European prices per unit of the underlying.

    Attributes:
        theo_price: American price, at least the European price.
        european_price: European value for the same terms.
        early_exercise_premium: American price minus European price.
        steps: Actual tree depth, or zero for a deterministic calculation.
        exercised_early: Whether immediate exercise beat holding at any
            node. A distant node can trigger this flag even if the premium
            rounds to zero.
    """

    theo_price: decimal.Decimal
    european_price: decimal.Decimal
    early_exercise_premium: decimal.Decimal
    steps: int
    exercised_early: bool


def _validated(
    inputs: black_scholes.PricingInputs, dividends: DividendSchedule
) -> DividendSchedule:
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


def _dividends_by_step(
    dividends: DividendSchedule, dt: decimal.Decimal, steps: int
) -> dict[int, decimal.Decimal]:
    drops = {}
    for time, amount in dividends:
        step = max(1, min(round(time / dt), steps))
        drops[step] = drops.get(step, _ZERO) + amount
    return drops


def _shift_value_function(
    nodes: list[decimal.Decimal],
    values: list[decimal.Decimal],
    drop: decimal.Decimal,
) -> list[decimal.Decimal]:
    """Evaluate holding values at the stock prices after a cash payment."""
    shifted = []
    for node in nodes:
        target = max(_ZERO, node - drop)
        # Below the lowest node, extrapolate from the first two values.
        high = max(1, bisect.bisect_right(nodes, target))
        low = high - 1
        weight = (target - nodes[low]) / (nodes[high] - nodes[low])
        value = values[low] + weight * (values[high] - values[low])
        shifted.append(max(_ZERO, value))
    return shifted


@dataclasses.dataclass(frozen=True)
class _Tree:
    """Recombining spot ladder shared by every rollback level."""

    steps: int
    nodes: list[decimal.Decimal]
    intrinsic: list[decimal.Decimal]
    up_weight: decimal.Decimal
    down_weight: decimal.Decimal
    dividends: dict[int, decimal.Decimal]

    def continuation(
        self, values: list[decimal.Decimal], level: int
    ) -> list[decimal.Decimal]:
        """Discount next-period values and account for any cash payment.

        Args:
            values: Option values one step ahead, ordered by spot price.
            level: Current tree depth, starting at zero.

        Returns:
            Holding values before the early exercise decision.
        """
        hold = [
            self.down_weight * values[j] + self.up_weight * values[j + 1]
            for j in range(level + 1)
        ]
        if level in self.dividends:
            nodes = self.nodes[self.steps - level : self.steps + level + 1 : 2]
            return _shift_value_function(nodes, hold, self.dividends[level])
        return hold


def _payoff(
    inputs: black_scholes.PricingInputs, node: decimal.Decimal
) -> decimal.Decimal:
    if inputs.right == black_scholes.OptionRight.CALL:
        return max(_ZERO, node - inputs.strike)
    return max(_ZERO, inputs.strike - node)


def _build_tree(
    inputs: black_scholes.PricingInputs, dividends: DividendSchedule, steps: int
) -> _Tree:
    dt = inputs.time_to_expiry_years / steps
    up = (inputs.volatility * dt.sqrt()).exp()
    down = 1 / up
    growth = ((inputs.risk_free_rate - inputs.dividend_yield) * dt).exp()
    if up <= down or not down <= growth <= up:
        raise LatticeDegeneracyError(
            "CRR no-arb violation: risk-neutral p outside [0, 1]"
        )
    probability = (growth - down) / (up - down)
    discount = (-inputs.risk_free_rate * dt).exp()
    # Recombination lets all levels share the same 2N + 1 distinct spots.
    nodes = [inputs.spot * up**k for k in range(-steps, steps + 1)]
    return _Tree(
        steps,
        nodes,
        [_payoff(inputs, node) for node in nodes],
        discount * probability,
        discount * (1 - probability),
        _dividends_by_step(dividends, dt, steps),
    )


def _rollback(
    inputs: black_scholes.PricingInputs,
    tree: _Tree,
    european_price: decimal.Decimal,
) -> CrrResult:
    steps = tree.steps
    # When waiting always pays at least as much, the premium is zero.
    # Comparing a finite tree to an analytic price could imply a premium.
    sign = 1 if inputs.right == black_scholes.OptionRight.CALL else -1
    if (
        not tree.dividends
        and sign * inputs.risk_free_rate >= 0
        and sign * inputs.dividend_yield <= 0
    ):
        return CrrResult(european_price, european_price, _ZERO, steps, False)
    american = tree.intrinsic[::2]
    european = american
    exercised = False
    if steps in tree.dividends:
        # Only the American holder can exercise just before the last payout.
        drop = tree.dividends[steps]
        european = [
            _payoff(inputs, max(_ZERO, node - drop)) for node in tree.nodes[::2]
        ]
        exercised = any(a > b for a, b in zip(american, european, strict=True))
        american = list(map(max, american, european))
    for level in reversed(range(steps)):
        american = tree.continuation(american, level)
        if tree.dividends:
            european = tree.continuation(european, level)
        for j, hold in enumerate(american):
            exercise = tree.intrinsic[steps - level + 2 * j]
            if exercise > hold:
                exercised = True
                american[j] = exercise
    if tree.dividends:
        european_price = european[0]
    price = max(american[0], european_price)
    return CrrResult(
        price, european_price, price - european_price, steps, exercised
    )


class CrrAmericanPricer:
    """American option pricer with either cash dividends or a yield."""

    def __init__(
        self, *, settings: config.GreeksSettings | None = None
    ) -> None:
        """Configure the binomial tree and its European reference price.

        Args:
            settings: Tree depth, numeric precision and expiry threshold.
        """
        self._settings = settings or config.GreeksSettings()
        self._bsm = black_scholes.BlackScholesPricer(settings=self._settings)

    def price(
        self,
        inputs: black_scholes.PricingInputs,
        *,
        discrete_dividends: DividendSchedule = (),
    ) -> CrrResult:
        """Calculate the American and European prices and exercise premium.

        Args:
            inputs: Contract and market assumptions.
            discrete_dividends: Pairs of years to ex-date and cash per share.
                Use a zero dividend yield with a schedule. Payments after
                expiry are validated individually and then ignored.

        Returns:
            The prices and exercise diagnostics, using zero steps for a
            deterministic payoff or an option at expiry.

        Raises:
            TypeError: If a dividend time or amount has the wrong type.
            ValueError: For invalid dividends or a mix of cash and yield.
            LatticeDegeneracyError: If no valid probabilities exist.
        """
        with decimal.localcontext(prec=self._settings.mpmath_dps):
            dividends = _validated(inputs, discrete_dividends)
            if (
                inputs.time_to_expiry_years
                <= self._settings.min_time_to_expiry_years
                or inputs.volatility <= self._settings.min_volatility
            ):
                return self._at_boundary(inputs, dividends)
            steps = min(self._settings.crr_steps, self._settings.crr_max_steps)
            tree = _build_tree(inputs, dividends, steps)
            european = (
                _ZERO if dividends else self._bsm.price(inputs).theo_price
            )
            return _rollback(inputs, tree, european)

    def _at_boundary(
        self, inputs: black_scholes.PricingInputs, dividends: DividendSchedule
    ) -> CrrResult:
        """Maximize discounted intrinsic value along the deterministic path."""
        rate = inputs.risk_free_rate
        yield_rate = inputs.dividend_yield
        exercise = _payoff(inputs, inputs.spot)
        paid = _ZERO
        for time, amount in dividends:
            discount = (-rate * time).exp()
            before = inputs.spot - paid - inputs.strike * discount
            paid += amount * discount
            after = inputs.spot - paid - inputs.strike * discount
            if inputs.right == black_scholes.OptionRight.CALL:
                exercise = max(exercise, before)
            else:
                exercise = max(exercise, -after)
        # With a continuous yield there may be one interior extremum.
        if rate * yield_rate > 0 and rate != yield_rate:
            ratio = (rate * inputs.strike) / (yield_rate * inputs.spot)
            time = ratio.ln() / (rate - yield_rate)
            if 0 < time < inputs.time_to_expiry_years:
                forward = inputs.spot * ((rate - yield_rate) * time).exp()
                value = _payoff(inputs, forward) * (-rate * time).exp()
                exercise = max(exercise, value)
        adjusted = dataclasses.replace(inputs, spot=inputs.spot - paid)
        european = self._bsm.price(adjusted).theo_price
        price = max(exercise, european)
        return CrrResult(price, european, price - european, 0, price > european)

    def call_price(
        self,
        *,
        spot: decimal.Decimal,
        strike: decimal.Decimal,
        time_to_expiry_years: decimal.Decimal,
        risk_free_rate: decimal.Decimal,
        volatility: decimal.Decimal,
        dividend_yield: decimal.Decimal = decimal.Decimal("0"),
        discrete_dividends: DividendSchedule = (),
    ) -> decimal.Decimal:
        """Calculate the American call price.

        Args:
            spot: Current underlying price.
            strike: Exercise price.
            time_to_expiry_years: Remaining lifetime in years.
            risk_free_rate: Continuously compounded annual rate.
            volatility: Annualized volatility as a fraction.
            dividend_yield: Annualized continuous yield.
            discrete_dividends: Years to each ex-date and cash per share.

        Returns:
            The price per unit of the underlying.

        Raises:
            ValueError: If the contract or pricing assumptions are invalid.
            TypeError: If an input amount has the wrong type.
            LatticeDegeneracyError: If no valid probabilities exist.
        """
        return self.price(
            black_scholes.PricingInputs(
                spot=spot,
                strike=strike,
                time_to_expiry_years=time_to_expiry_years,
                risk_free_rate=risk_free_rate,
                volatility=volatility,
                right=black_scholes.OptionRight.CALL,
                dividend_yield=dividend_yield,
            ),
            discrete_dividends=discrete_dividends,
        ).theo_price

    def put_price(
        self,
        *,
        spot: decimal.Decimal,
        strike: decimal.Decimal,
        time_to_expiry_years: decimal.Decimal,
        risk_free_rate: decimal.Decimal,
        volatility: decimal.Decimal,
        dividend_yield: decimal.Decimal = decimal.Decimal("0"),
        discrete_dividends: DividendSchedule = (),
    ) -> decimal.Decimal:
        """Calculate the American put price.

        Args:
            spot: Current underlying price.
            strike: Exercise price.
            time_to_expiry_years: Remaining lifetime in years.
            risk_free_rate: Continuously compounded annual rate.
            volatility: Annualized volatility as a fraction.
            dividend_yield: Annualized continuous yield.
            discrete_dividends: Years to each ex-date and cash per share.

        Returns:
            The price per unit of the underlying.

        Raises:
            ValueError: If the contract or pricing assumptions are invalid.
            TypeError: If an input amount has the wrong type.
            LatticeDegeneracyError: If no valid probabilities exist.
        """
        return self.price(
            black_scholes.PricingInputs(
                spot=spot,
                strike=strike,
                time_to_expiry_years=time_to_expiry_years,
                risk_free_rate=risk_free_rate,
                volatility=volatility,
                right=black_scholes.OptionRight.PUT,
                dividend_yield=dividend_yield,
            ),
            discrete_dividends=discrete_dividends,
        ).theo_price
