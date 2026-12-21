# SPDX-License-Identifier: Apache-2.0
"""Cox-Ross-Rubinstein American option lattice with crr_steps=128 by default.

Cash dividends shift the continuation value at the nearest lattice step.
With cash dividends the European benchmark uses the same tree. Otherwise
the analytical European price sets a lower bound on the American price.
Rounding ex-dates and interpolating values near a cash payment introduce
discretization error. Agreement between meshes is no guarantee of accuracy.
"""

import dataclasses
import decimal

from falak_options import _dividends
from falak_options import black_scholes
from falak_options import settings as config

_ZERO = decimal.Decimal(0)
DividendSchedule = _dividends.DividendSchedule


class LatticeDegeneracyError(ValueError):
    """A tree whose branches cannot define valid transition probabilities."""


class LatticeConvergenceError(ValueError):
    """Tree prices could not meet the requested accuracy or price bounds."""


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
        price_change: Larger of the absolute changes in American and European
            value from the previous valid tree, or None without comparison.
    """

    theo_price: decimal.Decimal
    european_price: decimal.Decimal
    early_exercise_premium: decimal.Decimal
    steps: int
    exercised_early: bool
    price_change: decimal.Decimal | None = None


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
        self, values: list[decimal.Decimal]
    ) -> list[decimal.Decimal]:
        """Discount next-period values on the recombining grid.

        Args:
            values: Option values one step ahead, ordered by spot price.

        Returns:
            Holding values before the early exercise decision.
        """
        return [
            self.down_weight * values[j] + self.up_weight * values[j + 1]
            for j in range(len(values) - 1)
        ]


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
    if not down < growth < up:
        raise LatticeDegeneracyError(
            f"CRR no-arb violation: no interior probability at {steps} steps"
        )
    probability = (growth - down) / (up - down)
    discount = (-inputs.risk_free_rate * dt).exp()
    # Recombination lets all levels share the same 2N + 1 distinct spots.
    # Early payments can push most of a narrow grid below its lowest node.
    # Extend it downward to interpolate near spot even on the first step.
    drops = _dividends.by_step(dividends, dt, steps)
    padding = _dividends.padding(inputs.spot, drops, steps, up)
    if padding is None:
        raise LatticeConvergenceError(
            f"Cash drop exceeds the grid limit of {_dividends.MAX_PADDING} "
            "extra nodes per level"
        )
    nodes = [
        inputs.spot * up**k for k in range(-steps - 2 * padding, steps + 1)
    ]
    return _Tree(
        steps,
        nodes,
        [_payoff(inputs, node) for node in nodes],
        discount * probability,
        discount * (1 - probability),
        drops,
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
        american = tree.continuation(american)
        if tree.dividends:
            european = tree.continuation(european)
        if level in tree.dividends:
            offset = steps - level
            nodes = tree.nodes[offset:-offset:2]
            drop = tree.dividends[level]
            european = _dividends.shift(nodes, european, drop)
            american = _dividends.shift(nodes, american, drop)
            # A put holder can exercise immediately after the stock goes ex.
            if inputs.right == black_scholes.OptionRight.PUT:
                for j, node in enumerate(nodes):
                    exercise = _payoff(inputs, max(_ZERO, node - drop))
                    if exercise > american[j]:
                        exercised = True
                        american[j] = exercise
        for j, hold in enumerate(american):
            exercise = tree.intrinsic[steps - level + 2 * j]
            if exercise > hold:
                exercised = True
                american[j] = exercise
    if tree.dividends:
        # The last entry is the root. Earlier entries are low-spot padding.
        european_price = european[-1]
    price = max(american[-1], european_price)
    return CrrResult(
        price, european_price, price - european_price, steps, exercised
    )


def _check_bounds(
    inputs: black_scholes.PricingInputs, result: CrrResult
) -> None:
    if inputs.right == black_scholes.OptionRight.CALL:
        base, rate = inputs.spot, inputs.dividend_yield
    else:
        base, rate = inputs.strike, inputs.risk_free_rate
    upper = base * max(1, (-rate * inputs.time_to_expiry_years).exp())
    if not _payoff(inputs, inputs.spot) <= result.theo_price <= upper:
        raise LatticeConvergenceError("CRR American price outside bounds")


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
            LatticeDegeneracyError: No valid probabilities at the step cap.
            LatticeConvergenceError: Price bounds, cash grid limits or
                tolerance checks failed.
        """
        with decimal.localcontext(prec=self._settings.mpmath_dps):
            dividends = _dividends.validated(inputs, discrete_dividends)
            if (
                inputs.time_to_expiry_years
                <= self._settings.min_time_to_expiry_years
                or inputs.volatility <= self._settings.min_volatility
            ):
                return self._at_boundary(inputs, dividends)
            return self._refine(inputs, dividends)

    def _refine(
        self, inputs: black_scholes.PricingInputs, dividends: DividendSchedule
    ) -> CrrResult:
        """Double the depth until the probability and price checks pass."""
        cap = self._settings.crr_max_steps
        steps = min(self._settings.crr_steps, cap)
        tolerance = self._settings.crr_price_tolerance
        european = _ZERO if dividends else None
        previous = None
        while True:
            try:
                tree = _build_tree(inputs, dividends, steps)
            except LatticeDegeneracyError:
                if steps == cap:
                    raise
            else:
                if european is None:
                    european = self._bsm.price(inputs).theo_price
                result = _rollback(inputs, tree, european)
                _check_bounds(inputs, result)
                if tolerance is None:
                    return result
                if previous is not None:
                    change = max(
                        abs(result.theo_price - previous.theo_price),
                        abs(result.european_price - previous.european_price),
                    )
                    if change <= tolerance:
                        return dataclasses.replace(result, price_change=change)
                if steps == cap:
                    raise LatticeConvergenceError(
                        f"CRR price tolerance {tolerance} could not be "
                        f"confirmed within {cap} steps"
                    )
                previous = result
            steps = min(steps * 2, cap)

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
            LatticeDegeneracyError: No valid probabilities at the step cap.
            LatticeConvergenceError: Price bounds, cash grid limits or
                tolerance checks failed.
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
            LatticeDegeneracyError: No valid probabilities at the step cap.
            LatticeConvergenceError: Price bounds, cash grid limits or
                tolerance checks failed.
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
