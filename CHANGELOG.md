# Release notes

## 0.2.0

### Pricing

- Retry inadmissible binomial probabilities on finer trees. A one-year
  American put with spot 90, strike 110, rate 5%, volatility 0.4% and no
  dividends now returns 20 at 256 steps with default settings.
- Set `crr_price_tolerance` to check successive prices. Read `steps` and
  `price_change` on the result. The CSV command also accepts `--steps`,
  `--max-steps` and `--price-tolerance`.
- Extend the low-price grid for cash dividends and include both exercise
  opportunities at a payout. Reject unsupported schedules and grid sizes.
- Check European implied volatility quotes against both discounted bounds.
  Reject American quotes with no time value at immediate exercise.

### Migration

Style routers now propagate lattice failures by default. An explicit
`allow_european_fallback=True` permits a limited substitution after a
degenerate tree. Callers should handle the warning and record the actual
model. Pass zero continuous yield with a cash schedule, including when
all supplied payments fall after expiry. Batch European IV returns NaN
and increments `n_arb_refused` for prices at either bound.

### Verification

The locked checks include a QuantLib comparison, runtime budgets, branch
coverage and builds on Python 3.11 and 3.12. See [operations](docs/operations.md)
for reproduction steps and limitations.
