# Release notes

## Unreleased

- Analyze European bid and ask quotes with `chain.analyze_chain` and the
  optional `pandas` extra. Keep the input rows, including failed quotes,
  alongside midpoint IV, Greeks and a reason for each failure.
- Try the [option chain notebook](examples/chain.ipynb) and follow the
  [CSV pricing guide](docs/pricing.md) to use your own quotes.

## 0.4.1

### Install from PyPI

- Install with `python -m pip install falak-options`. Add the `vector`
  extra for batch pricing, vectorized implied volatility and Heston pricing.
- Explain why the market example refines the American put tree to 256
  steps while the Quickstart uses 128. Pricing behavior is unchanged.

## 0.4.0

### Price a portfolio and investigate questionable quotes

- Screen European calls for inconsistent bounds, strike slopes, convexity
  and calendar ordering. Interpolate prices and recover implied volatility
  inside the supported grid.
- Aggregate signed positions and Greeks, reprice scenarios and distribute
  large batches across workers. Improve decimal arithmetic at extreme inputs.
- Price European calls and puts under Heston with caller-supplied parameters.
  Check the implementation against QuantLib and the constant-volatility model
  against a separate numerical integral.

On one Cboe SPXW snapshot, 536 of 549 held-out call estimates fell within
the spread. The mean absolute midpoint error was 0.094516 index points.
These are same-day interpolation results. Performance on other dates and
in illiquid markets remains unmeasured.

### Verify the release

Try the interactive calculator in `docs/index.html`. See `docs/market.md`
for the sample, selection rules and limitations. The release includes
a wheel, a source distribution, checksums and signed build provenance.

## 0.3.0

### Check model prices against quotes

Run `python -m falak_options examples/market.csv --market` from a checkout
or call `quote_csv.audit_csv(path, market=True)`. Each result reports the
unrounded model price, its position relative to the spread and the signed
distance to the nearest edge. Prices inside the spread have zero gap.
Use `--audit` without bid and ask columns to inspect the European price,
exercise premium and tree diagnostics. The default CSV output is unchanged.

### Pricing fixes

- Require a more accurate fit for tiny European premiums. Previously a
  call priced at 1e-13 could be reported as converged at a volatility
  that repriced it near 9e-9. The regression covers both inversion paths.
- Preserve precision for nearly equal strikes and spots. Handle extreme
  tails in batch inversion without losing the residual to underflow.
- Keep the stock at zero after a cash dividend exhausts its value.
  Correct exercise values at that boundary and tighten the admissibility
  checks for American implied volatility.

A cash-dividend put can have multiple implied volatilities. Check the
recovered premium on a finer grid. See the
[pricing checks](https://github.com/mohamadtarabulsi/falak-options/blob/v0.3.0/docs/reference.md)
for the QuantLib comparison and its scope.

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
