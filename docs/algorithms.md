# Pricing and inversion

The routines use zero-based indices. In the pseudocode, `←` assigns a value,
`=` tests equality and indentation groups statements. Ranges include both
endpoints. Vector assignments read all inputs before writing any results.

## When should a holder exercise?

The American holder compares immediate exercise with the discounted value of
waiting. A European holder has no such choice. Tracking both values on the
same cash-dividend tree isolates the value of that choice.

**Inputs.** Spot S, strike K, payoff P, years to expiry T, annual volatility
σ, continuously compounded rate r and yield q. Use q = 0 with a cash
schedule. Each payment needs a positive ex-time and a positive amount
below S. Validate every entry, discard payments after expiry and require
the present value of the remaining payments to be below S.

**Output.** The American price, European reference, early exercise premium,
step count, exercise flag and optional change between meshes. The flag
records a strict preference for exercise somewhere in the tree. It does
not say whether the holder should exercise today.

### Expiry and the deterministic path

At or below either cutoff (`min_time_to_expiry_years` or `min_volatility`),
the pricer uses zero steps. Compare immediate exercise with the discounted
expiry payoff. With cash payments, also test the payoff just before each
payment for calls or just after it for puts. Use the actual ex-times and
subtract the present value of cash already paid from S.

For a continuous yield, the discounted spread at time t is
`S exp(−q t) − K exp(−r t)`. When r and q have the same nonzero sign and
differ, test the stationary point `log(r K / (q S)) / (r − q)` if it lies
strictly between today and expiry. The European holder gets the expiry
payoff alone. The American holder gets the best discounted payoff.

### Select a mesh

**Inputs.** Initial depth, maximum depth and optional absolute tolerance
per unit. By default, start at 128 steps, cap the depth at 2,000 and
accept the first valid tree. With `dt = T / N` and `u = exp(σ √dt)`,
both branch probabilities are positive when
`1 / u < exp((r − q) dt) < u`.

**Output.** A price within exercise bounds, or an explicit error.

```text
Refine(initial, cap, tolerance)
    N ← min(initial, cap)
    previous ← none
    repeat
        if both branch probabilities are admissible
            current ← Price(BuildTree(N), payoff)
            require intrinsic ≤ current.american ≤ discountedUpperBound
            if tolerance is absent
                return current
            if previous exists
                change ← max(|current.american − previous.american|,
                             |current.european − previous.european|)
                if change ≤ tolerance
                    return current with change
            previous ← current
        if N = cap
            fail with degeneracy or unconfirmed convergence
        N ← min(2 × N, cap)
```

The upper bound uses the larger of today's amount and its discounted
value at expiry, with spot and yield for calls or strike and rate for
puts. A price outside the bounds or a cash grid too wide to construct
stops the calculation. With `crr_price_tolerance`, two valid meshes must
agree on both prices. The reported change measures that agreement. It
does not bound the error relative to the continuous model.

### One step of waiting

Assign each payment to the nearest step in 1 through N, rounding ties to
even before clamping. Sum payments on the same step. Terminal payments
use exact payoffs. Earlier payments shift the spot at which the holder
continues, so they need a grid of prices below the ordinary down branches.

Let D be the undiscounted sum of payments assigned before step N. When
D = 0, the grid needs no extra nodes (B = 0). Otherwise require D < S.
Adjacent nodes differ by a factor of u², so the range from S − D to S
spans `w = log(S / (S − D)) / (2 log u)` intervals. Reject w above 8,192.
Set `B = min(8192, ceil(w) + 1)` to leave room for a first down move
where possible. The root is at index B.

The branch weights include discounting. A payment can exhaust the stock,
which then stays at zero. Add the exact value at zero to the ascending
grid before interpolating. For a put at positive rates, exercise at zero
is worth the strike today, while waiting earns its discounted value.

```text
Hold(next, level, style)
    for j ← 0 to level + B
        hold[j] ← downWeight × next[j] + upWeight × next[j + 1]
    if there is no payment at level
        return hold

    remaining ← (N − level) × dt
    atZero ← P(0) × exp(−r × remaining)
    if style = American
        if S[level, 0] ≤ payment[level] and P(0) > atZero
            exercised ← true
        atZero ← max(P(0), atZero)
    grid ← prepend 0 to S[level]
    values ← prepend atZero to hold
    for j ← 0 to level + B
        target ← max(0, S[level, j] − payment[level])
        shifted[j] ← LinearInterpolate(grid, values, target)
    return shifted
```

### Backward induction

With no cash payments, use the analytic European price as the reference.
Waiting is optimal for calls with rate ≥ 0 and yield ≤ 0, and for puts with
rate ≤ 0 and yield ≥ 0. The shortcut below applies only in these cases.

```text
Price(tree, P)
    if no cash payments
        reference ← EuropeanPrice(tree.terms)
        if waiting is optimal by the rate and yield test
            return (reference, reference, 0, N, false)

    exercised ← false
    for j ← 0 to N + B
        before ← P(S[N, j])
        european[j] ← P(max(0, S[N, j] − payment[N]))
        american[j] ← max(before, european[j])
        if before > european[j]
            exercised ← true

    for level ← N − 1 down to 0
        american ← Hold(american, level, American)
        if the tree has cash payments
            european ← Hold(european, level, European)
        for j ← 0 to level + B
            exercise ← P(S[level, j])
            if payment[level] > 0 and the contract is a put
                after ← P(max(0, S[level, j] − payment[level]))
                exercise ← max(exercise, after)
            if exercise > american[j]
                american[j] ← exercise
                exercised ← true

    if the tree has cash payments
        reference ← european[B]
        if the contract is a put and r ≤ 0
            return (reference, reference, 0, N, false)
    price ← max(american[B], reference)
    return (price, reference, price − reference, N, exercised)
```

A missing payment counts as zero. At expiration, a call with strike 100,
spot 105 and a final payment of 6 can pay 5 just before the payment or 0
after it. The American node takes 5. The European node takes 0. Only the
current and next levels are needed, so storage grows linearly with N + B.

A cash payment only strengthens the case for waiting on a put when
r ≤ 0. Using the European tree price in that case avoids reporting a
spurious exercise premium from rounding.

See the [tree rollback](../src/falak_options/crr_american.py),
[cash grid](../src/falak_options/_dividends.py),
[exercise tests](../tests/test_crr_american.py) and
[boundary tests](../tests/test_american_boundaries.py).

## When is the volatility estimate reliable?

On a nearly flat price curve, many volatilities can give almost the same
price. A small nonzero pricing error alone can therefore be misleading.
Here, error is the model price minus the quote per unit. Volatility is an
annual fraction and vega is the derivative with respect to that fraction.

### Check the quote

Scalar inversion requires T above `min_time_to_expiry_years`. The vector
solver requires T > 0. For a European call, let A be discounted spot and
B discounted strike. Swap A and B for a put. Require
`max(0, A − B) < quote < A`. At either limit the quote cannot identify a
finite positive volatility. The scalar solver computes the limits with
guard digits and rounds once to working precision, matching the pricer.
It raises on an invalid quote. The vector solver marks that row as refused.

American inversion requires a quote strictly above immediate exercise
and strictly below the upper bound used for the tree. It also rejects
the zero-volatility price. A lower quote is invalid except for puts with
active cash payments. Capping a payment at the available stock can make
the put payoff nonconvex, so the deterministic price need not be a floor.
A bracket may contain multiple roots. Reprice the returned volatility
and check sensitivity to tree depth.

### Scalar European and American searches

The default volatility interval is [0.0001, 5]. The European solver
starts with Halley's method at 0.30 by default. It uses a Newton step
when `2 × vega² − error × vomma < vega²`. Accept a trial only if vega
exceeds 1e−6 and the absolute error is at most the smaller of
`newton_tolerance` (default 1e−8) and `vega × 1e−10`. At a volatility
endpoint, reject a positive error at the lower limit or a negative error
at the upper limit. If the iteration fails, use the bracketed search
below with `bisection_tolerance` (default 1e−8), a volatility tolerance
of 1e−10 and minimum vega `max(1e−6, bisection_tolerance / 1e−10)`.
The default limits are 50 Halley iterations and 200 bracketed trials.

The American solver uses the bracketed search directly. Each trial uses
the same pricing controls as a direct American valuation. Start the lower
endpoint above the deterministic cutoff and `|r − q| √dt`, with enough
room for the cash grid, respecting the configured volatility interval.
For cash payments without a mesh tolerance, a trial at 0.01 can replace
a lower endpoint if its price is at or below the quote. If needed, try
finer depths to find an admissible lower endpoint. Failure to find a
feasible bracket or resolve the root raises an error.

American trials supply no vega. An exact root suffices. Otherwise require
both the price tolerance (`crr_iv_price_tol`, default 1e−4) and volatility
tolerance (`crr_iv_xtol`, default 1e−6). These test inversion on the chosen
meshes. The separate `crr_price_tolerance` checks agreement across meshes.

### Shared bracketed search

**Inputs.** A function that returns volatility, signed price error and
optional vega at a trial volatility. Supply two bounds, price and volatility
tolerances, a minimum vega and a limit on trial evaluations.

**Output.** The best endpoint, number of trials after the two endpoint
checks and a convergence flag. The caller decides how to handle failure.

Maintain two endpoints with opposite error signs or an exact root. Keep
the smaller absolute error at b. Points c and d remember prior estimates.

```text
Search(low, high, limit)
    a, b ← Evaluate(low), Evaluate(high)
    if |a.error| < |b.error|
        swap a and b
    if a.error × b.error > 0
        return (b, 0, false)
    c, d ← a, a
    bisected ← true

    for k ← 0 to limit
        close ← |b.error| ≤ priceTolerance
        steep ← b.vega is known and b.vega > minimumVega
        narrow ← |a.sigma − b.sigma| ≤ sigmaTolerance
        if close and (b.error = 0 or steep or narrow)
            return (b, k, true)
        if k = limit
            return (b, k, false)

        if close
            trial, bisected ← Midpoint(a.sigma, b.sigma), true
        else
            trial, bisected ← Propose(a, b, c, d, bisected)

        point ← Evaluate(trial)
        d, c ← c, b
        if a.error × point.error < 0
            b ← point
        else
            a ← point
        if |a.error| < |b.error|
            swap a and b
```

The proposal estimates where the error crosses zero. The safeguards reject
a proposal that strays too far from the best endpoint or makes too little
progress relative to the preceding steps.

```text
Propose(a, b, c, d, bisected)
    if a, b and c have distinct errors
        trial ← InverseQuadraticRoot(a, b, c)
    else
        trial ← SecantRoot(a, b)
    bound ← (3 × a.sigma + b.sigma) / 4
    step ← |b.sigma − c.sigma| if bisected else |c.sigma − d.sigma|
    if trial lies between bound and b.sigma, inclusive
        if |trial − b.sigma| < step / 2 and step ≥ sigmaTolerance
            return (trial, false)
    return (Midpoint(a.sigma, b.sigma), true)
```

For example, suppose the bracket is [0.2, 0.6], b is 0.6 and vega is
unavailable. If the price error is small but nonzero and the volatility
tolerance is 0.01, the next trial is 0.4. If the error is exactly zero,
the search can already stop.

See the [shared search](../src/falak_options/_roots.py),
[European solver](../src/falak_options/iv_solver.py),
[American solver](../src/falak_options/crr_iv_solver.py),
[convergence tests](../tests/test_solver_convergence.py) and
[small-premium regression](../tests/test_crr_iv_solver.py).

### Vector European search

The optional float64 solver starts each eligible row at 0.30. It tries
up to 60 Newton iterations, clipping updates to [0.0001, 5]. A step
requires vega above 1e−12. Use the scalar endpoint and Newton acceptance
tests with a price tolerance of 1e−12 and a correction limit of 1e−10.
Unresolved rows go to bisection. Compare signs directly because the
product of two small errors can underflow.

```text
BisectRow()
    low, high ← 0.0001, 5
    if Error(low) ≤ 0 ≤ Error(high)
        repeat up to 200 times
            mid ← Midpoint(low, high)
            error ← Error(mid)
            if high − low ≤ 1e−10 and |error| ≤ 1e−8
                return mid
            if mid = low or mid = high
                break
            if error ≥ 0
                high ← mid
            else
                low ← mid
    return NaN
```

Refused and unresolved rows both produce NaN. The
[vector solver](../src/falak_options/iv_vec.py) counts them separately.
See the [vector parity tests](../tests/test_iv_vec_parity.py) and
[precision tests](../tests/test_european_precision.py).

## Which input line produced each price?

**Input.** A UTF-8 CSV with at least one contract and the
[required columns](../README.md#price-your-own-csv). Extra columns may
contain quoted line breaks.

**Output.** Each contract's first physical line and `Decimal` price per unit,
in input order. A parsing or pricing error stops the run before any results
are returned.

```text
PriceCSV(source, settings)
    names ← ReadAndValidateHeader(source)
    prices ← empty list
    while another record remains
        line ← number of physical lines consumed + 1
        contract ← ReadAndValidateRecord(source, names)
        if contract.style = European
            price ← BlackScholes(contract, settings)
        else
            price ← AmericanPrice(contract, settings)
        append (line, price) to prices
    if prices is empty
        report a missing contract and stop
    return prices
```

For example, if a quoted note spans lines 2 and 3, the first price refers
to line 2 and the next to line 4. By default the command rounds prices to
four decimal places after all contracts succeed. With `--output`, it
writes and closes a temporary file, then creates a hard link at the
requested path. This last step fails if the path already exists.

With `--audit`, the command includes unrounded prices, any supplied
`quote_id`, the European reference, exercise premium and tree diagnostics.
Unavailable fields stay empty. The `--market` mode adds a comparison with
`0 ≤ bid ≤ ask`. The signed gap is zero inside the spread, including either
endpoint. Below the bid it is `price − bid`. Above the ask it is
`price − ask`. Both comparisons use the unrounded price.

See the [CSV reader](../src/falak_options/quote_csv.py),
[command](../src/falak_options/__main__.py),
[CSV tests](../tests/test_quote_csv.py) and
[audit tests](../tests/test_quote_audit.py).
