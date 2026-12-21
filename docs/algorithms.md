# Pricing and inversion

The routines use zero-based indices. In the pseudocode, `←` assigns a value,
`=` tests equality and indentation groups statements. Ranges include both
endpoints. Vector assignments read all inputs before writing any results.

## When should a holder exercise?

The American holder compares immediate exercise with the discounted value of
waiting. A European holder has no such choice. Tracking both values on the
same cash-dividend tree isolates the value of that choice.

**Inputs.** A valid, nondegenerate Cox–Ross–Rubinstein tree with N steps,
ascending spot prices S at each level, payoff P, discounted branch weights
and any cash payments already grouped by step. Use a zero yield with a cash
schedule. The pricer handles expiration and zero volatility separately.

**Output.** The American price, European reference, early exercise premium,
step count and a flag recording whether exercise strictly won at any node.

### Select a mesh

**Inputs.** Initial depth, maximum depth and optional absolute tolerance
per unit. Expiry and the deterministic path bypass this loop.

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
puts. No finite-mesh test proves a global error bound.

### One step of waiting

The branch weights already include discounting. A cash payment shifts the
spot at which the holder continues. Interpolate on the current level's spot
grid. Extend the grid below the ordinary down branches by B nodes.
For total preterminal payments D, starting price S and up factor u,
B is the ceiling of log(S / (S − D)) / (2 log u). Reject D ≥ S or
B above 8,192. For targets still below the grid, extend the first
segment and floor the result at zero. Index B at level zero is the root.

```text
Hold(next, level)
    for j ← 0 to level + B
        hold[j] ← downWeight × next[j] + upWeight × next[j + 1]
    if there is no payment at level
        return hold

    for j ← 0 to level + B
        target ← max(0, S[level, j] − payment[level])
        value ← LinearInterpolate(S[level], hold, target)
        shifted[j] ← max(0, value)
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
        american ← Hold(american, level)
        if the tree has cash payments
            european ← Hold(european, level)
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
    price ← max(american[B], reference)
    return (price, reference, price − reference, N, exercised)
```

A missing payment counts as zero. At expiration, a call with strike 100,
spot 105 and a final payment of 6 can pay 5 just before the payment or 0
after it. The American node takes 5. The European node takes 0. Only the
current and next levels are needed, so storage grows linearly with N + B.

See the [tree rollback](../src/falak_options/crr_american.py) and its
[exercise and dividend tests](../tests/test_crr_american.py).

## When is the volatility estimate reliable?

For European calls the quote must lie strictly between max(0, A − K)
and A, where A and K are discounted spot and discounted strike. Swap
A and K for puts. At a limit the quote cannot identify a finite positive
volatility. The scalar solver raises and the vector solver marks that row
as refused. American inversion also rejects immediate exercise value.
Interpolated cash payments can yield nearby roots. Reprice on the chosen
mesh and check sensitivity to depth before using the estimate.

On a nearly flat price curve, many volatilities can give almost the same
price. A small nonzero pricing error alone can therefore be misleading.

**Inputs.** A function that returns volatility, signed price error and
optional vega at a trial volatility. Supply two bounds, price and volatility
tolerances, a minimum vega and a limit on trial evaluations.

**Output.** The best endpoint, number of trial evaluations and a convergence
flag. The calling solver decides how to handle failure.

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
[convergence tests](../tests/test_solver_convergence.py) and
[small-premium regression](../tests/test_crr_iv_solver.py).

## Which input line produced each price?

**Input.** A UTF-8 CSV with at least one contract and the
[required columns](../README.md#price-your-own-csv). Extra columns may
contain quoted line breaks.

**Output.** Each contract's first physical line and `Decimal` price per unit,
in input order. A parsing or pricing error stops the run before any results
are returned.

```text
PriceCSV(source)
    names ← ReadAndValidateHeader(source)
    prices ← empty list
    while another record remains
        line ← number of physical lines consumed + 1
        contract ← ReadAndValidateRecord(source, names)
        if contract.style = European
            price ← BlackScholes(contract)
        else
            price ← AmericanTree(contract, 128)
        append (line, price) to prices
    if prices is empty
        report a missing contract and stop
    return prices
```

For example, if a quoted note spans lines 2 and 3, the first price refers
to line 2 and the next to line 4. The command rounds prices to four decimal
places only after all contracts succeed. With `--output`, it writes and
closes a temporary file, then creates a hard link at the requested path.
This last step fails if the path already exists.

See the [CSV reader](../src/falak_options/quote_csv.py),
[command](../src/falak_options/__main__.py) and
[CSV tests](../tests/test_quote_csv.py).
