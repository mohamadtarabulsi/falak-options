# Falak Options documentation

Start with a [single contract](../README.md#quickstart), [run the option
chain notebook](../examples/chain.ipynb) or [load your own
CSV](pricing.md#price-your-own-csv). The notebook calculates implied
volatility and Greeks for valid quotes and identifies rows to fix.

## Choose a workflow

| I want to… | Start here |
| --- | --- |
| Price a contract or solve for volatility | [Inputs, units and conventions](pricing.md#pricing-conventions) |
| Compare theoretical prices with bid and ask | [Quote comparisons](pricing.md#compare-prices-with-your-quotes) |
| Keep quote IDs and rejected rows in pandas | [Analyze a DataFrame](pricing.md#analyze-a-dataframe) |
| Interpolate calls across strikes and expirations | [Volatility surfaces](surface.md) |
| Measure risk under changes in spot and volatility | [Portfolio scenarios and batch pricing](portfolio.md) |
| Price a European option under stochastic volatility | [Heston](heston.md) |
| Understand exercise and solver settings | [Pricing and inversion algorithms](algorithms.md) |

## Inspect the evidence

- [Market quotes](market.md) compares interpolated call prices with held-out
  SPXW quotes and reports the size of the misses.
- [Reference calculations](reference.md) compares prices, Greeks and
  implied volatility with QuantLib and explains the numerical tolerances.
- [Performance](performance.md) records timing measurements and the
  environment used to obtain them.

For local development, see the [contribution guide](../CONTRIBUTING.md)
and [release checks](operations.md).
