# Scalar pricing performance

From the repository root with uv installed, run the
[benchmark](../benchmarks/performance.py) with the locked dependencies.

```sh
uv sync --locked --python 3.11
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --no-sync \
  python benchmarks/performance.py
```

The [quickstart put](../README.md#quickstart) has spot and strike 100,
six months to expiry, 4% interest, 20% volatility and no dividends.
Each batch reuses one pricer and the same inputs. European pricing returns
the Greeks as well. American pricing includes its European reference.

| Batch | Price per unit | Local median | CI limit |
| --- | ---: | ---: | ---: |
| 500 European | 4.64694534 | 0.030528 s | 0.50 s |
| 10 American, 128 steps | 4.82218794 | 0.031068 s | 0.50 s |
| 1 American, 512 steps | 4.82635282 | 0.044821 s | 0.50 s |

These are batch times on Linux x86-64, AMD EPYC 9V74, CPython 3.11.18
and mpmath 1.4.1. Compare the same batch across revisions. The counts
differ to give the faster paths enough work to time reliably.

The script warms each batch once, then reports the median wall time of
five batches using `time.perf_counter`. Timing excludes imports, setup and
checks. Every price must match to eight decimal places and each tree must
use the requested depth. Any mismatch or median above the limit gives a
nonzero exit status.

The limit allows over ten times the slowest local median for shared
runners. It catches large slowdowns and can miss smaller regressions.
Before changing a limit, rerun both revisions on the same idle runner
with the same interpreter and lockfile. These fixed cases do not measure
batch implied volatility, dividend schedules or numerical convergence.
For independent checks see [reference comparisons](reference.md).
