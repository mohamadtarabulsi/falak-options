# Release and operating checks

## Reproduce a release

Start from a clean checkout of the release tag. Use Python 3.11 for the
full checks. Repeat the build and tests with Python 3.12 in a separate
environment. The lock file pins the audit environment. Installing the
library alone lets the package resolver choose compatible dependencies.

```sh
python -m pip install uv==0.13.9
uv sync --locked --all-extras --python 3.11
. .venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
black --check src/falak_options tests benchmarks tools
pylint --rcfile=pylintrc --recursive=y src/falak_options tests benchmarks tools
coverage run --branch --source=falak_options -m pytest -Werror
coverage report --fail-under=90
uv audit --locked
python tools/mutations.py
python tools/build_release.py
python benchmarks/performance.py
python benchmarks/reference.py
```

Reject a candidate if a check fails or skips required evidence. Inspect
the [runtime measurements](performance.md) on comparable hardware.
Run the tests from the unpacked source archive against the wheel in a
clean environment before distribution. Record the commit, artifact
hashes, Python version, lock file, check logs and reviewer decision.
For downloaded artifacts, verify the checksums in the download directory
with `sha256sum -c SHA256SUMS`. Keep a trusted copy of the approved
release and its configuration for rollback.

## Approve a use case

The [QuantLib comparison](reference.md) measures errors on a fixed grid.
It cannot establish a suitable tolerance for a particular position size,
hedge or portfolio. Before relying on results, have a quantitative
reviewer independent of development do the following.

1. Reconcile contract terms, exercise style, timestamps, day count,
   compounding, dividend conventions, units and multipliers with the
   source of record. Exclude unsupported contracts.
2. Choose price, sensitivity and repricing tolerances in advance.
   Reconcile representative positions and stressed books against an
   independent engine. Include near-expiry, deep in-the-money, low
   volatility and ex-dividend cases. Review outliers individually.
3. Repeat with finer meshes and shifted dividend dates. Set a finite
   `crr_price_tolerance` and a tested step ceiling. A change between
   adjacent meshes is a diagnostic. It cannot bound the absolute error.
   Record the effective steps, change, method and reference error.
4. Test peak batch volumes and failure handling before deployment.
   Track input age, rejected rows, fallback warnings, convergence
   failures, repricing residuals and elapsed time by instrument class.

## Respond to a failure

Quarantine the affected quotes when a solver fails, a batch contains
invalid results or a limit is breached. Keep the original inputs and
settings. Check bounds, time units, corporate actions and market data
before changing a tolerance. Leave European fallback disabled for
American valuations. Escalate unresolved differences for review.

For a regression, restore the last approved package and configuration in
a clean environment. Reprice affected batches, reconcile the differences
and obtain approval before resuming distribution. Never silently reuse
stale prices. See [migration notes](../CHANGELOG.md).

## Prepare a GitHub release

Once the tag and its checks have been verified, create a draft release
for the tag. In a separate commit on the default branch, update
`.github/release.txt` with the tag and its full commit hash, separated
by a space. The Release packages workflow verifies that the tag resolves
to that commit in the history of the default branch. It builds the
packages from the tag and tests the installed wheel using the tests
shipped in the source archive.

Only the attachment job can write to the repository. It checks the
digests and uploads files to the draft without replacing existing assets.
Review the checks, download the draft files and verify them before
publishing. A manual workflow run from the default branch can retry
the build for the recorded tag.

## Verify provenance and repeat the build

Use a recent GitHub CLI. Download into an empty directory and verify the
workflow identity on all three files before trusting the checksum list.

```sh
repo=mohamadtarabulsi/falak-options
gh release download v0.4.1 --repo "$repo"
for file in *.whl *.tar.gz SHA256SUMS; do
  gh attestation verify "$file" --repo "$repo" --bundle provenance.jsonl \
    --signer-workflow "$repo/.github/workflows/release.yml" || exit 1
done
sha256sum -c SHA256SUMS
```

The provenance identifies the workflow run on the default branch. Check
its `.github/release.txt` against the tag. The build script archives the
committed revision twice, orders entries, normalizes permissions and sets
timestamps from the commit. It refuses to write to a nonempty `dist/`.
Compare both digests with a fresh rebuild using the same Python and build
environment. The signature establishes origin. Quantitative suitability
requires separate review.

Each pull request compares the current code with v0.3.0 on the same
runner. Inspect the workflow summary and timings artifact. Treat slowdowns
above 20% as prompts to repeat measurements on an idle host. The mutation
check exercises a small set of selected mistakes. It does not estimate
coverage of all possible mutations.

## Publish the verified files to PyPI

Maintain a
[trusted publisher](https://docs.pypi.org/trusted-publishers/adding-a-publisher/)
for `falak-options` with GitHub owner `mohamadtarabulsi`, repository
`falak-options`, workflow `pypi.yml` and environment `pypi`.
Restrict that environment to the default branch. Run **Publish to PyPI**
from `main` with the published release tag. It verifies the signed
packages and uploads the same bytes. No long-lived upload token is needed.
In a fresh virtual environment, run
`python -m pip install --no-cache-dir falak-options` and
`python -m pip check`. Verify the installed version with
`python -m pip show falak-options` and run the README Quickstart.
