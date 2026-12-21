# SPDX-License-Identifier: Apache-2.0
"""Checks whether focused tests catch known, plausible implementation errors.

Run with the project's test dependencies. Each change affects a private copy
of the source tree. A skipped test, import error or crash fails this check.
"""

import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as etree

_ROOT = pathlib.Path(__file__).resolve().parents[1]
_PACKAGE = "falak_options"
# Each replacement must match exactly once. Keep one specific test per change.
_MUTATIONS = (
    (
        "black_scholes.py",
        "theo_price=max(_ZERO, spot * delta - cash)",
        "theo_price=max(_ZERO, spot * delta + cash)",
        "test_greeks_black_scholes.py::" "test_hull_15_6_call_price",
    ),
    (
        "black_scholes.py",
        "gamma=density / (spot * width)",
        "gamma=density / spot",
        "test_greeks_black_scholes.py::" "test_hull_15_6_gamma_value",
    ),
    (
        "iv_solver.py",
        "candidate = sigma - self._step(error, vega, vomma)",
        "candidate = sigma + self._step(error, vega, vomma)",
        "test_greeks_iv_solver.py::" "test_normal_path_uses_halley",
    ),
    (
        "crr_american.py",
        "discount = (-inputs.risk_free_rate * dt).exp()",
        "discount = decimal.Decimal(1)",
        "test_crr_american.py::" "test_two_step_put_discounts_early_exercise",
    ),
    (
        "heston.py",
        "weight = 1 - (1 - (-decay).exp()) / decay",
        "weight = (1 - (-decay).exp()) / decay",
        "test_heston.py::" "test_deterministic_limit[0]",
    ),
)


def _run(directory: pathlib.Path, tests: list[str], *, mutated: bool) -> None:
    """Checks the exact set of outcomes reported by a fresh pytest process."""
    # Import from the working directory, even with a wheel already installed.
    report = directory / "results.xml"
    report.unlink(missing_ok=True)
    command = [
        sys.executable,
        "-B",
        "-m",
        "pytest",
        "-q",
        "-p",
        "no:cacheprovider",
        "--import-mode=importlib",
        f"--junitxml={report}",
        *(str(_ROOT / "tests" / test) for test in tests),
    ]
    result = subprocess.run(
        command,
        cwd=directory,
        env=dict(
            os.environ,
            PYTHONPATH=str(directory),
            PYTEST_ADDOPTS="",
            PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
        ),
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    cases = (
        etree.parse(report).findall(".//testcase") if report.exists() else []
    )
    failures = [item for case in cases for item in case.findall("failure")]
    valid = (
        result.returncode == int(mutated)
        and sorted(case.get("name") for case in cases)
        == sorted(test.split("::")[-1] for test in tests)
        and all(
            case.find("error") is None and case.find("skipped") is None
            for case in cases
        )
        and len(failures) == int(mutated)
        and all(
            (item.text or "").rstrip().endswith(": AssertionError")
            for item in failures
        )
    )
    if not valid:
        expected = "an assertion failure" if mutated else "a clean baseline"
        raise RuntimeError(
            f"Expected {expected} for {tests}.\n"
            f"{result.stdout}\n{result.stderr}"
        )


def main() -> None:
    """Verifies the baseline and runs each source mutation in isolation."""
    with tempfile.TemporaryDirectory() as scratch:
        directory = pathlib.Path(scratch)
        package = shutil.copytree(
            _ROOT / "src" / _PACKAGE,
            directory / _PACKAGE,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
        _run(directory, [test for *_, test in _MUTATIONS], mutated=False)
        for module, old, new, test in _MUTATIONS:
            path = package / module
            source = path.read_text(encoding="utf-8")
            if source.count(old) != 1:
                raise RuntimeError(
                    f"Expected one occurrence of {old!r} in {module}"
                )
            path.write_text(source.replace(old, new), encoding="utf-8")
            _run(directory, [test], mutated=True)
            path.write_text(source, encoding="utf-8")
            print(f"{module} mutation caught by {test}")
    print(f"All {len(_MUTATIONS)} mutations caught by assertions.")


if __name__ == "__main__":
    main()
