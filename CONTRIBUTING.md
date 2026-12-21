# Contributing

The code follows the [Google Python Style Guide](https://google.github.io/styleguide/pyguide.html).
Use type annotations and Google-style docstrings on public APIs. Keep examples
and tests synthetic. Include a regression test for each bug fix.

Use comments to explain assumptions, boundary cases and decisions that are
hard to infer from the code. Keep longer walkthroughs in the
[algorithm notes](docs/algorithms.md). Give each algorithm its inputs,
outputs and stopping conditions. Use indentation for scope and `←` for
assignment. Link to the implementation and the tests that cover it.

From a checkout, create and activate a Python 3.11+ virtual environment. Run
the following checks from the root. The linter uses Google's configuration
in `pylintrc` and runs separately from the library's dependencies.

```sh
python -m pip install -e '.[test]'
python -m pip install 'pylint==3.3.9' black
black --check src/falak_options tests benchmarks tools
pylint --rcfile=pylintrc --recursive=y src/falak_options tests benchmarks tools
pytest
```

Run the [locked release checks](docs/operations.md) before proposing a release.
