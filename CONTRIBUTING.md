# Contributing

## Branches and reviews

- Branch name: `<name>/<issue>-<slug>` (example: `vlad/7-dataset-loader`).
- One linked issue per pull request.
- One reviewer per pull request.
- Keep `main` buildable.

## Definition of done

A change is done when it:

1. builds from a clean clone,
2. has at least one test,
3. is documented in the README or a module note,
4. logs benchmark numbers with hardware, driver, and commit hash in `results/`,
5. keeps golden images and dataset fixtures unchanged unless the change explains why they changed.

## Python workflow

```bash
python -m venv .venv
. .venv/bin/activate
pip install -e 'python/[dev]'
pytest -q python/tests
ruff check python/src python/tests tools
```

## C++ workflow

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

## Decision log

Interface or experiment-changing decisions go in `DECISIONS.md`. Data-contract changes require sign-off by all three owners and a `schema_version` bump.
