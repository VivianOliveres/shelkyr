---
paths:
  - "**/*.py"
  - "**/pyproject.toml"
---

# Python

Dependencies and the virtualenv go through `uv`; `just lint` and `just test` run ruff,
pyrefly, the project lints and pytest. Ruff holds the size limits and bans pandas.

- Type hints on every function signature.
- Configuration is ONE typed object, loaded once (`pipelines/src/config.py`); a module never
  reads `os.environ` itself. A secret field carries `field(repr=False)`.
- Loggers come from `utils.logging.get_logger`; no bare `print` in pipeline code.
- Concurrent I/O is bounded by a semaphore; files and clients open in a context manager.
- Framework dependencies (`torch`, `scikit-learn`, ...) are stable releases with a version
  range, never a `git+` branch. A feature that exists only on `main` gets its un-pin
  condition in a comment beside the dependency.

## Tests (pytest)

- Names: `test_<what>_<condition>_<expected>`. `tests/unit` needs nothing external and runs
  in pre-commit; `tests/integration` needs the compose stack and does not.
- Use real data structures: write real Parquet under `tmp_path` instead of mocking Polars
  frames. The object store is never hit in a unit test.
- An assertion on a log line needs a capture that can see the logger: if the logging helper
  stops propagating, `caplog` sees nothing and the assertion passes forever. Attach a
  handler to the module's own logger when in doubt.
