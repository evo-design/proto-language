# Running Tests

The test suite has two tiers:

| Tier | Command | What runs | Marker |
|------|---------|-----------|--------|
| **Unit** | `pytest --cpu-only --no-envs` | Fast, fully mocked, no I/O | *(none needed)* |
| **Tool env** | `pytest --cpu-only` | Builds/runs real tool envs (MAFFT, pyhmmer, ...) | `@pytest.mark.uses_env` |
| **Network** | `pytest --with-network` | Calls a live external service (ColabFold MSA server, NCBI, ...) | `@pytest.mark.network` |

- `--with-slow` adds slow tests; `--only-slow` runs only them
- `--with-network` adds tests that call a live external service (`@pytest.mark.network`); `--with-slow` does not imply it
- `--with-ext` adds `extensive` combinatorial tests (and slow tests)
- `@pytest.mark.requires_credential("ENV_VAR")` skips a test unless that credential is set
- `--multi-gpu` runs only tests marked `uses_gpu(n)` with `n >= 2`, slow ones included
- `--no-envs` skips tests that build or run a tool env (`@pytest.mark.uses_env`, applied automatically to GPU tests) and fails any other test that reaches one; CI's unit run uses it

## Test Markers

When writing tests, use these markers:
```python
import pytest

# Mark a test as requiring GPU
@pytest.mark.uses_gpu
def test_gpu_function():
    ...

# Mark a test as slow (skipped unless --with-slow or --only-slow is passed)
@pytest.mark.slow
def test_long_running_operation():
    ...

# Mark a test as building or running a real tool env (MAFFT, pyhmmer, etc.)
@pytest.mark.uses_env
def test_with_mafft():
    ...

# Mark a test that calls a live external service (skipped unless --with-network)
@pytest.mark.network
def test_live_msa_search():
    ...

# CPU tests don't need explicit marking (auto-marked)
def test_cpu_function():
    ...
```

- By default, all tests are marked as CPU-only unless explicitly marked with `@pytest.mark.uses_gpu`.
- By default, all tests are marked as fast unless explicitly marked with `@pytest.mark.slow`.
