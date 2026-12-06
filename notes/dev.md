# Development Guide

Dev workflow for `proto-language` contributors: commands, initial setup and install troubleshooting, submodule sync, worktrees, the export-chain validator, and the CI workflows that gate PRs. For testing specifics see `notes/testing.md`; for batching see `notes/batching.md`.

## Quick Reference

```bash
ruff check proto_language tests        # lint (mirrors checks.yml lint job)
ruff format --check                    # formatting (mirrors checks.yml lint job)
mypy proto_language/                   # types (mirrors checks.yml mypy job)
pytest --cpu-only                      # CPU tests, including ones that build tool envs
pytest --cpu-only --no-envs            # CPU unit tests without tool envs (mirrors unit-tests.yml)
pytest --cpu-only --skip-ci            # additionally skip skip_ci tests, hide CUDA
pytest --network --cpu-only -v --random-order  # tool-env and live-service tests (mirrors integration-tests.yml)
python .github/scripts/validate_exports.py --verbose  # export-chain consistency
```

## Initial Setup

Follow [CONTRIBUTING.md](../CONTRIBUTING.md#development-setup) for the editable install of `proto-language` plus the `proto-tools` submodule. It is the source of truth; don't duplicate setup steps here.

### Which Checkout the Environment Imports

`pip install -e` records an absolute path, so an environment imports the checkout it was last installed from, whichever directory you run from. A shared environment such as the `proto-language` conda env may therefore import another clone or worktree, with a different proto-tools submodule pin. Check at the start of a session and after switching branch or worktree:

```bash
python -c "import proto_language, proto_tools; print(proto_language.__file__, proto_tools.__file__)"
```

Both paths should sit inside the checkout you are editing (`<checkout>/proto_language/` and `<checkout>/proto-tools/proto_tools/`). The symptoms of a mismatch do not point at the cause: an `ImportError` for a module plainly present in your tree (for example `No module named 'proto_tools.tools.masked_models.codonfm'`, raised because the env imports a different clone whose proto-tools has no CodonFM), a Pydantic error about a model you never touched, or a fix that has no effect. The file paths in the traceback name the checkout that was actually imported.

Fix it by installing this checkout (`pip install -e ".[dev]"`, then `pip install -e "./proto-tools[dev]"`, as in CONTRIBUTING.md), or by using an environment of your own. Installing into a shared environment repoints it for everyone who uses it. Do not prepend `PYTHONPATH`: setuptools' editable finders stay installed after `sys.path`, so any module your tree lacks still imports from the other checkout, mixing two trees in one process. `run_info.json` records the checkout a run actually imported (`notes/filesystem.md`, Run Info).

### `proto_tools` Import Fails After Install

If `import proto_tools` fails with `cannot import name 'ProdigalConfig' from 'proto_tools' (unknown location)`, or `proto_tools.__file__` is `None`, the environment likely has a stale, partial `proto_tools` directory in `site-packages`. It is left over from an install attempt made before the submodule was checked out. It has no top-level `__init__.py`, so Python treats it as a namespace package that shadows the editable install. `pip uninstall proto-bio` does not remove it, because those files are untracked, and reinstalling does not fix it.

Delete the stale directory, then reinstall:

```bash
SITE=$(python -c "import site; print(site.getsitepackages()[0])")
pip uninstall -y proto-bio
rm -rf "$SITE"/proto_tools "$SITE"/proto_bio-*.dist-info "$SITE"/__editable__*proto_bio*
pip install -e "./proto-tools[dev]"
python -c "import proto_tools; print(proto_tools.__file__)"   # should point at proto-tools/proto_tools/__init__.py
```

To avoid it, run `git submodule update --init --recursive` before any `pip install`.

## Submodule Sync

`proto-tools` is a git submodule tracking `main` (`.gitmodules` sets `branch = main`, `ignore = dirty`).

Pull both repos together when the submodule reference changes upstream:

```bash
git pull --recurse-submodules
# or:
git pull
git submodule update --init --recursive
```

Bump `proto-tools` to the latest published `main` and commit the new pointer in the parent repo:

```bash
git submodule update --remote proto-tools
git add proto-tools
git commit -m "Bump proto-tools submodule"
```

Set once per clone to auto-recurse on every `git pull`:

```bash
git config submodule.recurse true
```

`evo-design/proto-tools` is public, so workflows check out the submodule and install the `proto-bio` dependency declared in `pyproject.toml` from PyPI.

## Type Checking

`mypy proto_language/` (strict, with the `dev` extra's pinned `mypy==1.20.2`) checks every call into proto-tools against the pinned submodule: `mypy_path` points at `proto-tools/`, and the `proto_tools.*` override uses `follow_imports = "silent"`, so proto-tools' signatures and Pydantic models are enforced at call sites while errors inside proto-tools are left to its own CI. This holds however proto-tools is installed (mypy cannot see through setuptools' import-hook editable installs), and a missing submodule falls back to the installed package or fails as an unresolved import rather than silently becoming `Any`.

When a proto-tools bump breaks a call, fix the call. Pydantic coercions mypy cannot see — a path or PDB string for a `Structure`, a list for a `ChainSelection`, nested lists for `SequenceLogits`, dicts for `Complex` chains — are written out with the target type or `Model.model_validate(...)`; `Literal` narrowing uses `assert`/`TypeIs`, not a blanket ignore. Bare `np.ndarray` annotations report `[type-arg]` under older numpy stubs (seen with numpy 2.0.1, not with CI's current numpy), so match CI's numpy before chasing those.

## Git Worktrees

Worktrees check out multiple branches into separate directories without stashing the current branch.

```bash
git worktree list
git worktree add /path/to/wt existing-branch
git worktree add -b new-branch /path/to/wt
git worktree remove /path/to/wt
```

Parent repo — submodules are not auto-initialized in a fresh worktree:

```bash
git worktree add ../proto-language-feature feature-branch
cd ../proto-language-feature
git submodule update --init --recursive
```

A new worktree is not what your environment imports until you install it or use an environment of its own; check with the command in [Which Checkout the Environment Imports](#which-checkout-the-environment-imports).

Submodule (independent of any parent worktree):

```bash
cd proto-tools
git worktree add ../proto-tools-feature feature-branch
git worktree add -b my-feature ../proto-tools-my-feature
```

Edits inside a submodule worktree do not auto-update the parent's submodule pointer; commit the pointer update in the parent separately.

When working **inside** `proto-tools` — editing tools, standalone environments, or its infrastructure — follow the submodule's own repo instructions and `proto-tools/notes/` (tool environments, storage, device management, seeding, logging, error handling, testing), not this guide.

## Logging

`proto_language/utils/logging_config.py` centralizes logging: `setup_logging()`
installs a console handler plus an optional timestamped file handler under `logs/`.
Use `get_logger(__name__)` in framework code; never `print()`. The console handler
is bar-aware (`_BarAwareStreamHandler`), so logs route through `tqdm.write` while a
proto-tools spinner is active instead of corrupting it; spinner helpers are reused
from proto-tools via `proto_language/utils/spinner.py`.

## Export Chain Validator

`.github/scripts/validate_exports.py` runs AST-based checks on `__init__.py` files in both repos to catch missing or stale exports before they surface as runtime `ImportError`s. The script is stdlib-only and never executes the target modules.

```bash
python .github/scripts/validate_exports.py                # all domains
python .github/scripts/validate_exports.py --domain Tools # single domain
python .github/scripts/validate_exports.py --verbose      # show every check
```

Exit code is `0` on pass, `1` on errors. The script's module docstring is the canonical list of which checks run per domain. Intentional omissions live in the `exceptions` section of `.github/scripts/export_config.json`; add new exceptions there rather than mutating `__all__` to satisfy the check.

## CI Workflows

| Workflow | Trigger | What it runs |
|---|---|---|
| `unit-tests.yml` | non-draft PR, push to `main`, manual `workflow_dispatch` | `pytest --cpu-only --no-envs -q --override-ini="log_cli=false" --cov --cov-report=term-missing`; Installed Wheel Smoke builds the wheel, installs it with its PyPI dependencies into a clean venv and runs `scripts/smoke_installed_package.py` |
| `publish.yml` | Unit Tests pass on a push to `main` | Publishes `proto-language` `0.1.<run number>` to PyPI when something `scripts/pypi_paths.py` lists changed since the last `v*` tag; installs it back from PyPI and reruns the smoke script; creates a GitHub Release and comments on the merged PR |
| `pypi-release-label.yml` | PR opened or pushed (`pull_request_target`, from `main`) | Sets or clears the `auto:pypi-release` label from the same `scripts/pypi_paths.py` check; never checks out PR code |
| `checks.yml` | non-draft PR | Three parallel jobs: `ruff check` + `ruff format --check`; `mypy proto_language/`; `python .github/scripts/validate_exports.py --verbose` |
| `submodule-check.yml` | non-draft PR | Fails when the pinned `proto-tools` SHA differs from `evo-design/proto-tools@main`; fix with `git submodule update --remote proto-tools` and commit |
| `integration-tests.yml` | scheduled (daily 06:00 UTC) + `workflow_dispatch` + PRs labelled `run-integration` (on labelling and each later push) | Restore the `~/.proto/.micromamba` cache; install MAFFT; `pytest --network --cpu-only -v --random-order` |
| `claude.yml` | `@claude` in issue/PR/review comment | Code review or scoped question response |

See `notes/testing.md` for the test-side details (markers, fixtures, mocks) that these workflows exercise.

## Documentation

Reference docs are generated externally from this repo's registries, docstrings, and field descriptions plus `proto-tools` tool READMEs. Update source inputs — not generated pages — and merge; downstream regeneration picks up the change. There is no `docs_autogen.yml` workflow in this repo.

### Docstring standard

Google convention (ruff `D`, `convention = "google"`). `tests/test_docstring_consistency.py` checks that class/function `Args`/`Attributes`/`Returns` types match signatures, and holds every `proto_language/` module to the documentation standard: each module has a detailed header with an `Examples:` section containing a `>>>` snippet, and each public behavioral class has an `Examples:` section with a `>>>` snippet. Pydantic models (`BaseModel`), enums, and other data shapes (dataclasses, `NamedTuple`, `TypedDict`) are exempt — they document shape via `Attributes:`/values — as are package `__init__` aggregators. Modules and classes that predate the package-wide check are listed in the test's `_KNOWN_UNDOCUMENTED_MODULES` / `_KNOWN_CLASSES_WITHOUT_EXAMPLES` ratchets: delete an entry when you document it (the test fails while a fixed entry is still listed), and never add one.

Module-header template:

```python
"""<one-line summary ending with a period>.

<2-5 sentences: what the module provides and its role in the data model /
optimization loop.>

Examples:
    >>> from proto_language.core import Thing
    >>> thing = Thing(...)
    >>> thing.attr  # expected value
"""
```

Examples are illustrative, not executed (no `--doctest-modules`): use `>>> expr  # result` inline comments, never a separate expected-output line. ruff's `docstring-code-format` reformats the `>>>` blocks, so keep them valid, canonically-formatted Python. Module headers serve source readers; the generated reference docs are driven by class/function and `ConfigField` docstrings via `proto_language/utils/docs_api.py`, so user-facing classes need their own `Examples:`.
