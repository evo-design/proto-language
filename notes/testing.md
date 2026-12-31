# Testing

Long-form testing reference for `proto-language`: commands, markers, placement, fixtures, mocks, and component coverage. `tests/conftest.py`, `pyproject.toml`, and `.github/workflows/` are the source of truth when this guide and code disagree.

## Commands

Use `--cpu-only` for normal local runs and `--cpu-only --no-envs` for a CI-equivalent unit run. Plain `pytest` skips slow and network tests, but it does not skip tests marked `uses_gpu` or `uses_env`.

```bash
pytest --cpu-only -x                              # fast CPU-focused feedback
pytest --cpu-only --no-envs                       # hermetic unit run, as unit-tests.yml runs it
pytest tests/language_tests/generator_tests --cpu-only -x
pytest -k "test_name" --cpu-only -x
pytest --cpu-only --skip-ci                       # additionally skip skip_ci and hide CUDA
pytest --with-network --cpu-only -v               # CPU tests including tool envs and live services, as integration-tests.yml runs it
pytest --gpu-only -k "esm2" -x                    # GPU-marked tests only, still respects slow/network gates
pytest --gpu-only --only-slow -k "beam_search" -x # slow GPU subset
pytest --multi-gpu                                # only uses_gpu(n >= 2) tests, slow ones included
pytest --cpu-only --random-order                   # shuffle order; deterministic otherwise

ruff check proto_language tests
ruff format --check
mypy proto_language/
python .github/scripts/validate_exports.py --verbose
```

Current GitHub workflows:

- `unit-tests.yml`: non-draft PRs and manual `workflow_dispatch`, runs `pytest --cpu-only --no-envs -q --override-ini="log_cli=false" --cov --cov-report=term-missing`.
- `integration-tests.yml`: scheduled/manual, and on a PR when the `run-integration` label is added and on each push while it stays; caches `~/.proto/.micromamba`, installs MAFFT and runs `pytest --with-network --cpu-only -v --random-order`, which includes the CPU `uses_env` and `network` tests that the unit run skips.
- `checks.yml`: non-draft PRs, runs `ruff check`, `ruff format --check`, `mypy proto_language/`, and export validation.
- `submodule-check.yml`: non-draft PRs, verifies `proto-tools` points at the latest `main`.
- `claude.yml`: responds to `@claude` mentions in issue/PR/review comments (code review or scoped Q&A); not a test workflow.

## Markers and Flags

| Marker | When to use | Selection behavior |
|---|---|---|
| `@pytest.mark.uses_gpu` | Test requires GPU execution. Optional args: `@pytest.mark.uses_gpu(n, kind=None)` skips unless ≥`n` accelerators of one kind — or of the named kind (`cuda`, `mps`) — are visible (defaults to 1, any kind). | Included by default unless also slow/network; skipped by `--cpu-only`; selected by `--gpu-only`; auto-skipped when too few GPUs visible. Mark every test that needs more than one GPU with its count: `--multi-gpu` runs exactly the tests with `n >= 2`, slow ones included, since `-m` cannot select on the count |
| `@pytest.mark.uses_cpu` | Auto-applied to non-GPU tests. Optional arg: `@pytest.mark.uses_cpu(n)` skips unless ≥`n` CPUs are visible (matches `proto_tools._detect_cpus`). | Auto-marked on bare tests; skipped by `--gpu-only`; parametric form gated on CPU count |
| `@pytest.mark.slow` | Test takes long enough to disrupt default feedback | Skipped by default; added by `--with-slow`; selected alone by `--only-slow` |
| `@pytest.mark.uses_env` | Test builds or runs a real proto-tools tool env (an unmocked tool call, e.g. MAFFT or pyhmmer). Auto-applied to `uses_gpu` tests; do not add it by hand there | Runs by default; skipped by `--no-envs` |
| `@pytest.mark.requires_credential("ENV_VAR", ...)` | Test cannot run without these credentials, named by the environment variable a proto-tools `ConfigField(credential=...)` falls back to (`NCBI_API_KEY`, ...). Use it rather than an in-body `os.environ` check, and only for tests that cannot run without the credential | Skipped at collection unless every one is set (a blank value counts as unset); a name no tool config declares fails the run, so a typo never skips a test forever |
| `@pytest.mark.extensive` | Combinatorial test (e.g. every optimizer × generator combination) too broad for a normal run | Skipped unless `--with-ext` (or `--with-extensive`); `--with-ext` also lifts the slow gate |
| `@pytest.mark.network` | Test calls a live external service (an MSA/homology search, a sequence database, ...) rather than a mocked transport. Not for a local tool env — that is `uses_env`; a test that also runs a tool env keeps `uses_env` too | Skipped by default; added by `--with-network`, which `--with-slow` and `--with-ext` deliberately do **not** imply, so an upstream queue or outage never decides how long a run takes |
| `@pytest.mark.skip_ci` | Test is not valid in GitHub Actions or local CI simulation (e.g. needs a local file or service the runner lacks). Not for tests that are slow or run a tool: use `slow` or `uses_env` | Skipped when `GITHUB_ACTIONS=true` or `--skip-ci` |
| `@pytest.mark.asyncio` | Optional explicit marker for async tests | `asyncio_mode=auto` is enabled, so async tests do not normally need it |
| *(no marker)* | Fast CPU test | Auto-marked `uses_cpu` by `conftest.py` |

Flag interactions:

- `--cpu-only` skips `uses_gpu`.
- `--gpu-only` skips auto-marked CPU tests, but does not by itself add slow or network tests.
- `--with-slow` ALSO runs slow tests; `--only-slow` runs ONLY them. Gate flags follow the same
  three families as proto-tools: `--with-*` widens, `--only-*` narrows, `--no-*`/`--*-only` excludes.
- `--with-network` ALSO runs `network` tests. `--with-slow` deliberately does not imply it: an
  upstream queue or outage would otherwise decide how long a run takes. For only those tests, add
  `-m network`.
- `--with-ext` (or `--with-extensive`) ALSO runs `extensive` tests, and lifts the slow gate with them.
- `--multi-gpu` deselects every test that needs fewer than two GPUs and lifts the slow gate, so it
  runs exactly the `uses_gpu(n >= 2)` tests. `network` tests among them still need `--with-network`.
- `--skip-ci` skips `skip_ci` tests and sets `CUDA_VISIBLE_DEVICES=""`.
- `--no-envs` skips `uses_env` tests (so every GPU test too). An unmarked test that still reaches a tool env fails instead of building it: the `_no_env_builds` fixture makes `ToolInstance._ensure_env`, which every env-backed dispatch passes through, raise `... reached the '<toolkit>' tool env under --no-envs`. Fix such a test by mocking the tool call (preferred when the subject is proto-language logic), or mark it `uses_env` if it exists to run the real tool.
- Hardware count gates (`uses_gpu(n)`, `uses_cpu(n)`) apply whenever the relevant kind of test is selected: the test is skipped if fewer than `n` resources are visible. Counts come from `proto_tools.utils.device.visible_gpus` and `proto_tools.utils.tool_pool._detect_cpus` so they match what tools actually see, and GPUs are counted per accelerator kind: `uses_gpu(n)` wants `n` devices of ONE kind, not `n` devices in total. The GPU gate is skipped under `--cpu-only` (every `uses_gpu` test is already skip-marked, no need to shell out to `nvidia-smi`).
- **Semantic change vs. pre-parametric behavior:** bare `@pytest.mark.uses_gpu` is shorthand for `uses_gpu(1)`, so on hosts with zero visible GPUs (and without `--cpu-only`) these tests now skip cleanly (`Requires 1 GPU, only 0 visible`) instead of attempting to run and erroring at first CUDA call. Strictly safer, but a real change worth knowing about when running locally on GPU-less hardware.

CPU tests need no marker. Add only the markers that change selection or environment assumptions.

## Placement

```
tests/
├── conftest.py
├── language_tests/
│   ├── constraint_tests/
│   │   ├── utils.py
│   │   ├── test_base_constraint.py
│   │   ├── test_constraint_registry.py
│   │   ├── test_sequence_composition/
│   │   ├── test_sequence_annotation/
│   │   ├── test_sequence_alignment/
│   │   ├── test_sequence_scoring/
│   │   ├── test_protein_quality/
│   │   ├── test_protein_structure/
│   │   ├── test_rna_expression/
│   │   ├── test_rna_secondary_structure/
│   │   └── test_rna_splicing/
│   ├── generator_tests/
│   ├── optimizer_tests/
│   └── test_*.py
├── utils_tests/
├── tests_cpu/
├── test_codebase_consistency.py
└── test_examples.py
```

Naming:

- File: `test_{component_name}.py`.
- Class: `Test{ComponentName}` for component suites. This repo uses test classes; the proto-tools submodule uses flat functions and its own conventions — see `proto-tools/notes/testing.md`.
- Method/function: `test_{behavior}`.

Put broad framework behavior in the nearest existing core test file. Put component-specific behavior beside neighboring component tests.

`tests/test_examples.py` checks the shipped examples without executing them (some build programs at import time and call GPU tools): every constraint, generator, and optimizer entry in `examples/jsons/*.json` must have a registered key and a config that validates against the registry's config model, and every `examples/**/*.py` must compile, resolve its `proto_language`/`proto_tools` imports, and pass only accepted keyword arguments to proto callables and config models. When you rename or remove a registry parameter, config field, or export, update the examples (regenerate a JSON from its generator script when it has one) in the same change.

## Fixtures

Autouse fixtures in `tests/conftest.py`:

- `mock_generator_registry`: maps optimizer-test mock generator classes to real registry keys so compatibility checks see the expected generator category and input type.
- `_no_env_builds`: under `--no-envs`, raises when a test reaches `ToolInstance._ensure_env` (see Flag interactions).
- `_default_raise_mode`: clears `PROTO_CAPTURE_ERRORS` so tool wrappers raise as by default (see `notes/error-handling.md`); a test that needs capture mode sets it with `monkeypatch.setenv`.
- `setup_test_logging`: writes `logs/pytest_{timestamp}.log` or `logs/pytest_{k_expression}.log`, suppresses noisy third-party loggers, and keeps console logging configurable with `--no-log-console`.

Other common fixtures:

- `sample_pdb_content`: minimal PDB content as a string.
- `temp_pdb_file`: temporary PDB file path with cleanup.
- `toy_json`: contents of `examples/jsons/toy.json`.

There is no global `gpu_available` fixture in this repo. If a GPU test needs a hardware check beyond marker selection, add a local helper or skip near the test body, following existing Malinois tests.

## Mock Generator Registry Map

`mock_generator_registry` maps these class names:

| Mock class | Registry key |
|---|---|
| `MockAutoregressiveGenerator` | `evo1` |
| `MockAutoregressiveGeneratorNoKVCache` | `evo1` |
| `ControlledMockGenerator` | `evo1` |
| `SegmentAwareMockGenerator` | `evo1` |
| `AccumulativeTrackingGenerator` | `evo1` |
| `TrackingKVCacheGenerator` | `evo1` |
| `MockMutationGenerator` | `random-protein` |
| `MockCyclingGenerator` | `random-protein` |
| `MockInverseFoldingGenerator` | `proteinmpnn` |

Mock classes should still declare matching `input_type` classvars in the test file. The fixture only patches registry key lookup.

## Constraint Mocks

Use `tests/language_tests/constraint_tests/utils.py` when testing the `Constraint` wrapper without a real registered constraint:

```python
from tests.language_tests.constraint_tests.utils import (
    mock_dna_only_scoring_function,
    mock_multi_input_scoring_function,
    mock_multi_input_scoring_function_disjoint,
    mock_protein_only_scoring_function,
    mock_single_input_scoring_function,
)
```

Custom mock scoring functions must mimic decorator metadata:

```python
from proto_language.core import ConstraintOutput


def my_mock_scoring(input_sequences, config=None):
    return [ConstraintOutput(score=0.5, metadata={}) for _ in input_sequences]


my_mock_scoring._constraint_config_class = None
my_mock_scoring._constraint_supported_sequence_types = ["dna", "rna", "protein"]
```

If the test covers registry behavior, use a real `@constraint` function instead of patching metadata manually.

## Assertion Patterns

```python
assert actual == pytest.approx(expected, abs=1e-6)

with pytest.raises(ValueError, match="must be positive"):
    do_something()

@pytest.mark.parametrize(
    ("sequence", "expected"),
    [
        ("GCGC", 0.0),
        ("AAAA", 1.0),
    ],
)
def test_scoring(sequence: str, expected: float) -> None:
    ...
```

Prefer message matches for user-facing validation errors. For internal invariants, matching the exception type is often enough unless the message is part of the contract.

## Component Coverage

Constraints should usually cover:

- scoring formula and edge cases: perfect, worst, boundary, empty/short input when relevant;
- supported and unsupported sequence types;
- invalid config validation;
- `ConstraintOutput` metadata propagation under `_constraints_metadata[<label>]["data"]`;
- threshold/filter behavior when the constraint is commonly used as a filter;
- tool-backed failure behavior: raise for hard failures, `MAX_ENERGY` only for proposal-local soft failures.

Generators should usually cover:

- config storage and validation;
- `assign()` validation, including unsupported sequence type and tied segments when relevant;
- `sample()` mutates each proposal in place and preserves expected length/type;
- multiple proposal sequences in `segment.proposal_sequences`;
- seed determinism when the generator owns stochastic behavior;
- GPU tests marked `uses_gpu` and slow tests marked `slow`.

Optimizers should usually cover:

- config validation and `num_results` resolution;
- constructor validation for unassigned generators/constraints and duplicate objects;
- `run()` completion on a small deterministic setup;
- filter constraints and all-filter behavior;
- history/tracking fields that downstream exports consume;
- multi-stage handoff or seed propagation when changing program-level behavior.

## Bug-Fixing Workflow

1. Write or identify a failing test that reproduces the bug.
2. Verify the failure with a narrow command, for example `pytest -k "test_name" --cpu-only -x`.
3. Fix the source.
4. Rerun the narrow test.
5. Run the relevant directory with `--cpu-only -x`.
6. Run `ruff check` on touched source/tests, and `mypy proto_language/` if the change touches typed framework code.

## Checklist

- [ ] Test file is in the closest matching directory.
- [ ] CPU tests are unmarked; GPU/slow/network/uses_env/skip_ci markers are applied only when needed.
- [ ] Tool calls are mocked unless the test exists to run the tool (then `uses_env`); `pytest --cpu-only --no-envs` passes.
- [ ] Edge cases cover boundary, invalid, and representative success behavior.
- [ ] Config validation has explicit tests for custom validators.
- [ ] Constraint tests assert score, metadata, and sequence-type behavior.
- [ ] Generator tests assert assignment, proposal mutation, and batch/proposal behavior.
- [ ] Optimizer tests assert validation, run loop, filtering, and history where relevant.
- [ ] Narrow tests pass with `pytest ... --cpu-only -x`.
- [ ] Repo-wide gates pass: `pytest tests/test_codebase_consistency.py tests/test_schema_metadata.py tests/test_docstring_consistency.py --cpu-only` and `python .github/scripts/validate_exports.py`.
- [ ] `ruff check proto_language tests` and `ruff format --check` pass for relevant files.
- [ ] `mypy proto_language/` passes when typed source changed.
