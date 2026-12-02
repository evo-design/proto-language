---
name: implement-optimizer
description: >
  Implements, modifies, or debugs optimizers in the proto-language DSL.
  Covers the full lifecycle: BaseOptimizerConfig with ConfigField, Optimizer
  subclass with __init__/run, dual-pool architecture (result/proposal sequences),
  constraint evaluation (filter + scoring), decorator registration, export chain,
  and pytest test coverage. Use when working with optimizers, MCMC, beam search,
  rejection sampling, cycling, or sequence optimization algorithms.
allowed-tools:
  - Read
  - Write
  - Bash
  - Glob
  - Grep
---

# implement-optimizer skill

## Before You Start

1. **Read the registry** to see all existing optimizers:
   - `proto_language/optimizer/__init__.py`
2. **Find a similar implementation** by type:
   - Iterative (MCMC): `proto_language/optimizer/mcmc_optimizer.py`
   - Batch (greedy): `proto_language/optimizer/rejection_sampling_optimizer.py`
   - Autoregressive (beam): `proto_language/optimizer/beam_search_optimizer.py`
   - Cycling: `proto_language/optimizer/cycling_optimizer.py`
   - Gradient-based: `proto_language/optimizer/gradient_optimizer.py`
3. **Read the base class**: `proto_language/core/optimizer.py`
4. **Read the decorator/registry**: `proto_language/optimizer/optimizer_registry.py`

## Optimizer ABC Contract (Summary)

The `Optimizer` ABC requires two abstract methods: `__init__` and `run`.

- **`__init__`**: Takes `constructs`, `generators`, `constraints`, plus config. Stores `self.config = config` before calling `super().__init__()`, which runs `_validate_optimizer()`.
- **`run`**: Executes the optimization loop. Modifies segments' `result_sequences` and `proposal_sequences`.

**Note**: Subclass `__init__` signatures take `config` as a single parameter and unpack it into the ABC's individual parameters via `super().__init__()`. Pass `seed=config.seed`. `Optimizer.seed` is a property backed by `config.seed`; `Program(seed=…)` derives child seeds that overwrite each optimizer's `config.seed` at init. Pass one seed per proto-tools call and never derive per-item seeds; proto-tools seeds a `stochastic=True` tool once per execution (see `notes/seeding.md` and `proto-tools/notes/seeding.md`).

## Dual-Pool Architecture

Every optimizer manages two sequence pools per segment:

```
result_sequences    Persistent top-K results across iterations
                      Size: num_results (from config or program-level default)

proposal_sequences   Temporary proposals generated each step
                      Size: num_proposals (computed from config)
```

**Flow per optimization step**:
1. Copy `result_sequences` -> `proposal_sequences` (expanded/contracted as needed)
2. Apply generators to mutate `proposal_sequences`
3. Evaluate constraints on `proposal_sequences`
4. Update `result_sequences` based on scores

## Filter vs Scoring Constraints

```
Filter constraints (threshold set)     Evaluated FIRST, binary pass/fail
    | only passing proposals proceed
Scoring constraints (no threshold)     Evaluated on survivors only
    |
Aggregate score = weighted sum/product of scoring constraint results
```

- Rejected proposals receive `filter_penalty` (default: `inf`) and skip scoring entirely
- Use `constraint.evaluate(mask=...)` to selectively evaluate only certain proposals

## Key Base Class Methods

| Method | Purpose |
|--------|---------|
| `score_energy(operation="add")` | Evaluate ALL constraints; populates `self.energy_scores` |
| `_initialize_sequence_pools()` | Set up `proposal_sequences` from `result_sequences` with cycling |
| `_save_progress_snapshot(step)` | Save current state to `self.history` |
| `_validate_optimizer()` | Comprehensive validation (called in `__init__`) |
| `_prepare_run()` | Reset history, prepare for fresh run |
| `_should_stop()` | Call after each completed iteration except the last; when True (deadline or plateau), save a final snapshot with `_save_progress_snapshot` (it records `stop_reason`) and `break`. Set `_supports_early_stop = True` on the class to opt in, otherwise the deadline is only checked between stages |
| `_maybe_checkpoint(iteration, last=...)` | Call at the end of each iteration that did not stop (after the `_should_stop()` break). To support `config.checkpoint_interval`, set `_mid_stage_checkpoint_refusal = None`, save any run state beyond the shared pools/energies/history/seed streams in `_extra_mid_stage_state()` / `_restore_extra_mid_stage_state()`, and when `self._resume_state` is set, call `_restore_mid_stage_state()` after `_prepare_run()` instead of the initial scoring and continue at the returned iteration + 1 (MCMC, GA, rejection sampling). Otherwise give the class a `_mid_stage_checkpoint_refusal` reason |
| `_scheduled_weights(step)` / `_reweight_energies(population, energies, step)` | For a config that inherits `WeightScheduleConfig` (per-constraint `constraint_weight_schedules`): wrap the proposal generation and scoring of step `step` (step 0 for the starting state) in one `with self._scheduled_weights(step):` block, with snapshots and checkpoints outside it, and inside it, before comparing candidates kept from earlier steps with new proposals, shift their energies to the step's weights with `_reweight_energies` (exact, from their constraint metadata; MCMC, GA, CMA-ES, MAP-Elites). An unknown or filter label raises at construction, and `plateau_patience` is refused with a schedule whose weight changes |
| `_capture_initial_state()` | Snapshot state before run (for multi-run) |
| `_restore_initial_state()` | Restore to captured state |

## Implementation Steps

For complete config class and optimizer class templates, use the `Read` tool to load:
- **Templates**: `.claude/skills/implement-optimizer/TEMPLATES.md`

Summary of the workflow:
1. **Config class** — inherit `BaseOptimizerConfig`, use `ConfigField`, declare `num_steps`/`num_results`
2. **Optimizer class** — `@optimizer` decorator, `@final`, implement `__init__` and `run`
3. **`_update_results`** — implement your selection logic (greedy, MCMC, etc.)

## Decorator Argument Reference

| Argument | Type | Required | Description |
|----------|------|----------|-------------|
| `key` | `str` | Yes | Unique kebab-case identifier |
| `label` | `str` | Yes | Human-readable name |
| `config` | `Type[BaseModel]` | Yes | Pydantic config class |
| `description` | `str` | Yes | What this optimizer does |
| `uses_gpu` | `bool` | No | Default `False`. Set `True` if the optimizer requires GPU resources |
| `tools_called` | `list[str] \| None` | No | Default `None` (none). proto-tools keys the optimizer calls itself, beyond its constraints' and generators' (e.g. cycling's structure predictors) |
| `targets_single_segment` | `bool` | No | Default `False`. Set `True` for optimizers that operate on one segment (BeamSearch, Cycling, Gradient) |
| `compatible_generators` | `list[str] \| None` | No | Default `None` (any generator). Restrict to specific generator keys |
| `required_constraint_mode` | `"discrete" \| "gradient" \| None` | No | Default `None`. `"gradient"` accepts `gradient`/`dual` constraints; `"discrete"` accepts `discrete`/`dual` |

## Single-Segment Optimizers

If your optimizer operates on one segment (BeamSearch, Cycling, Gradient), both wirings are required and must match:

1. Set `targets_single_segment=True` in the `@optimizer(...)` decorator — this is the discoverable hint the dispatcher reads.
2. Add `target_segment: Segment` as the first `__init__` parameter, before `constructs`, then call `self._validate_target_segment(target_segment)` from `__init__` (see `proto_language/core/optimizer.py`).

Mismatched wirings (decorator says single-segment but `__init__` doesn't take `target_segment`, or vice versa) surface at instantiation, not registry time.

## Export Chain

Add to `proto_language/optimizer/__init__.py`:

```python
from .my_optimizer import MyOptimizer, MyOptimizerConfig

__all__ = [
    ...
    "MyOptimizer",
    "MyOptimizerConfig",
]
```

## Documentation

Documentation reference pages are auto-generated from Python docstrings and field descriptions. To update documentation, update the Python config docstrings/field descriptions in the source code.

New optimizer modules carry a module-level header with an `Examples:` section, matching the `proto_language/core/` docstring standard (see `notes/dev.md`).

## Test Requirements

File: `tests/language_tests/optimizer_tests/test_{name}_optimizer.py`

Required tests:
1. **Initialization** — verify config storage and validation
2. **Config validation** — invalid configs raise `ValidationError`
3. **Run completes** — verify `run()` completes without error
4. **Score improves** — verify scores improve over steps (for iterative optimizers)
5. **History tracking** — verify snapshots saved at correct steps
6. **Multi-segment** — verify works with multiple constructs/segments
7. **Filter constraints** — verify filter + scoring constraint interaction

See `TEMPLATES.md` for complete test templates (including the `_setup_components` helper pattern) and `notes/testing.md` for mocks, fixtures, and component coverage.

## Validation Checklist

Copy this and check off as you go:

- [ ] Config class inherits `BaseOptimizerConfig` with `ConfigField`
- [ ] `@optimizer` decorator with unique kebab-case key
- [ ] `@final` decorator on class
- [ ] `__init__` stores `self.config = config`, then calls `super().__init__()` with unpacked config and `seed=config.seed`
- [ ] `run()` calls `_prepare_run()`, `_initialize_sequence_pools()`, `score_energy()`, `_save_progress_snapshot()`
- [ ] `_update_results()` implements correct selection logic
- [ ] Export chain updated: `optimizer/__init__.py`
- [ ] Tests cover: init, config validation, run, score improvement, history, filter constraints
- [ ] Tests pass without tool envs: `pytest tests/language_tests/optimizer_tests/ --cpu-only --no-envs -x`
- [ ] Repo-wide checks pass (CI runs them; the component's test folder does not): `pytest tests/test_codebase_consistency.py tests/test_schema_metadata.py tests/test_docstring_consistency.py --cpu-only` and `python .github/scripts/validate_exports.py`
- [ ] Lint passes: `ruff check proto_language/optimizer/`
- [ ] Type check passes: `mypy proto_language/optimizer/`

If any check fails, fix before proceeding.
