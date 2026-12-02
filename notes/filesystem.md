# Filesystem

This guide is about where files live and where runtime artifacts are written. For component behavior and contributor rules, use `CLAUDE.md`, the source code, and the relevant `.claude/skills/` workflow.

## Package Layout

```
proto_language/
├── core/                    Sequence, Segment, Construct, Constraint, Generator,
│                            Optimizer, Program, export helpers, validation
│   ├── sequence.py          Typed sequence plus optional logits, structure, metadata
│   ├── segment.py           One design region with proposal/result sequences
│   ├── construct.py         Ordered segments that form a biological construct
│   ├── constraint.py        Constraint wrapper, outputs, gradients, metadata writes
│   ├── generator.py         Generator ABC, assignment, tied-segment behavior
│   ├── optimizer.py         Optimizer ABC, scoring, history, export surface
│   └── program.py           Multi-stage orchestration and program-level export
├── constraint/              Registered scoring/filter functions by domain
│   ├── constraint_registry.py
│   ├── protein_quality/
│   ├── protein_structure/
│   ├── rna_expression/
│   ├── rna_secondary_structure/
│   ├── rna_splicing/
│   ├── sequence_alignment/
│   ├── sequence_annotation/
│   ├── sequence_composition/
│   └── sequence_scoring/
├── generator/               Registered proposal generators and registry
├── optimizer/               Search strategies and compiled-constraint providers
│   └── constraint_compiler/
└── utils/                   BaseConfig/BaseRegistry, scoring constants, IO,
                             logging, serialization, gradients, scheduling,
                             sequence matrices, ORF helpers
```

Important conventions:

- Add pluggable components under the appropriate `constraint/`, `generator/`, or `optimizer/` module and export them through the local `__init__.py` chain.
- Registries live beside their component families: `constraint_registry.py`, `generator_registry.py`, and `optimizer_registry.py`.
- `utils/io.py` owns result flattening and export writers. `core/program.py` and `core/optimizer.py` expose the public export methods.

## Tests

`tests/` is not a perfect mirror of `proto_language/`; it has several lanes:

```
tests/
├── conftest.py                         pytest flags, markers, fixtures, logging
├── language_tests/                     core/component behavior tests
│   ├── constraint_tests/
│   ├── generator_tests/
│   ├── optimizer_tests/
│   └── test_*.py
├── utils_tests/                        utility module tests
├── tests_cpu/                          CPU integration/regression workflows
├── test_codebase_consistency.py        repo-wide source consistency checks
└── README.md                           short marker reference
```

`tests/conftest.py` is the source of truth for custom pytest flags, automatic CPU marking, `skip_ci` behavior, and test logging. The `toy_json` fixture parses `examples/jsons/toy.json` as a dict (it is not loaded into a `Program`), so tests can assert against the `optimization_stages` schema.

See `notes/testing.md` for the long-form testing guide.

## Examples

`examples/` contains runnable programs and data. Current top-level conventions:

```
examples/
├── bin/         Standalone utility/analysis scripts; run directly
├── bindcraft/   Binder-design example programs and assets
├── germinal/    Antibody/VHH generation pipeline content
├── data/        Immutable reference assets used by examples
├── jsons/       Declarative JSON program definitions (optimization_stages schema)
└── scripts/     Larger Python workloads and generated program collections
```

Use `examples/scripts/` and `examples/jsons/` for idiomatic program shape. Domain-specific subtrees such as `germinal/` and `bindcraft/` carry their own assets and assumptions.

## Logs

Gitignored runtime logs:

| Path | Producer |
|---|---|
| `logs/pytest_*.log` | `setup_test_logging` in `tests/conftest.py` |
| `logs/proto_language_*.log` | `setup_logging()` default filename |
| `logs/<custom>.log` | `setup_logging(log_filename=...)` |
| `tests/logs/` | Reserved test log location |

`setup_logging()` defaults to `logs/` under the nearest project root containing `pyproject.toml`. During pytest, timestamped file logging is disabled unless a fixture or caller supplies `log_filename`; the test fixture does supply `pytest_*.log`.

## Exports

`Program.export()` and `Optimizer.export()` write an export directory. If `path` is `None`, the directory is created under the current working directory using the shared proto-tools export-name convention: `{project}__{YYYY-MM-DD_HHMMSS}`.

Layout:

```
<export-dir>/
├── sequences.<fmt>
├── constraints.<fmt>
├── constructs.<fmt>
├── optimization.<fmt>
├── sequences.fasta
├── run_info.json    Program.export only: code versions (see Run Info)
├── program.json     Program.export only: the program definition (see Program Definition)
└── assets/
    ├── res{i}_con{c}_seg{s}_structure.{pdb|cif}
    ├── res{i}_con{c}_seg{s}_logits.npy
    └── *.csv        nested row-shaped metadata sidecars
```

Supported table formats are `csv`, `tsv`, `json`, and `xlsx`. For `xlsx`, the four tables are sheets in `<export-dir>/results.xlsx`; `sequences.fasta`, `run_info.json`, `program.json`, and `assets/` are still written separately. Empty tables are materialized as empty files for non-XLSX formats.

Useful public helpers:

- `Program.to_dataframe(...)` for one flattened table in memory.
- `Program.to_fasta(...)` for FASTA-only output.
- `proto_language.utils.io.write_results_folder(...)` for the folder writer used by program and optimizer exports.

## Checkpoints

`Program.run(checkpoint_dir=...)` writes `<checkpoint_dir>/stage_{i}.json` after each completed stage (temp file + `os.replace`, so a file is never partial). Nothing is written without `checkpoint_dir`. Each file is cumulative (serialized result sequences with their logits and attached structures, so a resumed `structure_source="proposal_structure"` stage designs on the same structures, that stage's energies, all stage results and histories so far, a fingerprint of the program, and the `code_version` of the process that wrote it), so once it is written the previous checkpoint is deleted and the directory holds one checkpoint. `run(checkpoint_dir=..., resume=True)` loads the newest checkpoint (other names are ignored) and reruns from the next stage; if that was the last stage, nothing reruns and the restored results export as the finished run did.

### Mid-stage checkpoints

A stage whose optimizer config sets `checkpoint_interval=N` (`BaseOptimizerConfig`) is also checkpointed every N completed iterations as `<checkpoint_dir>/stage_{i}_iter_{k}.json`, except after its last iteration, which the stage checkpoint follows. An iteration is an MCMC step, a GA generation, or a rejection-sampling proposal batch. The file is cumulative too: the earlier stages' results and histories, the tools every stage has called so far, the running one included (`stage_tool_calls`, for `run_info.json`), and under `in_progress` the running stage's state from `Optimizer._mid_stage_state`: its stage-start pools (`_initial_state`), both sequence pools (sequences, logits, structures, and metadata), energies, history, the optimizer `_rng` state, each generator's seed-stream position, each constraint's `_evaluation_seed_offset` cursors, the plateau counters, and the optimizer's own extras (MCMC replica-swap counts; GA population energies and NSGA-II state; rejection-sampling sorted result energies). Non-finite energies are stored as `"inf"`/`"nan"` strings so they come back exactly; sequence metadata goes through `make_json_safe` as in exports, and logits come back as float64, as `_capture_initial_state` restores them. Newest is the largest `(stage to run next, completed iterations)`, so `stage_1_iter_40.json` supersedes `stage_0.json` and is superseded by `stage_1.json`; writing any checkpoint deletes the rest.

Resuming from `stage_{i}_iter_{k}.json` restores the earlier stages and arms stage `i`: `run_stage` skips promotion and pool initialization, the optimizer's `_prepare_run` restores the saved stage-start pools and resets the seed streams as usual, and `run()` then restores the saved state (`_restore_mid_stage_state`) in place of its initial scoring and continues at iteration `k + 1`. The resumed stage makes the same tool calls with the same seeds as an uninterrupted run (`test_resume_mid_stage_reproduces_uninterrupted_run`). The program-level tool cache is not saved, so a call the uninterrupted run would have served from cache runs again, with the same seed.

Supported: MCMC, genetic algorithm, and rejection sampling (`_mid_stage_checkpoint_refusal = None`). The other optimizers keep run state in `run()` locals or in objects that are not serialized, and refuse `checkpoint_interval` with that reason, both when constructed and when `Program.run` starts (the field can be assigned later). A generator can refuse too (`Generator._mid_stage_checkpoint_refusal`): `MPNNMutationGenerator` with `rng_mode="global"` draws from NumPy's global RNG, which no checkpoint owns. `checkpoint_interval` is not part of the fingerprint, so a run may resume with a different interval. A stage with `constraint_weight_schedules` resumes at the same weights: the weight is a function of the step, and each kept candidate's energy is shifted to the step's weights from the `weight` and `score` its saved constraint metadata records.

Each mid-stage file rewrites the whole history and both pools, so total checkpoint I/O grows with the square of the stage length. Pick an interval that writes a file every few minutes, not every iteration, especially with `track_proposals`.

The fingerprint is taken when `run()` starts and covers the seed, `num_results`, promotion, segment labels/lengths, and per stage the optimizer class and config, generator classes and configs, and constraint labels, functions, weights, thresholds, and configs. Configs list only fields set away from their defaults, so a field added to a config later (with a default) does not invalidate earlier checkpoints. Config fields that may change between runs of the same program without changing results (`device`, `verbose`, `prediction_timeout`) are left out, as are component `seed`/`seeds` fields, which each stage overwrites from the program seed when it runs (the program seed itself is compared; see `notes/seeding.md`). So the same `Program` object can call `run(resume=True)` after catching a `TimeoutError`; without a program seed, a changed component seed is not detected. Resuming with a checkpoint whose fingerprint differs raises a `ValueError` naming each differing field, e.g. `fingerprint.stages[0].config.num_steps: checkpoint=5, program=6`.

The fingerprint covers settings, not code. Each checkpoint also records the code that wrote it (`code_version` from `proto_language/utils/run_info.py`: a short SHA-256 of every `.py` file in proto-language and proto-tools, so uncommitted, untracked, and installed code all count), and resuming with different code logs a warning naming the changed files rather than raising, since resuming after a deliberate fix is often intended. Non-Python files (data, YAML, tool-env requirements) are not covered; a checkpoint written before `code_version` existed logs that it cannot be checked.

A fresh run (`resume=False`) treats `checkpoint_dir` as its own. It logs a warning naming any checkpoint already there, and those files are deleted when it writes its first checkpoint (stage or mid-stage), so a run started without `resume=True` by mistake can be aborted before then without losing them. If the fresh run stops before its first checkpoint, the old files stay: a later resume of a different program raises on the fingerprint, and a resume of the same program from them is equivalent to resuming its own run, since stages replay the same seeded tool calls (up to the GPU limits in `notes/seeding.md`). Use a new directory per run to keep old checkpoints.

A stage cut short by `run(deadline=...)` is not checkpointed at the cut, so resume continues it from its last mid-stage checkpoint, or reruns it from its start if it has none; see `notes/error-handling.md` (Time Limits).

## Run Info

`Program.export` writes `run_info.json`, the code and tool versions behind the exported results, collected by `proto_language/utils/run_info.py` when the export runs:

```json
{
  "proto_language": {"version": "0.1.0", "git_sha": "<40-hex>", "git_dirty": false, "git_unavailable": null, "code_digest": "<16-hex>"},
  "proto_tools": {"version": "0.1.0", "git_sha": "<40-hex>", "git_dirty": false, "git_unavailable": null, "code_digest": "<16-hex>"},
  "python": "3.12.13",
  "tools": {"random-nucleotide-sample": "1.0.0"},
  "tools_by_stage": [{"recorded": true, "tools": {"random-nucleotide-sample": "1.0.0"}}]
}
```

- An export after a resume records the exporting process's code; the checkpoint's `code_version` and the resume warning cover the earlier stages.
- `version` is the package's `__version__` (proto-language's is also its `pyproject.toml` version).
- `git_sha` / `git_dirty` come from the git checkout whose root holds the package; untracked files count as dirty. Outside such a checkout (a wheel install, or a package installed inside some other repository) both are `null` and `git_unavailable` says why; a git command that fails inside a checkout is logged as a warning and recorded the same way.
- `code_digest` is one short hash over the package's per-file source hashes (the checkpoint `code_version`), so it changes with any edit, committed or not, and equals across runs exactly when every `.py` file matches; two dirty checkouts at the same commit share a `git_sha` but not a digest.
- `tools` maps every tool the exported stages called to the version its outputs carried (`tool_version`, including the `+dirty` suffix; `proto-tools/notes/versioning.md`). `run_stage` records each stage's calls with `ToolRegistry.record_calls`, so the map holds what actually ran: the predictor a constraint's `structure_tool` selected, not every predictor it offers, plus tools reached outside `tools_called` (a cycling pipeline's folds, ad-hoc `Constraint(function=...)` components). Cache hits and calls sent to Modal count; a stage's records are saved in its checkpoint, so a resumed run keeps those of the stages it skipped. `export(stage=i)` covers stages `0..i`; `program.json` still lists every stage, since it records the program's definition.
- `tools_by_stage` lists each exported stage's tools with `recorded`. A stage restored from a checkpoint written before calls were recorded, or a program whose optimizers ran outside `Program.run`/`run_stage`, has `recorded: false` and lists the `tools_called` its registered components declare instead; an unknown declared key raises.

An export records the process that exports, so an export after a resume that warned about differing code records only the current code; the warning is in the log.

## Program Definition

The same format is how programs are written as JSON (`examples/jsons/`):

- `parse_program` (`proto_language/utils/program_json.py`) builds a `Program` from it, validating every component config through its registry, and returns any warnings, such as a generator that ties several segments to one sequence. Top-level `name`, `description`, and `version` keys are ignored.
- `proto-language program validate <file>` builds a program without running it and lists its stages. An invalid program exits 2 with the error.
- `proto-language program run <file> [--out DIR] [--checkpoint-dir DIR [--resume]] [--device modal]` builds, runs, and exports it. The JSON `name` names the default export folder.
- Parsing and serializing are inverses up to canonicalization. Validators turn shorthand into its canonical form (a structure path or URL into its contents), and building the optimizers fills settings left unset (`num_results`, each stage's derived `seed`), so `program.json` records the effective values.

`Program.export` also writes `program.json`, the program as it was configured, in the `constructs` / `optimization_stages` format the proto-language API parses and `examples/jsons/` uses (`serialize_program` in `proto_language/utils/program_json.py`):

- Segments are named `construct{i}-segment{j}`; generators, constraints, and single-segment optimizers reference them by that id.
- Each generator, constraint, and optimizer appears by registry key with its **full** config, defaults included, so the file states every setting, for example a constraint's `structure_tool` even when it was left at its default. A constraint also carries its `backward_config`, `label`, `threshold`, and `weight` where set.
- The top level carries `num_results`, `verbose`, and the program `seed`. Optimizer configs show the seed each stage was given, which a program seed derives.
- Credential fields (proto-tools `ConfigField(credential=...)`, such as `ncbi_api_key`) are left out at every depth. They fall back to environment variables, so dumping them would copy secrets into the export; a loader that omits them reads the environment again.
- An unregistered component (an ad-hoc `Constraint(function=...)`) is written with `"key": null` and its `"function"` (module and name), and a generator without a config model with `"config": null`. Both are recorded but cannot be parsed back; `serialize_program(program)` (strict, the default) raises on them instead, while `export` writes them so a finished run's export never fails on its definition.

Together with `run_info.json`, it answers which predictor and settings produced a result and at which code version.

## Persistent Storage

Persistent storage — model weights, tool environments, micromamba, databases, and package caches — is handled in the tools layer of the larger proto framework. The `proto-tools` submodule owns the `PROTO_*` environment variables that control these locations, and language generators/constraints inherit them through the tool calls they make.

Full reference (all `PROTO_*` variables, storage modes, shared-team weights, databases): `proto-tools/notes/storage.md`. Set these in the shell or job environment; `proto-language` picks them up through proto-tools calls.
