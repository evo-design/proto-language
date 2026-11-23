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
└── assets/
    ├── res{i}_con{c}_seg{s}_structure.{pdb|cif}
    ├── res{i}_con{c}_seg{s}_logits.npy
    └── *.csv        nested row-shaped metadata sidecars
```

Supported table formats are `csv`, `tsv`, `json`, and `xlsx`. For `xlsx`, the four tables are sheets in `<export-dir>/results.xlsx`; `sequences.fasta` and `assets/` are still written separately. Empty tables are materialized as empty files for non-XLSX formats.

Useful public helpers:

- `Program.to_dataframe(...)` for one flattened table in memory.
- `Program.to_fasta(...)` for FASTA-only output.
- `proto_language.utils.io.write_results_folder(...)` for the folder writer used by program and optimizer exports.

## Checkpoints

`Program.run(checkpoint_dir=...)` writes `<checkpoint_dir>/stage_{i}.json` after each completed stage (temp file + `os.replace`, so a file is never partial). Nothing is written without `checkpoint_dir`. Each file is cumulative (serialized result sequences, that stage's energies, all stage results and histories so far, and a fingerprint of the program), so once it is written the previous stage's file is deleted and the directory holds one checkpoint. `run(checkpoint_dir=..., resume=True)` loads the highest-numbered `stage_<n>.json` (other names are ignored) and reruns from the next stage; if that was the last stage, nothing reruns and the restored results export as the finished run did.

The fingerprint is taken when `run()` starts and covers the seed, `num_results`, promotion, segment labels/lengths, and per stage the optimizer class and config, generator classes and configs, and constraint labels, functions, weights, thresholds, and configs. Configs list only fields set away from their defaults, so a field added to a config later (with a default) does not invalidate earlier checkpoints. Config fields that may change between runs of the same program without changing results (`device`, `verbose`, `prediction_timeout`) are left out, as are component `seed`/`seeds` fields, which each stage overwrites from the program seed when it runs (the program seed itself is compared). So the same `Program` object can call `run(resume=True)` after catching a `TimeoutError`; without a program seed, a changed component seed is not detected. Resuming with a checkpoint whose fingerprint differs raises a `ValueError` naming each differing field, e.g. `fingerprint.stages[0].config.num_steps: checkpoint=5, program=6`.

The fingerprint covers settings, not code. Each checkpoint also records the code that wrote it (`code_version`: a short SHA-256 of every `.py` file in proto-language and proto-tools, so uncommitted, untracked, and installed code all count), and resuming with different code logs a warning naming the changed files rather than raising, since resuming after a deliberate fix is often intended. Non-Python files (data, YAML, tool-env requirements) are not covered; a checkpoint written before `code_version` existed logs that it cannot be checked.

A fresh run (`resume=False`) treats `checkpoint_dir` as its own. It logs a warning naming any `stage_<n>.json` already there, and those files are deleted when its first stage's checkpoint is written, so a run started without `resume=True` by mistake can be aborted before then without losing them. If the fresh run stops before its first checkpoint, the old files stay: a later resume of a different program raises on the fingerprint, and a resume of the same program from them is equivalent to resuming its own run, since stages are deterministic given the seed. Use a new directory per run to keep old checkpoints.

A stage cut short by `run(deadline=...)` is not checkpointed, so resume reruns it; see `notes/error-handling.md` (Time Limits).

## Persistent Storage

Persistent storage — model weights, tool environments, micromamba, databases, and package caches — is handled in the tools layer of the larger proto framework. The `proto-tools` submodule owns the `PROTO_*` environment variables that control these locations, and language generators/constraints inherit them through the tool calls they make.

Full reference (all `PROTO_*` variables, storage modes, shared-team weights, databases): `proto-tools/notes/storage.md`. Set these in the shell or job environment; `proto-language` picks them up through proto-tools calls.
