# Seeding and Determinism

How a program seed reaches optimizers, generators, and constraints, how per-call seeds advance, and what a seed does and does not make reproducible. Tool-side seeding (the `stochastic=True` flag, cache and dedup rules, batch splitting) is documented in `proto-tools/notes/seeding.md`; this note covers the language layer that feeds it. Tests: `tests/language_tests/optimizer_tests/test_seed_propagation.py` and `tests/tests_cpu/test_program_checkpoints.py`.

## Seed Flow

```
Program(seed=S)                                   Program.__init__, once
└─ derive_seeds(S, len(optimizers))
   └─ optimizer.config.seed = s_i                 Optimizer.seed is a property over config.seed
      └─ every optimizer run: _prepare_run() → _reset_seed_state()
         ├─ optimizer._rng = random.Random(s_i)
         └─ derive_seeds(s_i, len(generators) + len(constraints)), in list order
            ├─ generator._set_program_seed(g_j)   per-call seed stream
            └─ constraint._set_program_seed(c_k)  written into the constraint's configs
```

- `derive_seeds` (`proto_language/core/optimizer.py`) spawns children with NumPy `SeedSequence(parent).spawn(count)`. Children are positional, so adding, removing, or reordering optimizers, generators, or constraints changes the seed every later component receives.
- `Program.__init__` (`proto_language/core/program.py`) overwrites every optimizer's seed when `seed` is set, logging a warning for each optimizer seed it replaces. Derivation happens only at construction: `Program.seed` is a plain attribute, so assigning it afterwards changes the checkpoint fingerprint but not the optimizer seeds. Without a program seed, each optimizer keeps its own `config.seed` (`BaseOptimizerConfig.seed`, `proto_language/utils/base.py`).
- `Optimizer._reset_seed_state` runs at the start of every optimizer run, so running a stage again (`run_stage(i)` a second time, or `Program.run()` twice) replays the same streams (`test_rerun_determinism`).
- Optimizer-internal randomness comes from that seed: `self._rng` (MCMC, genetic algorithm, MAP-Elites) or `np.random.default_rng(self.seed)` built inside `run()` (gradient, CMA-ES, surrogate). The cycling `protein-hunter` pipeline draws one fold seed per cycle from `random.Random(config.seed)`, reset at each run by `CyclingOptimizer._reset_seed_state` (`proto_language/optimizer/cycling_optimizer.py`).
- An unseeded optimizer (`seed=None`) clears its generators' streams and leaves constraint configs as configured; see below.

## Generators: One Advancing Seed per Call

`Generator._set_program_seed` (`proto_language/core/generator.py`) stores a `random.Random(g_j)`, or `None` when unseeded. `Generator._next_seed()` returns the next draw from it (an int below `2**31`), or `None`. Generators pass `seed=self._next_seed()` to each proto-tools call (e.g. `esm2_generator.py`, `proteinmpnn_generator.py`) or seed a local NumPy RNG with it (`semigreedy_mutation_generator.py`, `position_weight_generator.py`).

- Every sample call in a stage gets the next seed from the stream, and the whole sequence of seeds replays on a rerun.
- The seed is per tool call, never per item. proto-tools seeds a `stochastic=True` tool once per execution and relies on the tool's own sampling to diversify a batch (`proto-tools/notes/seeding.md`, Architectural invariants). A generator that makes several tool calls per sample draws one seed for each (the RFdiffusion + MPNN generators).
- Unseeded, `_next_seed()` returns `None`, so stochastic tools draw fresh randomness and skip their cache and dedup.
- Fixed overrides: `LigandMPNNGeneratorConfig.tool_seed` and `MPNNMutationGeneratorConfig.ligand_mpnn_tool_seed` replace the stream with a constant tool seed; `MPNNMutationGenerator` with `rng_mode="global"` seeds NumPy's global RNG once per run from `rng_seed`.

## Constraints: Seeds Written into Configs

Constraints have no stream. `Constraint._set_program_seed` (`proto_language/core/constraint.py`) walks `function_config` and `backward_config` recursively (Pydantic models, dicts, lists, tuples) and, when the optimizer is seeded:

- sets every `seed` field or key to the constraint's child seed, including nested proto-tools configs (every proto-tools `BaseConfig` has a `seed` field). Child seeds span `[0, 2**32)`; a model field declaring narrower bounds (`VinaDockingConfig.seed` is `1 <= seed < 2**31`) gets the seed folded into them (`_seed_within_bounds`), and an unbounded or in-range field gets it unchanged;
- sets every `seeds` field or key to `[seed]`, so a multi-seed setting such as `alphafold3_config={"seeds": [0, 1]}` runs a single seed. proto-tools does the same whenever `seed` is set (`run_alphafold3` in `alphafold3.py`, `run_protenix` in `protenix.py`), so seed ensembles only run unseeded.

The written seed stays fixed for the run: every evaluation of that constraint sends the same seed. For a deterministic tool the seed is ignored. For a stochastic tool (Boltz-2, Protenix, AlphaFold3, Chai-1, OpenDDE), a repeat of an identical batch can be served from proto-tools' whole-call cache, while different batches draw from the same seed.

Three constraint families advance the seed instead, sending `seed + n` on their n-th evaluation: AF2-binder structure configs (`next_af2_binder_seed`, `proto_language/utils/alphafold2_binder.py`), the AF2 hallucination and fixbb configs (`next_af2_design_seed`, `proto_language/utils/alphafold2_design.py`) and the ESMFold2 inversion binder constraints (`_next_seed`, `esmfold2_inversion_binder_constraint.py`). `_set_program_seed` resets their `_evaluation_seed_offset` to 0 at every run, seeded or not.

Unseeded, `_set_program_seed(None)` writes nothing, so a `seed` you set on a constraint config is used as is. Seeded, it is overwritten.

## What a Seed Reproduces

With the same program, seed, code, and inputs, a run makes the same tool calls with the same seeds. Outputs match only as far as the tools themselves are deterministic for a given seed. Outside a seed's control:

- **GPU numerical noise.** Fused kernels, cuDNN autotuning, and bf16 reductions are not bit-exact between runs, and no seed controls them (`proto-tools/notes/seeding.md`, RNG vs hardware non-determinism). Folding and scoring constraints return slightly different values on a rerun. A score close to a filter threshold, an MCMC acceptance decision, or a near-tie in a ranking can flip, and the trajectories diverge from there. Compare reruns approximately or by distribution, not bit for bit.
- **How a batch is split.** Under the default local `ToolPool` (`Program._resolve_compute`), a list-input tool call is partitioned across GPU slots, and each partition of a seeded stochastic call gets `derive_chunk_seed(seed, first_item_index)` (`proto_tools/utils/tool_pool.py`). The same seeded program on a node with a different number of visible GPUs therefore gives different stochastic outputs. `run(device="modal")` sends each GPU call as one `dispatch_to_modal` execution (`proto_language/modal.py`), so the call keeps its seed, as on a single-GPU node. See `proto-tools/notes/seeding.md` (Reproducibility caveats) for chunk-size splits.
- **Tool-specific diversification.** Some wrapped samplers do not advance their RNG per item, so identical inputs in one call return identical outputs (`proto-tools/notes/seeding.md`).
- **Code and tool versions.** `run_info.json` and checkpoint `code_version` record them (`notes/filesystem.md`, Run Info).

An unseeded program reproduces nothing. `Program.run(checkpoint_dir=...)` warns when `seed` is `None`.

## Resume

Checkpoints are written per completed stage and, with `checkpoint_interval`, every N iterations within a stage (`notes/filesystem.md`, Checkpoints). The fingerprint compares the program seed and leaves out component `seed`/`seeds` fields (`_FINGERPRINT_EXCLUDED_FIELDS`, `proto_language/core/program.py`), since each stage rewrites them from the program seed. Without a program seed, a changed component seed is not detected.

A resumed run restores the last completed stage's results and runs the next stage from its start. That stage's optimizer seed was derived in `Program.__init__`, and `_reset_seed_state` restarts its streams, so it makes the same tool calls as the uninterrupted run (`test_resume_after_stage_one_reproduces_uninterrupted_run`).

A resume from a mid-stage checkpoint (`stage_{i}_iter_{k}.json`) cannot restart the streams: the uninterrupted run had advanced them through `k` iterations. The checkpoint stores their positions instead: the optimizer `_rng` state (`random.Random.getstate()`), each generator's `_next_seed` stream state, and each constraint's `_evaluation_seed_offset` cursors (seeds written into constraint configs are fixed per run and are rewritten by `_reset_seed_state`). `_restore_mid_stage_state` sets them after `_reset_seed_state`, so iteration `k + 1` draws the seeds the uninterrupted run drew there (`test_resume_mid_stage_reproduces_uninterrupted_run`, which also checks every stream's final state). Run state a checkpoint cannot capture is refused up front: optimizers that build an RNG inside `run()` (gradient, CMA-ES, surrogate) or keep other unsaved state refuse `checkpoint_interval`, as does `MPNNMutationGenerator` with `rng_mode="global"`.

The limits above still apply. GPU noise can make the two runs diverge. A resume on a node with a different GPU count also splits stochastic calls differently, and `device` is excluded from the fingerprint, so this mismatch is not reported.

## Authoring Rules

- Generators: pass `seed=self._next_seed()` once per tool call; never derive per-item seeds or use the global `random` / `np.random` state (`implement-generator` skill).
- Optimizers: pass `seed=config.seed` to `super().__init__()` and draw from `self._rng` or an RNG built from `self.seed` inside `run()` (`implement-optimizer` skill).
- Constraints: a stochastic tool is seeded through a `seed` field on the constraint config or on a nested proto-tools config, which the optimizer seed overwrites. When each evaluation must draw differently, follow the `_evaluation_seed_offset` pattern above.
