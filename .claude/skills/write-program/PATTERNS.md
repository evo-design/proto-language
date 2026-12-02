# Common Program Patterns

Detailed examples of common program patterns. Load this file on demand when composing programs.

## Construct Identity (CORRECT vs WRONG)

All optimizers in a multi-stage program MUST share the **same construct objects by identity** (not copies). This is how state flows between stages:

```python
# CORRECT: Same construct object
construct = Construct([segment])
opt1 = RejectionSamplingOptimizer(constructs=[construct], ...)
opt2 = MCMCOptimizer(constructs=[construct], ...)  # Same object

# WRONG: Different construct objects — state won't flow between stages!
opt1 = RejectionSamplingOptimizer(constructs=[Construct([segment])], ...)
opt2 = MCMCOptimizer(constructs=[Construct([segment])], ...)  # Different!
```

## Multi-Stage: Rejection Sampling -> MCMC

Broad exploration then fine-tuning. See `examples/scripts/toy-multiple-optimizers.py`.

```python
segment = Segment(length=50, sequence_type="dna")
construct = Construct([segment])

# Stage 1: Explore broadly
gen1 = RandomNucleotideGenerator(RandomNucleotideGeneratorConfig(masking_strategy=MaskingStrategy(num_mutations=10)))
gen1.assign(segment)
c1 = Constraint(inputs=[segment], function=gc_content_constraint,
                function_config={"min_gc": 50, "max_gc": 100})
opt1 = RejectionSamplingOptimizer(constructs=[construct], generators=[gen1], constraints=[c1],
                     config=RejectionSamplingOptimizerConfig(num_samples=100, num_results=5))

# Stage 2: Fine-tune
gen2 = RandomNucleotideGenerator(RandomNucleotideGeneratorConfig(masking_strategy=MaskingStrategy(num_mutations=1)))
gen2.assign(segment)
c2 = Constraint(inputs=[segment], function=gc_content_constraint,
                function_config={"min_gc": 70, "max_gc": 80})
opt2 = MCMCOptimizer(constructs=[construct], generators=[gen2], constraints=[c2],
                     config=MCMCOptimizerConfig(num_results=1, num_steps=200))

program = Program(optimizers=[opt1, opt2], num_results=5)
program.run()
```

## Multi-Stage: Backbones Then Inverse Folding

Redesign the structures an earlier stage attached to each proposal (`Sequence.structure`), e.g.
RFdiffusion3 binder backbones, with any structure-input generator (`proteinmpnn`,
`proteinmpnn-homooligomer`, `ligandmpnn`, `fampnn`, `esm-if1`, `caliby`) by setting
`structure_source="proposal_structure"` and leaving `structure_inputs` unset. Each proposal is
designed on its own structure; `output_chain_id` names the chain the segment designs (inferred
when the structure has one protein chain; `proteinmpnn-homooligomer` ties every protein chain),
and the other chains stay fixed as context. A proposal without a structure, or whose chain does
not match the segment length, raises.

```python
binder = Segment(length=60, sequence_type="protein", label="binder")
target = Segment(sequence=target_seq, sequence_type="protein", label="target")
construct = Construct([binder, target])

# Stage 1: backbones (rfdiffusion-mpnn-binder writes each target+binder complex to proposal.structure;
# the binder is the last chain, "B" for a one-chain target).
gen1 = RFdiffusionMPNNBinderGenerator(RFdiffusionMPNNBinderGeneratorConfig(target_structure=target_pdb, target_chains=["A"]))
gen1.assign(binder)
opt1 = RejectionSamplingOptimizer(constructs=[construct], generators=[gen1], constraints=[cheap_binder_constraint],
                                  config=RejectionSamplingOptimizerConfig(num_samples=8, num_results=8))

# Stage 2: redesign every stage-1 backbone (2 designs each), refold, keep the best.
gen2 = ESMIF1Generator(ESMIF1GeneratorConfig(structure_source="proposal_structure", output_chain_id="B", temperature=0.1))
gen2.assign(binder)
plddt = Constraint(inputs=[binder], function=structure_plddt_constraint,
                   function_config=StructureBasedConstraintConfig(structure_tool="esmfold2"))
opt2 = RejectionSamplingOptimizer(constructs=[construct], generators=[gen2], constraints=[plddt],
                                  config=RejectionSamplingOptimizerConfig(num_samples=16, num_results=8))
Program(optimizers=[opt1, opt2], num_results=8).run()
```

The generator reads whatever structure each proposal carries **when it samples**:

- Use `RejectionSamplingOptimizer` for stage 2: every batch restarts from the stage's starting pool, so each
  design is on a stage-1 structure. Iterative optimizers (MCMC) sample from their current results, and a
  structure-prediction constraint (e.g. `structure-plddt`) replaces `proposal.structure` with its prediction,
  so later steps redesign the refolded structure instead of the original backbone.
- Do not let a stage-1 structure-prediction constraint score the backbone segment, for the same reason: the
  stage-2 generator would then design on the prediction, not the backbone.
- For homo-oligomer backbones (e.g. `rfdiffusion-mpnn-homooligomer`) use `proteinmpnn-homooligomer`, which ties
  every protomer chain. A single-chain generator with `output_chain_id` designs that chain against the other
  protomers' existing sequences; mirrored onto tied segments, the protomers no longer match the context they were
  designed in, and the assembly can refold with a different interface even when each protomer folds.
- Structures travel through stage handoff, `serialize_state()`/`restore_state()` and checkpoints, so a
  resumed run designs on the same structures. Not under `CyclingOptimizer`, which passes its own structures.
- To keep residues from the backbone, e.g. a motif after `rfdiffusion-mpnn-motif-scaffold`, set
  `proposal_fixed_positions` to their segment positions (1-indexed). Each proposal keeps those residues as they
  are in its structure, on every redesigned chain, and the generator raises if a design changed one. That is the
  structure's residue, not `proposal.sequence`: an RFdiffusion backbone carries the backbone model's co-designed
  sequence everywhere except the motif, so fixing other positions keeps those co-designed residues, not the
  stage-1 design. A fixed contig such as `"25,A36-55,25"` puts the motif at the same positions (26-45) in every
  proposal:

  ```python
  gen2 = CalibyGenerator(CalibyGeneratorConfig(structure_source="proposal_structure",
                                               proposal_fixed_positions=list(range(26, 46))))
  ```

## Program-Level `num_results`

Set `num_results` on Program to provide a default for all optimizers. Each optimizer resolves its result count as: **config num_results > program num_results > error**.

```python
# All optimizers default to 5 results unless overridden
program = Program(optimizers=[opt1, opt2], num_results=5)

# opt1 uses config.num_results=20 (overrides program default, logs warning)
# opt2 uses num_results=5 (from program default, since config.num_results is None)
```

## Checkpoints, Deadline, and Plateau Stop

`run(checkpoint_dir=...)` keeps the latest completed stage in `stage_{i}.json`; `resume=True` continues after it (same program and seed). For a stage too long for one job, set `checkpoint_interval=N` on its config (MCMC, GA, rejection sampling, where a rejection-sampling iteration is one proposal batch): the stage is also checkpointed every N iterations (`stage_{i}_iter_{k}.json`), and resume continues it from there with the same seeds as an uninterrupted run. Other optimizers refuse the field with a reason. `deadline` (absolute `time.time()` seconds) stops optimizers cooperatively, and `plateau_patience` / `plateau_min_delta` (MCMC, GA, CMA-ES, cycling, gradient, rejection sampling, MAP-Elites, surrogate) end a stage once the best energy stops improving. Semantics: `notes/error-handling.md` (Time Limits); files: `notes/filesystem.md` (Checkpoints); what a seed reproduces on resume: `notes/seeding.md`. `run(device="modal")` sends GPU tool calls to Modal; local runs keep workers warm in a `ToolPool`, and programs that alternate GPU tools can reload models every iteration (`notes/execution.md`).

```python
program.run(checkpoint_dir="ckpt", deadline=time.time() + 3600)  # TimeoutError if not finished
program.run(checkpoint_dir="ckpt", resume=True)  # skips completed stages, continues a mid-stage checkpoint

MCMCOptimizerConfig(num_results=1, num_steps=5000, checkpoint_interval=100)  # a preempted job loses < 100 steps

MCMCOptimizerConfig(num_results=1, num_steps=5000, plateau_patience=500)
```

## Stage Candidate Promotion

`Program(promotion=StagePromotionConfig(...))` prunes each stage's pool before the next stage: keep the top `max_candidates` by energy, skipping candidates within `min_hamming` (normalized) of one already kept. The next optimizer re-expands the pool to its `num_results` by cycling copies. Default `None` hands off the full pool.

```python
from proto_language.core import StagePromotionConfig

program = Program(optimizers=[opt1, opt2], num_results=32,
                  promotion=StagePromotionConfig(max_candidates=8, min_hamming=0.05))
```

Within a stage, `unique_results=True` on the rejection-sampling, genetic-algorithm and surrogate configs keeps one copy of each candidate in the results (a duplicate has the same sequence in every segment), returning fewer than `num_results` if too few distinct ones exist. MCMC, CMA-ES, gradient and cycling return one result per independent trajectory and MAP-Elites one per cell, so they have no such option.

Under `survivor_selection="nsga2"` or `"nsga2-constrained"`, each GA result's `metadata["genetic_algorithm"]` holds `pareto_rank` (1 = non-dominated front of the current population) and `crowding_distance` (null at a front's ends); the export carries them in the `metadata.genetic_algorithm` column.

For near-duplicates rather than exact copies, set `diversity_clustering=Mmseqs2ClusteringConfig(min_seq_id=0.9)` (from `proto_tools`) on the same three configs: wherever the results are selected, `mmseqs2-clustering` groups the candidates over the segments that vary, the best of each cluster is kept first, and remaining slots are filled with the next best only when there are fewer clusters than `num_results`. Promotion prunes those results in energy order, so the next stage receives a subset of the same per-cluster picks; `min_hamming` covers stages whose optimizer has no such option.

## Multi-Segment: Fixed Flanks + Variable Region

See `examples/scripts/program_intron_design.py`.

```python
left = Segment(sequence="ATCGATCG", sequence_type="dna", label="left_flank")
variable = Segment(length=100, sequence_type="dna", label="intron")
right = Segment(sequence="GCTAGCTA", sequence_type="dna", label="right_flank")
construct = Construct([left, variable, right])

gen = RandomNucleotideGenerator(RandomNucleotideGeneratorConfig(masking_strategy=MaskingStrategy(num_mutations=1)))
gen.assign(variable)  # Only variable region gets a generator

# Constraint can span multiple segments
constraint = Constraint(inputs=[left, variable, right], function=splice_fn, ...)
```

## Multi-Constraint Protein Design

See `examples/scripts/program_symmetric_proteins.py`.

```python
monomer = Segment(length=100, sequence_type="protein")
construct = Construct([monomer])

gen = RandomProteinGenerator(RandomProteinGeneratorConfig(masking_strategy=MaskingStrategy(num_mutations=1)))
gen.assign(monomer)

plddt = Constraint(inputs=[monomer], function=structure_plddt_constraint,
                   function_config={"structure_tool": "esmfold", ...})
ptm = Constraint(inputs=[monomer], function=structure_ptm_constraint,
                 function_config={"structure_tool": "esmfold", ...})
symmetry = Constraint(inputs=[monomer], function=protein_symmetry_ring_constraint,
                      function_config={"n_symmetric_units": 3, ...})

optimizer = MCMCOptimizer(
    constructs=[construct],
    generators=[gen],
    constraints=[plddt, ptm, symmetry],
    config=MCMCOptimizerConfig(num_results=1, num_steps=5000),
)
program = Program(optimizers=[optimizer], num_results=1)
program.run()
```

A constraint's weight can ramp over the steps of MCMC, GA, CMA-ES, MAP-Elites (fitness constraints) and
gradient stages with `constraint_weight_schedules`, keyed by the constraint's `label` (an unknown label raises).
Each step scores at its scheduled weight, and candidates kept from earlier steps are re-weighted from their
recorded scores before they are compared with new proposals. A schedule whose weight changes cannot be combined
with `plateau_patience`, and the GA needs `survivor_selection="energy"`:

```python
symmetry = Constraint(..., label="symmetry")
MCMCOptimizerConfig(num_results=1, num_steps=5000, constraint_weight_schedules=[
    ConstraintWeightSchedule(constraint_label="symmetry", start_weight=0.1, end_weight=2.0),  # linear ramp
])
```

## Incremental Stage Execution

```python
program = Program(optimizers=[opt1, opt2], num_results=5)

# Run stage 0 and inspect
program.run_stage(0)
results = program.get_stage_results(0)
print(f"Stage 0 best energy: {results['results'][results['best_result_idx']]['energy_score']}")

# Continue to stage 1
program.run_stage(1)
results = program.get_stage_results(1)
```

## Custom Logging

```python
def custom_logging(step: int, outputs: tuple[Segment]) -> None:
    seq = outputs[0].proposal_sequences[0]
    gc = seq._constraints_metadata["gc_content_constraint"]["data"].get("gc_content", "N/A")
    print(f"Step {step} | seq: {seq.sequence[:30]}... | gc: {gc}")

optimizer = MCMCOptimizer(..., custom_logging=custom_logging)
```

## Export Results

```python
program.run()

# Always writes a folder:
# 4 tables + sequences.fasta + run_info.json (code and tool versions) + program.json (full program definition) + assets/ (PDBs, .npy, nested CSV sidecars, etc.)
program.export(path="./results/", format="csv")

# xlsx produces a single results.xlsx workbook inside the folder
program.export(path="./results/", format="xlsx")

# Stage-specific export (multi-optimizer programs)
program.export(path="./stage0/", stage=0)

# Filter rows by segment / result_idx
program.export(path="./binders/", segments={"binder"}, result_indices={0, 1})

# Get a DataFrame for analysis (single-table API)
df = program.to_dataframe(table="sequences")

# FASTA output for bioinformatics pipelines
fasta_str = program.to_fasta()
program.to_fasta(path="results.fasta")
```

Optimizer instances support the same export shape (without `stage`):
```python
optimizer.export(path="./results/", format="csv")
df = optimizer.to_dataframe(table="sequences")
fasta = optimizer.to_fasta()
```

## Accessing Results

```python
program.run()

# Final sequences
for construct in program.constructs:
    for seq in construct.joined_sequences:
        print(seq.sequence)

# Energy scores from final optimizer
print(program.energy_scores)

# Structured results per stage
results = program.get_stage_results(stage_index=0)
for result in results["results"]:
    print(f"Result {result['result_idx']}: energy={result['energy_score']:.4f}")

# Per-constraint metadata
seg = construct.segments[0]
for seq in seg.result_sequences:
    for name, data in seq._constraints_metadata.items():
        print(f"  {name}: score={data['score']:.4f}")

# Optimization history
for snapshot in program.optimizers[0].history:
    print(f"Step {snapshot['time_step']}: scores={snapshot['energy_scores']}")
```

## Running Programs

```bash
# Run a Python program directly
python3 examples/scripts/toy.py

# Run with arguments (if script supports them)
python3 examples/scripts/program_symmetric_proteins.py \
    --monomer-length 100 --n-symmetric-units 3 --n-steps 10000
```

## Gradient-Based Optimization

Use `GradientOptimizer` with `PositionWeightGenerator` and gradient-capable constraints (any constraint with `mode in {"gradient", "dual"}` — see `ConstraintRegistry.list_all()`). The optimizer drives relaxed logits with an ML optimizer (Adam, etc.) and discretizes via the generator's sampling mode.

Full worked example: `examples/scripts/malinois_k562_specificity_gradient_design.py`. Sketch:

```python
from proto_language.constraint import MalinoisActivityConfig, malinois_activity_constraint
from proto_language.core import Constraint, Construct, Program, Segment
from proto_language.generator import PositionWeightGenerator, PositionWeightGeneratorConfig
from proto_language.optimizer import GradientOptimizer, GradientOptimizerConfig

segment = Segment(sequence="A" * 200, sequence_type="dna", label="enhancer_insert")
construct = Construct([segment], label="malinois_k562_specific_design")

generator = PositionWeightGenerator(PositionWeightGeneratorConfig(sampling_mode="argmax"))
generator.assign(segment)

constraints = [
    Constraint(
        inputs=[segment],
        function=malinois_activity_constraint,
        function_config=MalinoisActivityConfig(cell_type=ct, direction=direction, seq_length=200),
        label=label,
        weight=weight,
    )
    for ct, direction, label, weight in [
        ("K562",  "max", "malinois_k562_max",   1.0),
        ("HepG2", "min", "malinois_hepg2_min",  1.0),
        ("SKNSH", "min", "malinois_sknsh_min",  1.0),
    ]
]

optimizer = GradientOptimizer(
    target_segment=segment,
    constructs=[construct],
    generators=[generator],
    constraints=constraints,
    config=GradientOptimizerConfig(
        num_results=20, num_steps=300, lr=0.5, ml_optimizer="adam",
        lr_schedule="cosine", gumbel_logit_init=True,
    ),
)
Program([optimizer], num_results=20, seed=0).run()
```

Dual-mode constraints (any registered with both forward and `backward=`) can be reused in a downstream MCMC stage without re-registration; the optimizer selects the gradient or discrete callable automatically.

Build a dual-mode constraint with its registered backward: `ConstraintRegistry.create("borzoi-track-activity", segments, config_dict)` (or pass `backward=borzoi_track_activity_gradient_backward, backward_config=config`, where `config` is the `BorzoiTrackActivityConfig` instance also passed as `function_config`: `backward_config` does not default to `function_config`, and a dict is not validated for the backward, so `backward=` alone or a dict config fails on the backward's first config access). `Constraint(function=...)` alone is forward-only, so `GradientOptimizer` and `GradientGuidedMutationGenerator` reject it; Malinois is the exception, differentiated by the compiler. The DNA/RNA activity constraints differ in what surrounds the designed segment:

- `borzoi-track-activity` / `enformer-track-activity`: inputs are left flank, target, right flank. The target starts at the model's first output bin, so the left flank needs 163,840 bp (Borzoi) or 40,960 bp (Enformer) and the right flank 360,448 bp or 155,648 bp minus the target length; missing context is padded with `A`. The Borzoi gradient differentiates all four replicates (four passes per step) and needs `borzoi_ensemble_reduce_method="mean"`.
- `cherimoya-activity` and `puffin-promoter-activity` take one segment with fixed `context_left`/`context_right` (`left_context`/`right_context`) in the config; Puffin's gradient needs `sharpness_weight=0`.
- `splice-transformer-*` take left flank, intron core, right flank plus 4 kb contexts; flanks without logits need `soft=1` or `hard=1`.
- Clipped objectives (Borzoi, Enformer, Puffin `activity_threshold`) can saturate on a relaxed sequence and stop moving; `hard_start=hard_end=1.0` (straight-through) keeps the reported loss equal to the forward score of the decoded sequence.

For discrete search on the same constraints, `GradientGuidedMutationGenerator` inside `MCMCOptimizer` ranks substitutions by the first-order energy change; its `relative_temperature` is in units of the estimates' standard deviation, so the draw does not depend on the constraint's scale. Unlike `MCMCOptimizer`'s `temperature`, which divides raw energy differences, it is not in energy units. Greediness still varies with the number of allowed substitutions, so lower it for long segments.

Structure constraints have no `backward=` of their own; the constraint compiler differentiates them when `structure_tool` names a gradient backend: `esmfold` (pLDDT, pTM, PAE), `alphafold2_binder` (binder against a target), `alphafold2_hallucination` (one chain from scratch) or `alphafold2_fixbb` (a sequence for a reference backbone). Constraints on the same segment and backend config share one tool call per step. The single-chain backends take one protein input; fixbb's segment must have one residue per residue of `reference_chain`:

```python
from proto_language import StructureBasedConstraintConfig, structure_distogram_cce_constraint, structure_plddt_constraint
from proto_language.constraint.protein_structure.structure_constraint_config import AF2ReferenceStructureConstraintConfig

fixbb = {"structure_tool": "alphafold2_fixbb",
         "alphafold2_fixbb_config": {"reference_pdb": "backbone.pdb", "reference_chain": "A"}}
constraints = [
    Constraint(inputs=[segment], function=structure_distogram_cce_constraint,
               function_config=AF2ReferenceStructureConstraintConfig(**fixbb), weight=1.0),
    Constraint(inputs=[segment], function=structure_plddt_constraint,
               function_config=StructureBasedConstraintConfig(**fixbb), weight=0.1),
]
```

Which constraint accepts which backend is its config's `structure_tool` Literal: contact and helix take all three AF2 backends; radius of gyration, termini distance and beta strand take binder and hallucination; distogram CCE takes binder and fixbb; pTM is forward-only on the design backends.

Fixbb as a gradient objective is experimental: from a random start it settles in local minima far from the native (random-level sequence recovery in testing). For a sequence on a known backbone, use the ProteinMPNN or LigandMPNN generators, and use fixbb's distogram CCE as a forward score of how well a sequence folds into the reference.
