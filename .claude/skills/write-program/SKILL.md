---
name: write-program
description: >
  Composes proto-language optimization programs in Python. Covers Segments,
  Constructs, Generators, Constraints, Optimizers, and Programs for designing
  biological sequences. Use when writing programs, composing optimization
  pipelines, designing DNA/protein/RNA sequences, or setting up multi-stage
  optimization with constraints like GC content, structure prediction, or
  protein quality.
allowed-tools:
  - Read
  - Write
  - Bash
  - Glob
  - Grep
---

# write-program skill

## Before You Start

1. **Browse example programs** in `examples/scripts/` (DNA, RNA, protein, multi-chain designs) to match the user's design goal, and read the example closest to it before writing a new program.
2. **Discover available components** using the registry API (see Component Discovery below) to find constraints, generators, and optimizers and inspect their config schemas.

## Program Structure (6 Steps)

Every program follows this exact flow:

```
1. Segments     ->  Define design regions (fixed or variable)
2. Constructs   ->  Combine segments into complete designs
3. Generators   ->  Create + assign to segments
4. Constraints  ->  Define scoring functions on segments
5. Optimizers   ->  Wire constructs + generators + constraints
6. Program      ->  Run sequential optimizer stages
```

## Complete Template

```python
from proto_language.core import (
    Constraint,
    Construct,
    Program,
    Segment,
    Sequence,
)
from proto_language.constraint import gc_content_constraint
from proto_language.generator import (
    MaskingStrategy,
    RandomNucleotideGenerator,
    RandomNucleotideGeneratorConfig,
)
from proto_language.optimizer import MCMCOptimizer, MCMCOptimizerConfig


# === Step 1: Segments ===
# Variable region (generator will fill)
variable = Segment(length=100, sequence_type="dna")

# Fixed region (no generator needed)
# flank = Segment(sequence="ATCGATCG", sequence_type="dna")

# === Step 2: Constructs ===
construct = Construct([variable])

# === Step 3: Generators ===
gen = RandomNucleotideGenerator(
    RandomNucleotideGeneratorConfig(masking_strategy=MaskingStrategy(num_mutations=1))
)
gen.assign(variable)  # MUST assign to target segment

# === Step 4: Constraints ===
gc = Constraint(
    inputs=[variable],
    function=gc_content_constraint,
    function_config={"min_gc": 40, "max_gc": 60},  # Dict or config object
)

# === Step 5: Optimizer ===
optimizer = MCMCOptimizer(
    constructs=[construct],
    generators=[gen],
    constraints=[gc],
    config=MCMCOptimizerConfig(
        num_results=1,
        num_steps=100,
    ),
)

# === Step 6: Program ===
# num_results sets the default number of output sequences for all optimizers.
# Individual optimizers can override via their config's num_results field.
program = Program(optimizers=[optimizer], num_results=1)
program.run()

# === Results ===
for seq in construct.joined_sequences:
    print(seq.sequence)
```

## Key Rules

### Construct Identity
All optimizers in a multi-stage program MUST share the **same construct objects by identity** (not copies). This is how state flows between stages.

### Generator-Segment Assignment
Every variable segment needs exactly one generator per optimizer stage. Call `gen.assign(segment)` before creating the optimizer.

### Fresh Generators/Constraints Per Stage
Generators and constraints **cannot be reused** across optimizer stages. Create new instances for each stage.

### Constraint Config
`function_config` accepts either a dict or a Pydantic config object:
```python
# Dict (auto-parsed by Constraint)
Constraint(function_config={"min_gc": 40, "max_gc": 60}, ...)

# Config object (explicit)
from proto_language.constraint.sequence_composition.gc_content_constraint import GCContentConfig
Constraint(function_config=GCContentConfig(min_gc=40, max_gc=60), ...)
```

### Filter vs Scoring Constraints
```python
# Scoring constraint (default) — contributes to energy score
Constraint(inputs=[seg], function=fn, function_config=cfg)

# Weighted scoring — multiplies score by weight
Constraint(inputs=[seg], function=fn, function_config=cfg, weight=2.0)

# Filter constraint — binary pass/fail gate
Constraint(inputs=[seg], function=fn, function_config=cfg, threshold=0.1)
```

## Discovering Available Components

Do NOT rely on hardcoded lists — always discover dynamically via the registry APIs:

```python
from proto_language.constraint import ConstraintRegistry
from proto_language.generator import GeneratorRegistry
from proto_language.optimizer import OptimizerRegistry

ConstraintRegistry.list_all()      # every registered constraint spec
GeneratorRegistry.list_all()       # every registered generator spec
OptimizerRegistry.list_all()       # every registered optimizer spec
```

From the shell, `proto-language search "<what you need>"` ranks components across all three registries, and `proto-language <kind> docs|schema|compatible <key>` shows one component's docs, config schema and compatible partners.

For a component's config schema, read its source file:
- Constraints: `proto_language/constraint/{category}/{name}_constraint.py`
- Generators: `proto_language/generator/{name}_generator.py`
- Optimizers: `proto_language/optimizer/{name}_optimizer.py`

Constraints are grouped by category as subdirectories under `proto_language/constraint/`. To find gradient-capable (dual-mode) constraints, filter the registry on `spec.mode == "dual"` or grep for `backward=` under `proto_language/constraint/`. See PATTERNS.md for the gradient-based optimization worked example.

## Common Patterns

For detailed examples of common patterns, use the `Read` tool to load:
- **Patterns reference**: `.claude/skills/write-program/PATTERNS.md`

Covers: multi-stage (Rejection Sampling -> MCMC), backbones then inverse folding (`structure_source="proposal_structure"`), program-level num_results, stage candidate promotion, checkpoints/deadline/plateau stop, multi-segment (fixed flanks + variable region), multi-constraint protein design, gradient-based optimization (GradientOptimizer), incremental execution, custom logging, export results, and accessing results.

## JSON Programs

A program can also be written as JSON in the `constructs` / `optimization_stages` format (`examples/jsons/`): each component by registry key with its config, segments referenced by id. `proto-language program validate <file>` builds it without running (catches unknown keys, bad configs, dangling segment ids); `proto-language program run <file> --out <dir>` runs and exports it; `parse_program` / `serialize_program` in `proto_language/utils/program_json.py` convert in Python. Every export writes the program it ran as `program.json` in this format. See `notes/filesystem.md` (Program Definition).

## Validation Checklist

Copy this and check off as you go:

- [ ] All variable segments have a generator assigned (`gen.assign(segment)`)
- [ ] Multi-stage programs share the same construct objects by identity
- [ ] Fresh generators and constraints created for each optimizer stage
- [ ] Constraint configs use valid parameters (check source for `ConfigField` options)
- [ ] Program `num_results` set or each optimizer config has `num_results`
- [ ] Program runs without error: `python3 my_program.py`
- [ ] Results accessible via `construct.joined_sequences`

If any check fails, fix before proceeding.
