"""Top-level orchestrator that runs Optimizer stages over shared Constructs.

A ``Program`` owns the design's ``Construct`` objects and composes one or more
``Optimizer`` stages that run sequentially. ``run()`` walks the stages in order; each
stage drives the propose-score-refine loop (the optimizer asks its ``Generator`` for
proposal ``Sequence`` s, every ``Constraint`` scores them, and survivors become the
``Segment`` 's result ``Sequence`` s). Because all optimizers share the same construct
objects by identity, each stage's results flow into the next without manual handoff.
A program-level ``seed`` owns run determinism and ``num_results`` flows down to any
optimizer that does not set its own. After the run, ``constructs`` hold the final
sequences, ``energy_scores`` reports the final-stage energies (lower is better), and
``export()`` / ``to_dataframe()`` / ``to_fasta()`` emit results. ``run(checkpoint_dir=...)``
writes a JSON checkpoint after each stage, and every ``checkpoint_interval`` iterations within
a stage that sets one, so ``run(resume=True)`` continues from the latest; ``deadline`` stops
stages cooperatively. ``export()`` also writes the code and tool versions behind the run
(``run_info.json``).

Examples:
    Build a single-stage program and inspect its final joined sequence:
    >>> from proto_language.constraint import gc_content_constraint
    >>> from proto_language.core import Constraint, Construct, Program, Segment
    >>> from proto_language.generator import (
    ...     RandomNucleotideGenerator,
    ...     RandomNucleotideGeneratorConfig,
    ... )
    >>> from proto_language.optimizer import MCMCOptimizer, MCMCOptimizerConfig
    >>> seg = Segment(length=20, sequence_type="dna")
    >>> construct = Construct([seg])
    >>> gen = RandomNucleotideGenerator(RandomNucleotideGeneratorConfig())
    >>> gen.assign(seg)
    >>> gc = Constraint(
    ...     inputs=[seg],
    ...     function=gc_content_constraint,
    ...     function_config={"min_gc": 80, "max_gc": 90},
    ... )
    >>> optimizer = MCMCOptimizer(
    ...     constructs=[construct],
    ...     generators=[gen],
    ...     constraints=[gc],
    ...     config=MCMCOptimizerConfig(num_results=1, proposals_per_result=20, num_steps=10),
    ... )
    >>> program = Program(optimizers=[optimizer], num_results=1)
    >>> program.run()
    >>> program.constructs[0].joined_sequences[0]  # the optimized DNA Sequence

    Write a results folder (tables + FASTA + assets/) to disk:
    >>> program.export(path="run_out")  # PosixPath('run_out')
"""

import functools
import json
import logging
import math
import os
import re
import time
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from proto_tools.tools.tool_registry import ToolRegistry
from proto_tools.utils.tool_pool import ToolPool
from pydantic import BaseModel

from proto_language.core.constraint import Constraint
from proto_language.core.generator import Generator, GeneratorInputType
from proto_language.core.optimizer import Optimizer, derive_seeds
from proto_language.utils.base import BaseConfig, ConfigField
from proto_language.utils.io import (
    build_results,
    flatten_table,
    to_fasta,
    write_results_folder,
)
from proto_language.utils.run_info import StageTools, collect_run_info, declared_stage_tools
from proto_language.utils.run_info import code_version as _code_version
from proto_language.utils.serialization import make_json_safe

logger = logging.getLogger(__name__)

# stage_<n>.json: stage n completed. stage_<n>_iter_<k>.json: stage n checkpointed after iteration k.
_CHECKPOINT_NAME = re.compile(r"stage_(\d+)(?:_iter_(\d+))?\.json")
# Stage config fields left out of the resume fingerprint: where tools run, logging, a tool's
# failure limit, and how often a stage checkpoints may differ between runs of the same program
# without changing its results, and component seeds are written from the program seed (compared
# on its own) when each stage runs.
_FINGERPRINT_EXCLUDED_FIELDS = frozenset(
    {"device", "verbose", "prediction_timeout", "checkpoint_interval", "seed", "seeds"}
)


class StagePromotionConfig(BaseConfig):
    """Pruning applied to the candidate pool handed from one stage to the next.

    Candidates are ranked by the finished stage's energy (lower is better); the best
    ``max_candidates`` are kept, greedily skipping any within ``min_hamming`` of an
    already-kept candidate. The next optimizer re-expands the promoted pool to its
    ``num_results`` by cycling copies, so pruning concentrates rather than shrinks it.

    Attributes:
        max_candidates (int | None): Keep at most this many top candidates (None = no cap).
        min_hamming (float): Minimum normalized Hamming distance between kept candidates, over the
            segments that differ across candidates (fixed flanks are ignored).

    Examples:
        Keep the best 32 candidates, skipping near-duplicates:
        >>> StagePromotionConfig(max_candidates=32, min_hamming=0.05)
    """

    max_candidates: int | None = ConfigField(
        default=None, title="Max Candidates", description="Keep at most this many top candidates (None = no cap).", ge=1
    )
    min_hamming: float = ConfigField(
        default=0.0,
        title="Min Hamming",
        description="Min normalized Hamming distance between kept candidates, over segments that vary.",
        ge=0,
        le=1,
    )


def _checkpoint_files(checkpoint_dir: Path) -> dict[tuple[int, int], Path]:
    """Map each checkpoint file in ``checkpoint_dir`` to its progress key, ignoring other names.

    The key is ``(stage to run next, its completed iterations)``: ``stage_<n>.json`` is
    ``(n + 1, 0)`` and ``stage_<n>_iter_<k>.json`` is ``(n, k)``, so the newest checkpoint has
    the largest key.
    """
    files = {}
    for path in checkpoint_dir.glob("stage_*.json"):
        match = _CHECKPOINT_NAME.fullmatch(path.name)
        if match is not None:
            stage, iteration = match.groups()
            key = (int(stage) + 1, 0) if iteration is None else (int(stage), int(iteration))
            files[key] = path
    return files


def _without_excluded_fields(value: Any) -> Any:
    """Drop ``_FINGERPRINT_EXCLUDED_FIELDS`` keys from nested JSON-safe data."""
    if isinstance(value, dict):
        return {k: _without_excluded_fields(v) for k, v in value.items() if k not in _FINGERPRINT_EXCLUDED_FIELDS}
    if isinstance(value, list):
        return [_without_excluded_fields(v) for v in value]
    return value


def _code_changes(saved: dict[str, Any], current: dict[str, dict[str, str]]) -> list[str]:
    """Describe, per package, the source files added, removed, or edited since ``saved``."""
    changes = []
    for package, files in current.items():
        old = saved.get(package)
        if not isinstance(old, dict):
            continue
        changed = sorted(path for path in files.keys() | old.keys() if files.get(path) != old.get(path))
        if changed:
            shown = ", ".join(changed[:5]) + (", ..." if len(changed) > 5 else "")
            changes.append(f"{len(changed)} {package} file(s) differ: {shown}")
    return changes


def _settings(config: Any) -> Any:
    """A config's non-default fields, so adding a defaulted field does not change old fingerprints."""
    if isinstance(config, BaseModel):
        return config.model_dump(mode="json", exclude_defaults=True)
    return config


def _fingerprint_differences(saved: Any, current: Any, path: str = "fingerprint") -> list[str]:
    """List the paths where two JSON fingerprints differ, with both values."""
    if isinstance(saved, dict) and isinstance(current, dict):
        keys = [*saved, *(k for k in current if k not in saved)]
        return [
            diff
            for key in keys
            for diff in _fingerprint_differences(
                saved.get(key, "<missing>"), current.get(key, "<missing>"), f"{path}.{key}"
            )
        ]
    if isinstance(saved, list) and isinstance(current, list) and len(saved) == len(current):
        return [
            diff
            for i, pair in enumerate(zip(saved, current, strict=True))
            for diff in _fingerprint_differences(*pair, f"{path}[{i}]")
        ]
    if saved == current:
        return []
    return [f"{path}: checkpoint={repr(saved)[:80]}, program={repr(current)[:80]}"]


def _normalized_hamming(a: tuple[str, ...], b: tuple[str, ...]) -> float:
    """Mismatch fraction over the segments' longer lengths; length differences count as mismatches."""
    n = sum(max(len(x), len(y)) for x, y in zip(a, b, strict=True))
    mismatches = sum(
        sum(p != q for p, q in zip(x, y, strict=False)) + abs(len(x) - len(y)) for x, y in zip(a, b, strict=True)
    )
    return mismatches / n if n else 0.0


def _select_promoted(keys: list[tuple[str, ...]], energies: list[float], config: StagePromotionConfig) -> list[int]:
    """Return pool indices to promote, in energy order.

    Args:
        keys (list[tuple[str, ...]]): Per-candidate ``Optimizer._varying_keys`` key used for Hamming comparisons.
        energies (list[float]): Per-candidate stage energies (lower is better).
        config (StagePromotionConfig): Promotion settings.

    Returns:
        list[int]: Kept indices, best first.
    """
    pool = len(keys)
    target = pool if config.max_candidates is None else min(config.max_candidates, pool)
    order = sorted(range(pool), key=lambda i: energies[i] if math.isfinite(energies[i]) else math.inf)
    kept: list[int] = []
    for i in order:
        if len(kept) == target:
            break
        if all(_normalized_hamming(keys[i], keys[j]) >= config.min_hamming for j in kept):
            kept.append(i)
    return kept


class Program:
    """Programs represent user-defined biological designs.

    This class supports sequential execution of multiple optimizers, where each
    optimizer builds on the results of the previous one. All optimizers must
    share the same construct objects to ensure state persistence.

    Optimizer Handoff Contract:
        When running multiple optimizers sequentially, the Program ensures proper
        state transfer between stages:

        **After each optimizer completes:**

        Optimizers are responsible for their own sorting. Rejection Sampling keeps
        ``result_sequences`` sorted by energy throughout its run. Other
        optimizers' natural ordering is preserved as-is.

        **Before the next optimizer runs:**

        1. ``_initialize_sequence_pools()`` reads from ``result_sequences``
           (or ``original_sequence`` if first optimizer)
        2. Both ``result_sequences`` and ``proposal_sequences`` are initialized by
           cycling through source to preserve diversity when pool sizes differ
           (e.g., source=[A,B,C], num_results=5 -> [A,B,C,A,B])

        **Optimizer-specific behavior:**

        - **Rejection Sampling**: Clears ``result_sequences`` and repopulates dynamically
          during run (always sorted by energy)
        - **MCMC**: Uses ``result_sequences`` as parallel trajectories, overwrites
          ``proposal_sequences`` each step via ``_populate_proposal_sequences()``
        - **CyclingOptimizer**: Works directly on ``proposal_sequences``
        - **BeamSearch**: Ignores previous state entirely, starts fresh from configured prompt

    Examples:
        Sequential optimization with Rejection Sampling followed by MCMC:
        >>> from proto_language.optimizer import (
        ...     RejectionSamplingOptimizer,
        ...     RejectionSamplingOptimizerConfig,
        ...     MCMCOptimizer,
        ...     MCMCOptimizerConfig,
        ... )
        >>>
        >>> # First optimizer: broad exploration with Rejection Sampling
        >>> optimizer_1 = RejectionSamplingOptimizer(
        ...     constructs=[construct],
        ...     generators=[broad_mutation_gen],
        ...     constraints=[gc_constraint_1],
        ...     config=RejectionSamplingOptimizerConfig(num_samples=100, num_results=3),
        ... )
        >>>
        >>> # Second optimizer: fine-tuning with MCMC
        >>> optimizer_2 = MCMCOptimizer(
        ...     constructs=[construct],
        ...     generators=[fine_mutation_gen],
        ...     constraints=[gc_constraint_2],
        ...     config=MCMCOptimizerConfig(num_steps=100),
        ... )
        >>>
        >>> # Create program with sequential optimizers
        >>> program = Program(optimizers=[optimizer_1, optimizer_2], num_results=3)
        >>> program.run()
        >>>
        >>> # Access results from final optimizer
        >>> final_sequences = program.constructs[0].joined_sequences
        >>> final_energies = program.energy_scores
        >>>
        >>> # Access history from each optimizer
        >>> rs_history = program.optimizers[0].history
        >>> mcmc_history = program.optimizers[1].history

        Checkpoint each stage and resume after an interruption (same seed):
        >>> program.run(checkpoint_dir="ckpt", deadline=time.time() + 3600)
        >>> program.run(checkpoint_dir="ckpt", resume=True)  # skips completed stages
        >>> optimizer_2.config.checkpoint_interval = 10  # also checkpoint MCMC every 10 steps
    """

    def __init__(
        self,
        optimizers: list[Optimizer],
        num_results: int,
        verbose: bool = False,
        compute: ToolPool | None = None,
        seed: int | None = None,
        promotion: StagePromotionConfig | None = None,
    ) -> None:
        """Initialize a Program with a list of optimizers to run sequentially.

        Args:
            optimizers (list[Optimizer]): List of Optimizer objects to run in sequence. Each optimizer
                       builds on the results of the previous one. All optimizers must
                       share the same construct objects (by identity).
            num_results (int): Number of result sequences to produce by default. Flows down to any
                optimizer whose config field is not set. Optimizer-level config
                always takes priority.
            verbose (bool): If True, print detailed energy score calculations for each constraint
                     for all optimizers.
            compute (ToolPool | None): Context manager for tool execution. If None, resolved
                when the run starts: nullcontext when tool calls are routed to Modal, else
                ToolPool() (symmetric across GPU and CPU-only hosts).
            seed (int | None): Random seed for fully reproducible optimization. When set,
                derives unique optimizer config seeds, overriding optimizer-level
                seeds. The same seed and inputs give the same output up to GPU numerical
                noise and how batches are split across devices (``notes/seeding.md``).
            promotion (StagePromotionConfig | None): Prune each stage's result pool
                before handing it to the next stage, which re-expands it to its
                num_results by cycling copies. None (default) hands off the full pool.

        Raises:
            ValueError: If optimizers list is empty or if optimizers don't share
                       the same construct objects.
        """
        if not optimizers:
            raise ValueError(
                "Program requires at least one Optimizer (got empty list); pass optimizers=[opt1, opt2, ...] to chain stages"
            )

        self.compute = compute

        if seed is not None and seed < 0:
            raise ValueError(f"seed must be non-negative, got {seed}")

        self.optimizers = optimizers
        self.num_results = num_results
        self.promotion = promotion

        # Flow num_results to optimizers that don't have it set. Optimizers can optionally override
        for opt in self.optimizers:
            if opt.num_results is None:
                opt._resolve_num_results(self.num_results)
            elif opt.num_results != self.num_results:
                logger.warning(
                    f"{opt.__class__.__name__} num_results={opt.num_results} Overrides program num_results={self.num_results}"
                )

        # Flow seed to optimizers: program seed overrides optimizer-level seeds
        self.seed = seed
        if self.seed is not None:
            for opt, derived in zip(self.optimizers, derive_seeds(self.seed, len(self.optimizers)), strict=True):
                if opt.seed is not None:
                    logger.warning(f"{opt.__class__.__name__} seed={opt.seed} overridden by program seed={self.seed}")
                opt.seed = derived

        # If top level verbosity is true, force verbosity in all optimizers.
        self.verbose = verbose
        if self.verbose:
            for optimizer in self.optimizers:
                optimizer.verbose = self.verbose

        # Extract constructs from first optimizer
        self.constructs = optimizers[0].constructs

        # Auto-label constructs and tag segments with their construct label for metadata tracking
        for i, construct in enumerate(self.constructs):
            if construct.label is None:
                construct.label = f"construct_{i}"
            for segment in construct.segments:
                segment.construct_label = construct.label

        self.current_stage = 0
        self._stage_results: list[dict[str, Any]] = []
        # Tools each stage called (ToolRegistry.record_calls), by stage index. A completed stage without an
        # entry (restored from a checkpoint written before calls were recorded) falls back to declared tools.
        self._stage_tool_calls: dict[int, dict[str, str | None]] = {}
        self._validate_program()
        logger.debug(f"Program initialized: optimizers={len(self.optimizers)}, constructs={len(self.constructs)}")

    @property
    def energy_scores(self) -> list[float]:
        """Get energy scores from the final optimizer.

        Returns:
            list[float]: List of energy scores where lower values indicate better solutions.

        Raises:
            RuntimeError: If run() hasn't been called yet.
        """
        if not hasattr(self.optimizers[-1], "energy_scores"):
            raise RuntimeError("Optimization not complete. Call run() first.")
        return self.optimizers[-1].energy_scores

    def _validate_program(self) -> None:
        """Validate program configuration before execution.

        Checks:
            1. Resolved num_results: All optimizers must have num_results set.
            2. Construct identity: All optimizers must share the same construct objects
               (by identity, not equality) to ensure state persists across stages.
            3. Unique labels: Construct labels must be unique for unambiguous referencing.
            4. Segment population: Every segment must have either an input sequence or
               a generator assigned in at least one optimizer.
            5. Segment uniqueness: Segments cannot be reused across constructs.
            6. Instance isolation: Generators and constraints cannot be reused across
               optimizers to prevent shared mutable state bugs.

        Raises:
            ValueError: If any validation check fails.
        """
        # 1. Validate all optimizers have resolved num_results.
        for i, opt in enumerate(self.optimizers):
            if opt.num_results is None:
                raise ValueError(
                    f"Optimizer {i} ({opt.__class__.__name__}) has no num_results. Set it via the optimizer's config or pass num_results to Program()."
                )

        reference_constructs = self.optimizers[0].constructs

        # 2. Validate construct identity: all optimizers must share the same construct
        # objects so each stage's results propagate to the next.
        for i, optimizer in enumerate(self.optimizers[1:], start=1):
            if len(optimizer.constructs) != len(reference_constructs):
                raise ValueError(
                    f"Optimizer {i} has {len(optimizer.constructs)} constructs, "
                    f"but optimizer 0 has {len(reference_constructs)}. "
                    "All optimizers must share the same construct objects."
                )
            for j, (construct, ref_construct) in enumerate(
                zip(optimizer.constructs, reference_constructs, strict=False)
            ):
                if construct is not ref_construct:
                    raise ValueError(
                        f"Optimizer {i} construct {j} is not the same object as "
                        f"optimizer 0 construct {j}. All optimizers must share the "
                        "same construct objects (by identity) for state persistence."
                    )

        # 3. Validate unique construct labels
        construct_labels = [c.label for c in self.constructs]
        if len(construct_labels) != len(set(construct_labels)):
            duplicates = [label for label in construct_labels if construct_labels.count(label) > 1]
            raise ValueError(f"Construct labels must be unique. Duplicates: {set(duplicates)}")

        # 4. Validate no segment reuse across constructs
        seen_segments: dict[int, str] = {}
        for construct in self.constructs:
            for segment in construct.segments:
                prev_construct = seen_segments.get(id(segment))
                if prev_construct is not None:
                    raise ValueError(
                        f"Segment '{segment.label}' is used in multiple constructs: "
                        f"'{prev_construct}' and '{construct.label}'. "
                        "Each segment instance can only belong to one construct."
                    )
                seen_segments[id(segment)] = construct.label or "unlabeled"

        # 5. Validate all segments will be populated
        # A segment must have either an input sequence or a generator in some optimizer.
        generator_segments = {
            segment for opt in self.optimizers for gen in opt.generators if gen.is_assigned for segment in gen.segments
        }
        for construct in self.constructs:
            for segment in construct.segments:
                if segment not in generator_segments and not segment.populated_sequences:
                    raise ValueError(
                        f"Segment '{segment.label or 'unlabeled'}' is never populated. "
                        "It has no input sequence and no generator assigned in any optimizer."
                    )

        # 6. Validate no generator/constraint reuse across optimizers
        # Each optimizer needs its own instances to avoid shared mutable state issues.
        if len(self.optimizers) > 1:
            seen_generators: dict[int, int] = {}
            seen_constraints: dict[int, int] = {}

            for opt_idx, optimizer in enumerate(self.optimizers):
                for gen in optimizer.generators:
                    prev_idx = seen_generators.get(id(gen))
                    if prev_idx is not None:
                        raise ValueError(
                            f"Generator '{gen.__class__.__name__}' reused across optimizer {prev_idx} and {opt_idx}. Each generator instance can only be used once."
                        )
                    seen_generators[id(gen)] = opt_idx

                for con in optimizer.constraints:
                    prev_idx = seen_constraints.get(id(con))
                    if prev_idx is not None:
                        raise ValueError(
                            f"Constraint '{con.label}' reused across optimizer {prev_idx} and {opt_idx}. Each constraint instance can only be used once."
                        )
                    seen_constraints[id(con)] = opt_idx

        # 7. Validate each generator's input_type contract is satisfiable in stage order.
        self._validate_generator_inputs()

    @staticmethod
    def _check_logits_handoff(stage_idx: int, optimizer: Optimizer, logits_segments: set[int]) -> None:
        """Raise if a logits-reading generator has none to read; update ``logits_segments`` for later stages.

        A generator reads logits iff it keeps them (``_preserve_logits_after_sample()``).

        Args:
            stage_idx (int): Index of the stage being checked.
            optimizer (Optimizer): The stage's optimizer.
            logits_segments (set[int]): Ids of segments carrying logits into this stage; updated in place.

        Raises:
            ValueError: If a generator that reads logits has none on its segment, or another generator on
                that segment in the same stage clears them.
        """
        by_segment: dict[int, list[Generator]] = {}
        for generator in optimizer.generators:
            if generator.is_assigned:
                for segment in generator.segments:
                    by_segment.setdefault(id(segment), []).append(generator)
        for generator in optimizer.generators:
            if not (generator.is_assigned and generator._preserve_logits_after_sample()):
                continue
            primary = generator.segments[0]
            name, label = generator.__class__.__name__, primary.label or "unlabeled"
            if id(primary) not in logits_segments:
                raise ValueError(
                    f"Stage {stage_idx} generator {name} reads logits, but segment {label!r} has none at this "
                    f"stage. Give it logits (e.g. a GradientOptimizer stage before it, or starting logits), or "
                    f"use a generator that reads only the sequence."
                )
            clearers = [g.__class__.__name__ for g in by_segment[id(primary)] if not g._preserve_logits_after_sample()]
            if clearers:
                raise ValueError(
                    f"Stage {stage_idx} generator {name} reads logits on segment {label!r}, but {clearers} in the "
                    f"same stage clear them when they mutate it."
                )
        for segment_id, generators in by_segment.items():
            if not all(g._preserve_logits_after_sample() for g in generators):
                logits_segments.discard(segment_id)

    def _validate_generator_inputs(self) -> None:
        """Walk optimizer stages in order; raise if any generator's declared input is unavailable at runtime.

        Per-``input_type`` checks:
            - ``STARTING_SEQUENCE``: target segment must already be populated (initial input or prior-stage output),
              unless the generator declares it can initialize a length-only target.
            - ``PROMPT``: ``generator.config.prompts`` must be non-empty, unless the stage supplies prompts at
              runtime (``CyclingOptimizer`` via pipeline/conditioning_fn; ``BeamSearchOptimizer`` via ``config.prompt``).
            - ``STRUCTURE``: ``generator.config.structure_inputs`` must be non-empty, or the stage must be a
              ``CyclingOptimizer`` (named pipeline or conditioning_fn supplies structures). With
              ``structure_source="proposal_structure"`` the stage must not be cycling, and the target segment
              must be able to carry structures: its starting sequences have one, the last earlier generator on
              it keeps structures (``_preserve_structure_after_sample()``, e.g. a backbone generator), or an
              earlier constraint on it can attach one (a registered constraint that calls a
              ``structure_prediction`` tool or is registered with ``attaches_structures=True``, or any
              unregistered constraint). A missing structure still raises at sample time.
            - Logits: a generator that reads ``proposal.logits`` needs them on its segment: from the segment's
              starting sequences, a stage whose ``_seeded_logits_segments()`` includes it (e.g. ``GradientOptimizer``
              seeds its target), or earlier stages whose generators all keep logits. No other generator on that segment in the same stage may clear them.

        Raises:
            ValueError: If any generator's declared ``input_type`` is not satisfied at its stage.
        """
        from proto_language.optimizer.beam_search_optimizer import BeamSearchOptimizer
        from proto_language.optimizer.cycling_optimizer import CyclingOptimizer

        # Segments with a usable starting sequence going into each stage; grows as stages write to them.
        populated_segments: set[int] = {
            id(segment)
            for construct in self.constructs
            for segment in construct.segments
            if segment.populated_sequences
        }
        # Segments that may carry structures going into each stage: attached to their starting sequences, kept by
        # the last generator on them, or attached by a structure-predicting constraint.
        structure_segments: set[int] = {
            id(segment)
            for construct in self.constructs
            for segment in construct.segments
            if any(
                seq.structure is not None
                for seq in [segment.original_sequence, *segment.result_sequences, *segment.proposal_sequences]
            )
        }
        # Segments whose proposals carry logits going into each stage.
        logits_segments: set[int] = {
            id(segment)
            for construct in self.constructs
            for segment in construct.segments
            if any(seq.logits is not None for seq in [segment.original_sequence, *segment.proposal_sequences])
        }

        for stage_idx, optimizer in enumerate(self.optimizers):
            logits_segments.update(id(segment) for segment in optimizer._seeded_logits_segments())
            self._check_logits_handoff(stage_idx, optimizer, logits_segments)
            # Cycling/BeamSearch supply input dynamically; skip the config-source check for those input_types.
            under_cycling = isinstance(optimizer, CyclingOptimizer)
            supplies_prompts = under_cycling or isinstance(optimizer, BeamSearchOptimizer)

            for generator in optimizer.generators:
                if not generator.is_assigned:
                    continue

                kind = generator.input_type
                target_segments = list(generator.segments)
                config = getattr(generator, "config", None)

                # (1) PROMPT: autoregressive generators need non-empty config.prompts (unless stage-supplied).
                if kind == GeneratorInputType.PROMPT and not supplies_prompts:
                    prompts = getattr(config, "prompts", None)
                    if not prompts:
                        raise ValueError(
                            f"Stage {stage_idx} autoregressive generator {generator.__class__.__name__} "
                            f"requires non-empty prompts on its config (got {prompts!r})."
                        )

                # Only the primary is consumed by ``_sample()``; tied segments are mirrored from it.
                primary = target_segments[0]
                primary_label = primary.label or "unlabeled"

                # (2) STRUCTURE: inverse-folding generators need config.structure_inputs (unless under Cycling),
                # or, with structure_source="proposal_structure", structures attached to the segment's proposals.
                proposal_structures = getattr(config, "structure_source", None) == "proposal_structure"
                if kind == GeneratorInputType.STRUCTURE and proposal_structures:
                    if under_cycling:
                        raise ValueError(
                            f"Stage {stage_idx} inverse folding generator {generator.__class__.__name__} has "
                            f"structure_source='proposal_structure', but a CyclingOptimizer passes its own structure "
                            f"inputs; use structure_source='configured_structure_inputs' under cycling."
                        )
                    if id(primary) not in structure_segments:
                        raise ValueError(
                            f"Stage {stage_idx} inverse folding generator {generator.__class__.__name__} has "
                            f"structure_source='proposal_structure', but segment {primary_label!r} has no structure "
                            f"at this stage. Place an earlier stage that attaches structures to it (e.g. a backbone "
                            f"generator such as rfdiffusion-mpnn-binder), or configure structure_inputs."
                        )
                elif kind == GeneratorInputType.STRUCTURE and not under_cycling:
                    structure_inputs = getattr(config, "structure_inputs", None)
                    if not structure_inputs:
                        raise ValueError(
                            f"Stage {stage_idx} inverse folding generator {generator.__class__.__name__} "
                            f"requires structure_inputs on its config, or wrap the stage in a CyclingOptimizer "
                            f"(or, if it generates its own structures rather than consuming them, it should not "
                            f"declare input_type=STRUCTURE)."
                        )

                # (3) STARTING_SEQUENCE: mutation generators need a sequence to mutate on the primary segment.
                if (
                    kind == GeneratorInputType.STARTING_SEQUENCE
                    and id(primary) not in populated_segments
                    and not generator.allows_empty_starting_sequence
                ):
                    raise ValueError(
                        f"Stage {stage_idx} mutation generator {generator.__class__.__name__} "
                        f"targets segment {primary_label!r} but no starting sequence is available. "
                        f"Set segment.input_sequence, or place a prior optimizer stage that writes to it."
                    )

                # (4) Mark target segments as populated so downstream STARTING_SEQUENCE checks see them. sample()
                # clears proposal structures unless the generator keeps them, as it does logits.
                for target in target_segments:
                    populated_segments.add(id(target))
                    if generator._preserve_structure_after_sample():
                        structure_segments.add(id(target))
                    else:
                        structure_segments.discard(id(target))

            # Constraints run after this stage's generators and may attach predicted structures to their inputs.
            structure_segments.update(
                id(segment)
                for constraint in optimizer.constraints
                if self._may_attach_structures(constraint)
                for segment in constraint.inputs
            )

    @staticmethod
    def _may_attach_structures(constraint: Constraint) -> bool:
        """Whether ``constraint`` can attach predicted structures to its inputs' proposals.

        A registered constraint can when it calls a ``structure_prediction`` tool (its ``tools_called``)
        or is registered with ``attaches_structures=True`` (e.g. ``metal3d-probability``, which packs
        proposals onto a scaffold). An unregistered one may return structures from any function, so it
        is assumed to.

        Args:
            constraint (Constraint): A stage's constraint.

        Returns:
            bool: True if the constraint may attach structures.
        """
        from proto_language.constraint.constraint_registry import ConstraintRegistry

        key = ConstraintRegistry.find_key(constraint)
        if key is None:
            return True
        spec = ConstraintRegistry.get(key)
        return spec.attaches_structures or any(
            ToolRegistry.get(tool).category == "structure_prediction" for tool in spec.tools_called
        )

    def _log_stage_results(self, stage_index: int, results: list[dict[str, Any]]) -> None:
        """Log results for a completed optimization stage."""
        logger.debug(f"Final state for optimizer {stage_index + 1}:")
        for result in results:
            energy = result["energy_score"]
            energy_str = f"{energy:.4f}" if energy is not None else "None"
            logger.debug(f"  [{result['result_idx']}] energy={energy_str}")
            for construct in result["constructs"]:
                seqs = [seg["sequence"] for seg in construct["segments"]]
                logger.debug(f"    {construct['label']}: {' | '.join(seqs)}")

    def run(
        self,
        *,
        device: Literal["modal"] | None = None,
        checkpoint_dir: Path | str | None = None,
        resume: bool = False,
        deadline: float | None = None,
    ) -> None:
        """Execute the sequence optimization process for all optimizers sequentially.

        Each optimizer starts from the previous one's results, which it reads from the
        construct objects all stages share.

        Checkpoints are written after each completed stage and, for stages whose config sets
        ``checkpoint_interval``, every that many iterations within the stage. On resume an
        interrupted stage continues from its last mid-stage checkpoint, or reruns from its
        start without one; both replay the uninterrupted run's tool calls because seeds derive
        from the program seed and the checkpoint saves every seed stream's position. ``run``
        returns only when every stage has finished; otherwise it raises ``TimeoutError`` (see
        ``notes/error-handling.md``, Time Limits).

        Args:
            device (Literal["modal"] | None): Route GPU tool calls to Modal. Missing
                apps deploy when first called; CPU tools continue to run locally.
            checkpoint_dir (Path | str | None): Directory for the checkpoint, written atomically
                as ``stage_{i}.json`` after each completed stage and ``stage_{i}_iter_{k}.json``
                at a stage's ``checkpoint_interval`` (only the latest is kept). A fresh
                (non-resume) run warns that any checkpoint already there will be replaced when
                it writes its first one. None writes nothing.
            resume (bool): Continue from the latest checkpoint in ``checkpoint_dir`` (starts
                fresh if none exists).
            deadline (float | None): Absolute wall-clock deadline (``time.time()`` seconds)
                for the whole run, checked cooperatively. None runs every stage to the end.

        Raises:
            ValueError: If ``resume`` is set without ``checkpoint_dir``, a stage sets a
                ``checkpoint_interval`` it cannot honour, or the checkpoint was written by a
                different program (seed, ``num_results``, promotion, segments, or an
                optimizer, generator, or constraint config); the error names what differs.
            TimeoutError: If the deadline cuts a stage short (its state at the cut is not
                checkpointed; resume continues from its last mid-stage checkpoint, if any) or
                passes with stages left (after the checkpoint). Results so far stay on the
                program, e.g. ``export(stage=...)``.
        """
        if resume and checkpoint_dir is None:
            raise ValueError("resume=True requires checkpoint_dir")
        for opt in self.optimizers:
            opt._check_checkpoint_interval()  # The config field may have been assigned after construction
            opt._resume_state = None  # Only a checkpoint loaded by this run may arm a resume
        ckpt_dir = Path(checkpoint_dir) if checkpoint_dir is not None else None
        dispatch_context = self._dispatch_context(device)

        # Reset stage tracking for fresh run
        self.current_stage = 0
        self._stage_results = []
        self._stage_tool_calls = {}

        # Restore initial state on re-run (first optimizer captures pre-pipeline state)
        if self.optimizers[0]._initial_state is not None:
            self.optimizers[0]._restore_initial_state()
            # Clear stale initial states from subsequent optimizers so they
            # recapture fresh state from this run (not stale first-run state).
            for opt in self.optimizers[1:]:
                opt._initial_state = None

        if ckpt_dir is not None and self.seed is None:
            logger.warning("checkpoint_dir is set but seed is None; a resumed run will not match an uninterrupted one")
        # Taken before any stage runs: some optimizers adjust their own config while running.
        fingerprint = self._checkpoint_fingerprint() if ckpt_dir is not None else {}
        code_version = _code_version() if ckpt_dir is not None else {}
        if resume:
            assert ckpt_dir is not None  # noqa: S101 -- mypy type narrowing
            self._load_checkpoint(ckpt_dir, fingerprint, code_version)
        elif ckpt_dir is not None:
            # A fresh run owns the directory, but its first checkpoint replaces earlier runs' files only
            # once written, which leaves time to abort a run started without resume=True.
            existing = sorted(_checkpoint_files(ckpt_dir).values())
            if existing:
                names = ", ".join(path.name for path in existing)
                logger.warning(
                    f"Fresh run (resume=False): existing checkpoint(s) in {ckpt_dir} ({names}) "
                    "will be replaced when this run writes its first checkpoint"
                )

        seed_str = f", seed={self.seed}" if self.seed is not None else ""
        logger.info(f"Running program: {len(self.optimizers)} stage(s), num_results={self.num_results}{seed_str}")
        with dispatch_context, self._enter_compute(), self._log_duration("Program"):
            for optimizer_stage_idx in range(self.current_stage, len(self.optimizers)):
                optimizer = self.optimizers[optimizer_stage_idx]
                if ckpt_dir is not None and optimizer.config.checkpoint_interval is not None:
                    optimizer._checkpoint_hook = functools.partial(
                        self._write_mid_stage_checkpoint, ckpt_dir, optimizer_stage_idx, fingerprint, code_version
                    )
                try:
                    self.run_stage(optimizer_stage_idx, deadline=deadline)
                finally:
                    optimizer._checkpoint_hook = None
                stage_label = f"stage {optimizer_stage_idx + 1}/{len(self.optimizers)}"
                # The state at the cut is not checkpointed: resume continues from the stage's last
                # mid-stage checkpoint, or reruns the stage from its start.
                if optimizer._stop_reason == "deadline":
                    raise TimeoutError(self._deadline_cut_message(ckpt_dir, optimizer_stage_idx, stage_label))
                if ckpt_dir is not None:
                    self._write_checkpoint(ckpt_dir, optimizer_stage_idx, fingerprint, code_version)
                remaining = len(self.optimizers) - optimizer_stage_idx - 1
                if remaining and deadline is not None and time.time() >= deadline:
                    raise TimeoutError(f"Deadline reached after {stage_label}; {remaining} stage(s) not run")

    def _checkpoint_fingerprint(self) -> dict[str, Any]:
        """Return the program identity a checkpoint must match to be resumed.

        Covers everything that changes results: seed, ``num_results``, promotion,
        segments, and per stage the optimizer, generator, and constraint configs
        (minus ``_FINGERPRINT_EXCLUDED_FIELDS``, which running a stage may rewrite, so the
        same ``Program`` can resume after a ``TimeoutError``). Configs list only fields set
        away from their defaults, so a field added later with a default keeps earlier
        checkpoints resumable. Returned in the JSON form a checkpoint stores, so a saved and
        a fresh fingerprint compare equal.
        """
        stages = [
            {
                "optimizer": opt.__class__.__name__,
                "config": _settings(opt.config),
                "generators": [
                    {"generator": gen.__class__.__name__, "config": _settings(getattr(gen, "config", None))}
                    for gen in opt.generators
                ],
                "constraints": [
                    {
                        "label": con.label,
                        "function": getattr(con.function, "__name__", None),
                        "weight": con.weight,
                        "threshold": con.threshold,
                        "function_config": _settings(con.function_config),
                        "backward_config": _settings(con.backward_config),
                    }
                    for con in opt.constraints
                ],
            }
            for opt in self.optimizers
        ]
        fingerprint = {
            "seed": self.seed,
            "num_results": self.num_results,
            "promotion": _settings(self.promotion),
            "segments": [[seg.label, seg.sequence_length] for c in self.constructs for seg in c.segments],
            "stages": _without_excluded_fields(make_json_safe(stages)),
        }
        safe = make_json_safe(fingerprint)
        return dict(json.loads(json.dumps(safe, default=str)))

    def _collect_run_info(self, stage: int | None = None) -> dict[str, Any]:
        """Return the code and tool versions behind this program's run, for ``export``.

        Each completed stage up to ``stage`` (all of them when ``None``) contributes the tools it
        called, recorded by ``run_stage``. A stage without a record (restored from a checkpoint
        written before calls were recorded), or a program whose stages never ran through
        ``run``/``run_stage``, falls back to the ``tools_called`` its registered components declare,
        flagged ``recorded: false``. See ``proto_language.utils.run_info``.

        Args:
            stage (int | None): Last stage to include, as in ``export``.

        Returns:
            dict[str, Any]: ``collect_run_info`` output for the program's stages.
        """
        completed = len(self._stage_results) if stage is None else stage + 1
        if completed == 0:
            return collect_run_info([declared_stage_tools(self._declared_tools(opt)) for opt in self.optimizers])
        return collect_run_info(
            [
                StageTools(tools=calls, recorded=True)
                if (calls := self._stage_tool_calls.get(index)) is not None
                else declared_stage_tools(self._declared_tools(self.optimizers[index]))
                for index in range(completed)
            ]
        )

    @staticmethod
    def _declared_tools(optimizer: Optimizer) -> list[str]:
        """Return the ``tools_called`` of a stage's registered optimizer, generators, and constraints."""
        from proto_language.constraint.constraint_registry import ConstraintRegistry
        from proto_language.generator.generator_registry import GeneratorRegistry
        from proto_language.optimizer.optimizer_registry import OptimizerRegistry

        specs: list[Any] = []
        if (key := OptimizerRegistry.find_key(optimizer)) is not None:
            specs.append(OptimizerRegistry.get(key))
        specs += [GeneratorRegistry.get(k) for g in optimizer.generators if (k := GeneratorRegistry.find_key(g))]
        specs += [ConstraintRegistry.get(k) for c in optimizer.constraints if (k := ConstraintRegistry.find_key(c))]
        return [tool for spec in specs for tool in spec.tools_called or []]

    def _write_checkpoint(
        self,
        checkpoint_dir: Path,
        stage_index: int,
        fingerprint: dict[str, Any],
        code_version: dict[str, dict[str, str]],
    ) -> None:
        """Atomically write the cumulative checkpoint for a completed stage and drop older ones."""
        payload = {
            "stage": stage_index,
            "fingerprint": fingerprint,
            "code_version": code_version,
            "state": self.serialize_state(),
            "energy_scores": self.optimizers[stage_index].energy_scores,
            "stage_results": self._stage_results,
            "histories": [opt.history for opt in self.optimizers[: stage_index + 1]],
            "stage_tool_calls": self._saved_tool_calls(stage_index),
        }
        path = self._replace_checkpoint(checkpoint_dir, f"stage_{stage_index}.json", payload)
        logger.info(f"Checkpoint written: {path}")

    def _write_mid_stage_checkpoint(
        self,
        checkpoint_dir: Path,
        stage_index: int,
        fingerprint: dict[str, Any],
        code_version: dict[str, dict[str, str]],
        iteration: int,
    ) -> None:
        """Atomically write the cumulative checkpoint of a running stage after ``iteration``.

        Holds what a completed-stage checkpoint of the previous stages holds (their results
        and histories) plus the running stage's ``in_progress`` state from
        ``Optimizer._mid_stage_state``; ``_load_checkpoint`` tells the two apart by that key.

        Args:
            checkpoint_dir (Path): Checkpoint directory.
            stage_index (int): The running stage.
            fingerprint (dict[str, Any]): Program fingerprint taken when ``run()`` started.
            code_version (dict[str, dict[str, str]]): Per-file source hashes of this process.
            iteration (int): Completed iterations of the running stage.
        """
        optimizer = self.optimizers[stage_index]
        payload = {
            "stage": stage_index,
            "iteration": iteration,
            "fingerprint": fingerprint,
            "code_version": code_version,
            "stage_results": self._stage_results[:stage_index],
            "histories": [opt.history for opt in self.optimizers[:stage_index]],
            # The last entry is the running stage's calls so far.
            "stage_tool_calls": self._saved_tool_calls(stage_index),
            "in_progress": optimizer._mid_stage_state(iteration),
        }
        path = self._replace_checkpoint(checkpoint_dir, f"stage_{stage_index}_iter_{iteration}.json", payload)
        logger.info(
            f"Mid-stage checkpoint written: {path} (stage {stage_index + 1}/{len(self.optimizers)}, "
            f"iteration {iteration})"
        )

    def _saved_tool_calls(self, stage_index: int) -> list[dict[str, str | None] | None]:
        """Return the tool calls of stages ``0..stage_index`` for a checkpoint, None for an unrecorded stage."""
        return [self._stage_tool_calls.get(index) for index in range(stage_index + 1)]

    @staticmethod
    def _replace_checkpoint(checkpoint_dir: Path, name: str, payload: dict[str, Any]) -> Path:
        """Write ``payload`` to ``checkpoint_dir / name`` atomically and delete every other checkpoint.

        Args:
            checkpoint_dir (Path): Checkpoint directory, created if missing.
            name (str): File name of the new checkpoint.
            payload (dict[str, Any]): Checkpoint contents.

        Returns:
            Path: The written file.
        """
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        path = checkpoint_dir / name
        tmp = path.with_suffix(".json.tmp")
        # Constraint metadata may hold values make_json_safe passes through (e.g. Path); stringify like exports do.
        tmp.write_text(json.dumps(make_json_safe(payload), default=str))
        os.replace(tmp, path)
        # Each file is cumulative and resume reads only the newest, so the others are redundant.
        for old in _checkpoint_files(checkpoint_dir).values():
            if old != path:
                old.unlink()
        return path

    @staticmethod
    def _deadline_cut_message(checkpoint_dir: Path | None, stage_index: int, stage_label: str) -> str:
        """Say where a resume continues a stage the deadline cut short.

        Args:
            checkpoint_dir (Path | None): Checkpoint directory of the run, if any.
            stage_index (int): The cut stage.
            stage_label (str): Human-readable stage label.

        Returns:
            str: The ``TimeoutError`` message.
        """
        files = _checkpoint_files(checkpoint_dir) if checkpoint_dir is not None else {}
        latest = max(files, default=None)
        if latest is not None and latest[0] == stage_index and latest[1] > 0:
            return f"Deadline cut {stage_label} short; resume continues it after iteration {latest[1]}"
        return f"Deadline cut {stage_label} short; it is not checkpointed and reruns on resume"

    def _load_checkpoint(
        self, checkpoint_dir: Path, fingerprint: dict[str, Any], code_version: dict[str, dict[str, str]]
    ) -> None:
        """Restore the last completed stage from ``checkpoint_dir``, if any.

        Raises on a fingerprint (settings) mismatch; only warns when the code differs from the
        code that wrote the checkpoint, since resuming after a deliberate fix is often intended.
        """
        files = _checkpoint_files(checkpoint_dir)
        if not files:
            logger.info(f"No checkpoint in {checkpoint_dir}; starting fresh")
            return
        path = files[max(files)]
        payload = json.loads(path.read_text())
        diffs = _fingerprint_differences(payload["fingerprint"], fingerprint)
        if diffs:
            more = f" (+{len(diffs) - 5} more)" if len(diffs) > 5 else ""
            raise ValueError(f"Checkpoint {path} does not match this program: {'; '.join(diffs[:5])}{more}")
        if "code_version" not in payload:
            logger.warning(f"Checkpoint {path} records no code version, so unchanged code cannot be confirmed")
        elif changes := _code_changes(payload["code_version"], code_version):
            logger.warning(
                f"Resuming {path} with different code than wrote it ({'; '.join(changes)}). The resume check "
                "compares settings, not code, so the result may differ from an uninterrupted run."
            )
        # A checkpoint written before tool calls were recorded has none; those stages fall back to declared tools.
        saved_calls = payload.get("stage_tool_calls") or []
        self._stage_tool_calls = {index: calls for index, calls in enumerate(saved_calls) if calls is not None}
        if "in_progress" in payload:
            self._load_mid_stage_checkpoint(path, payload)
            return
        stage = payload["stage"]
        self.restore_state(payload["state"], stage_index=stage + 1)
        self._stage_results = payload["stage_results"]
        self._restore_result_metadata(self._stage_results[stage])
        histories = payload["histories"]
        # Later stages rerun from their start, so drop any history a cut-short attempt left on this object.
        for idx, opt in enumerate(self.optimizers):
            opt.history = histories[idx] if idx < len(histories) else []
        # JSON stores non-finite energies as null; restore them as inf (rejected proposals).
        self.optimizers[stage].energy_scores = [
            float("inf") if score is None else score for score in payload["energy_scores"]
        ]
        if self.current_stage == len(self.optimizers):
            logger.info(f"Resumed from {path}: all {len(self.optimizers)} stage(s) already complete")
        else:
            logger.info(f"Resumed from {path}: continuing at stage {stage + 2}/{len(self.optimizers)}")

    def _load_mid_stage_checkpoint(self, path: Path, payload: dict[str, Any]) -> None:
        """Restore earlier stages from a mid-stage checkpoint and arm its stage to resume.

        Args:
            path (Path): The checkpoint file, for logging.
            payload (dict[str, Any]): Its parsed contents (fingerprint already checked).
        """
        stage = payload["stage"]
        self._stage_results = payload["stage_results"]
        histories = payload["histories"]
        for idx, opt in enumerate(self.optimizers):
            opt.history = histories[idx] if idx < len(histories) else []
        # run_stage skips promotion and pool initialization for an armed stage: its pools come from the checkpoint.
        self.optimizers[stage]._load_mid_stage_state(payload["in_progress"])
        self.current_stage = stage
        logger.info(
            f"Resumed from {path}: continuing stage {stage + 1}/{len(self.optimizers)} "
            f"after iteration {payload['iteration']}"
        )

    def _restore_result_metadata(self, stage_result: dict[str, Any]) -> None:
        """Copy per-sequence metadata from a stage's results back onto the restored pools.

        ``serialize_state`` keeps only handoff fields, so without this a run resumed after
        its last stage would export no constraint, generator, or sequence metadata.

        Args:
            stage_result (dict[str, Any]): ``extract_results`` output saved for the stage.
        """
        segments = [seg for construct in self.constructs for seg in construct.segments]
        for result in stage_result["results"]:
            saved = [seg for construct in result["constructs"] for seg in construct["segments"]]
            for segment, seg_data in zip(segments, saved, strict=True):
                seq = segment.result_sequences[result["result_idx"]]
                seq._constraints_metadata = seg_data["constraints"]
                seq._generator_metadata = seg_data["generators"]
                seq._metadata = seg_data["metadata"]

    def run_stage(
        self,
        stage_index: int,
        *,
        device: Literal["modal"] | None = None,
        deadline: float | None = None,
    ) -> None:
        """Execute a specific optimization stage.

        Allows running optimizers one at a time with inspection of results between
        stages. Each stage builds on results from previous stages through shared
        construct objects. Results are accessible via `get_stage_results()`.

        You can re-run any previously completed stage, which resets the pipeline
        to that point and invalidates all subsequent stages.

        Args:
            stage_index (int): Zero-based index of the optimizer stage to run.
            device (Literal["modal"] | None): Route this stage's GPU tool calls to Modal.
            deadline (float | None): Absolute wall-clock deadline (``time.time()`` seconds)
                after which the optimizer stops cooperatively, if it supports early stops.

        Raises:
            IndexError: If stage_index is out of range.
            RuntimeError: If attempting to skip forward (can only run current or previous stages).

        Example:
            >>> program = Program(optimizers=[opt1, opt2], num_results=3)
            >>> program.run_stage(0)  # Run first optimizer
            >>> results = program.get_stage_results(0)  # Access results
            >>> program.run_stage(1)  # Run second optimizer
        """
        with self._dispatch_context(device), self._enter_compute():
            self._validate_program()
            if stage_index < 0 or stage_index >= len(self.optimizers):
                raise IndexError(f"Stage index {stage_index} out of range (0-{len(self.optimizers) - 1}).")
            if stage_index > self.current_stage:
                raise RuntimeError(f"Cannot skip to stage {stage_index}. Current stage is {self.current_stage}.")

            optimizer = self.optimizers[stage_index]
            # A stage resuming from a mid-stage checkpoint restores its stage-start pools (promoted and
            # initialized when it first ran) from the checkpoint instead.
            resuming = optimizer._resume_state is not None
            # Record every tool the stage calls (promotion included) for run_info.json.
            with ToolRegistry.record_calls() as tool_calls:
                # Re-running a previous stage: restore state from that stage's optimizer
                if stage_index < self.current_stage:
                    # Use the target stage's initial state (captured before it ran)
                    optimizer._restore_initial_state()
                    self._stage_results = self._stage_results[:stage_index]
                    self._stage_tool_calls = {i: c for i, c in self._stage_tool_calls.items() if i < stage_index}
                    # Clear stale initial states from subsequent optimizers
                    for opt in self.optimizers[stage_index + 1 :]:
                        opt._initial_state = None
                elif stage_index > 0 and not resuming:
                    # A re-run restores the already-promoted pool, so promote only on first run.
                    self._promote_candidates(stage_index - 1)
                # The running stage's entry is the live record, so a mid-stage checkpoint saves its calls
                # so far; a stage resumed mid-stage starts from the calls saved before its checkpoint.
                if resuming:
                    tool_calls.update(self._stage_tool_calls.get(stage_index, {}))
                self._stage_tool_calls[stage_index] = tool_calls

                stage_label = f"Stage {stage_index + 1}/{len(self.optimizers)}"
                logger.info(f"{stage_label}: {optimizer.__class__.__name__}")
                if not resuming:
                    optimizer._initialize_sequence_pools()

                # Clear stale constraint metadata from previous stages
                self._clear_sequence_metadata()

                stage_start = time.perf_counter()
                optimizer._arm_stop(deadline if optimizer._supports_early_stop else None)
                try:
                    optimizer.run()
                finally:
                    optimizer._stop_deadline = None
                if optimizer._resume_state is not None:
                    raise RuntimeError(
                        f"{stage_label}: {optimizer.__class__.__name__}.run() ignored its mid-stage resume state"
                    )
                stage_elapsed = time.perf_counter() - stage_start
                if optimizer._stop_reason == "deadline":
                    logger.warning(f"{stage_label} cut short by the deadline; its results are partial")
                elif optimizer._stop_reason == "plateau":
                    logger.info(f"{stage_label} stopped early: best energy plateaued")

                stage_result = self.extract_results(optimizer.energy_scores)

                if self.verbose:
                    self._log_stage_results(stage_index, stage_result["results"])

                finite = [s for s in optimizer.energy_scores if math.isfinite(s)]
                best_str = f"best_energy={min(finite):.4f}" if finite else "no proposals accepted"
                logger.info(f"{stage_label} complete in {stage_elapsed:.1f}s, {best_str}")

                self._stage_results.append(stage_result)
            self.current_stage = stage_index + 1

    @staticmethod
    def _dispatch_context(device: Literal["modal"] | None) -> AbstractContextManager[None]:
        """Return the tool-dispatch context for a run or stage.

        Args:
            device (Literal["modal"] | None): Target for GPU tool calls.

        Returns:
            AbstractContextManager[None]: Modal dispatch context, or a no-op for local runs.

        Raises:
            ValueError: If device is not 'modal' or None.
        """
        if device is None:
            return nullcontext()
        if device != "modal":
            raise ValueError(f"Unsupported program device {device!r}; expected 'modal' or None.")
        from proto_language.modal import on_demand_modal_tools

        return on_demand_modal_tools()

    def _resolve_compute(self) -> AbstractContextManager[Any]:
        """Return the compute context, choosing a local pool only when tools run locally.

        Resolved at entry rather than construction so Modal routing configured by
        ``run(device=...)`` is visible here, and no local ToolPool claims GPUs it will not use.
        """
        compute: AbstractContextManager[Any]
        if self.compute is not None:
            compute = self.compute
            return compute

        from proto_tools.utils.tool_pool import ToolPool

        if ToolRegistry.dispatch_backend_configured():
            logger.debug("Modal routing active; GPU tools will run remotely instead of in a local pool.")
            return nullcontext()
        # Symmetric across GPU and CPU-only hosts.
        compute = ToolPool()
        return compute

    @contextmanager
    def _enter_compute(self) -> Iterator[None]:
        """Enter compute context if not already active, otherwise no-op.

        Checks _active_pool ContextVar to avoid double-entry when
        run_stage() is called from run() (which already entered the context).
        """
        from proto_tools.utils.tool_pool import _active_pool

        if _active_pool.get() is not None:
            yield
        else:
            with self._resolve_compute():
                yield

    @contextmanager
    def _log_duration(self, label: str) -> Iterator[None]:
        """Log elapsed wall time as INFO on context exit."""
        start = time.perf_counter()
        yield
        logger.info(f"{label} complete in {time.perf_counter() - start:.1f}s")

    def _promote_candidates(self, prev_stage: int) -> None:
        """Prune every segment's result pool by the same promoted indices.

        Args:
            prev_stage (int): Index of the finished stage whose pool is handed off.

        Raises:
            ValueError: If the pool size does not match the stage's energy count.
        """
        if self.promotion is None:
            return
        energies = list(self.optimizers[prev_stage].energy_scores)
        segments = [seg for construct in self.constructs for seg in construct.segments]
        pools = [seg.result_sequences for seg in segments]
        if any(len(pool) != len(energies) for pool in pools):
            raise ValueError(
                f"Stage {prev_stage} pool sizes {[len(p) for p in pools]} != {len(energies)} energy scores"
            )
        kept = _select_promoted(Optimizer._varying_keys(pools), energies, self.promotion)
        logger.info(f"Promoting {len(kept)}/{len(energies)} candidates from stage {prev_stage + 1}")
        for seg in segments:
            seg.result_sequences = [seg.result_sequences[i] for i in kept]

    def get_stage_results(self, stage_index: int) -> dict[str, Any]:
        """Get results from a specific optimization stage."""
        if stage_index < 0 or stage_index >= len(self._stage_results):
            raise IndexError(f"Stage {stage_index} not available. Only {len(self._stage_results)} stage(s) run.")
        return self._stage_results[stage_index]

    def _clear_sequence_metadata(self) -> None:
        """Clear constraint and generator metadata from every sequence.

        Run at each stage boundary so a sequence surviving into the next stage does
        not carry the prior stage's constraint results or generator provenance.
        """
        for construct in self.constructs:
            for segment in construct.segments:
                for seq in segment.result_sequences:
                    seq._constraints_metadata = {}
                    seq._generator_metadata = {}
                for seq in segment.proposal_sequences:
                    seq._constraints_metadata = {}
                    seq._generator_metadata = {}

    def extract_results(self, energy_scores: list[float]) -> dict[str, Any]:
        """Extract results from constructs."""
        return build_results(self.constructs, energy_scores)

    def serialize_state(self) -> dict[str, Any]:
        """Serialize program state for persistence between stages.

        Stores each segment's result sequences with the fields the next stage reads
        (sequence, logits, structure). Constraint and generator metadata are excluded
        since later stages re-evaluate them.
        """
        segment_states = []
        for construct in self.constructs:
            for segment in construct.segments:
                segment_state = {
                    "result_sequences": [self._serialize_handoff_sequence(seq) for seq in segment.result_sequences],
                }
                segment_states.append(segment_state)

        return {"segments": segment_states}

    @staticmethod
    def _serialize_handoff_sequence(seq: Any) -> dict[str, Any]:
        """Serialize only the sequence fields needed across optimizer stages."""
        seq_data = {
            "sequence": seq.sequence,
            "sequence_type": seq.sequence_type,
            "valid_chars": sorted(seq.valid_chars) if seq.valid_chars else None,
        }
        # Preserve optimizer handoff state across hosted stage boundaries.
        if seq.logits is not None:
            seq_data["logits"] = seq.logits.tolist()
            seq_data["logits_shape"] = list(seq.logits.shape)
        if seq.structure is not None:
            seq_data["structure"] = seq.structure.model_dump(mode="json")
        return seq_data

    def restore_state(self, state: dict[str, Any], stage_index: int | None = None) -> None:
        """Restore program state from serialized data.

        Args:
            state (dict[str, Any]): Dictionary returned by serialize_state()
            stage_index (int | None): Optional stage index to set current_stage to (for resuming from a specific stage)

        Raises:
            ValueError: If state doesn't match program structure
        """
        from proto_language.core.sequence import Sequence

        all_segments = [seg for construct in self.constructs for seg in construct.segments]

        if len(all_segments) != len(state["segments"]):
            raise ValueError(
                f"State mismatch: program has {len(all_segments)} segments "
                f"but state has {len(state['segments'])} segments"
            )

        for segment, segment_state in zip(all_segments, state["segments"], strict=True):
            segment.result_sequences = [Sequence.from_dict(seq_data) for seq_data in segment_state["result_sequences"]]

        # Update current_stage if specified (for resuming multi-stage optimization)
        if stage_index is not None:
            self.current_stage = stage_index

    # =========================================================================
    # Export
    # =========================================================================

    def _collect_history(self, stage: int | None = None) -> list[dict[str, Any]]:
        if stage is not None:
            if stage < 0 or stage >= len(self.optimizers):
                raise IndexError(f"Stage {stage} out of range (program has {len(self.optimizers)} optimizers)")
            return list(self.optimizers[stage].history)
        history = []
        for stage_idx, optimizer in enumerate(self.optimizers):
            for entry in optimizer.history:
                annotated = dict(entry)
                annotated["stage"] = stage_idx
                history.append(annotated)
        return history

    def _results_for_stage(self, stage: int | None = None) -> dict[str, Any]:
        """Return results for the given stage (or current final state)."""
        if stage is not None:
            return self.get_stage_results(stage)
        return self.extract_results(self.energy_scores)

    def export(
        self,
        path: Path | str | None = None,
        *,
        format: Literal["csv", "tsv", "json", "xlsx"] = "csv",
        stage: int | None = None,
        segments: set[str] | None = None,
        result_indices: set[int] | None = None,
        constraints: set[str] | None = None,
        include_proposals: bool = False,
        project: str | None = None,
    ) -> Path:
        """Export results to *path* as a folder: 4 tables + FASTA + ``assets/``.

        When *path* is ``None``, names the folder per the unified convention
        (``{project}__{YYYY-MM-DD_HHMMSS}``) under CWD.

        Layout::

            <path>/
            ├── sequences.<fmt>        one row per (result, construct, segment)
            ├── constraints.<fmt>      one row per (result, construct, segment, constraint)
            ├── constructs.<fmt>       one row per (result, construct) — joined ``full_sequence``
            ├── optimization.<fmt>     one row per (timepoint, result) — from history
            ├── sequences.fasta
            ├── run_info.json          code and tool versions (see ``proto_language.utils.run_info``)
            ├── program.json           the program definition: every component's key and full config
            ├── assets/
            │   ├── res{i}_con{c}_seg{s}_structure.{pdb|cif}    seq.structure
            │   ├── res{i}_con{c}_seg{s}_logits.npy             seq.logits via np.save
            │   └── *.csv              row-shaped nested metadata sidecars

        xlsx packs the four tables into a single ``<path>/results.xlsx`` workbook.

        Args:
            path (Path | str | None): Output directory; ``None`` uses the convention.
            format (Literal['csv', 'tsv', 'json', 'xlsx']): Table format.
            stage (int | None): Filter to this optimizer stage index.
            segments (set[str] | None): Only include these segment labels.
            result_indices (set[int] | None): Only include these result indices.
            constraints (set[str] | None): Only include these constraint labels (constraints table only).
            include_proposals (bool): Include proposal rows (optimization table only).
            project (str | None): Folder name source when *path* is ``None``.

        Returns:
            Path: The output directory.
        """
        out = write_results_folder(
            results=self._results_for_stage(stage),
            history=self._collect_history(stage),
            path=path,
            format=format,
            include_proposals=include_proposals,
            segments=segments,
            result_indices=result_indices,
            constraints=constraints,
            project=project,
        )
        (out / "run_info.json").write_text(json.dumps(self._collect_run_info(stage), indent=2) + "\n")
        from proto_language.utils.program_json import serialize_program

        program_json = serialize_program(self, strict=False)
        (out / "program.json").write_text(json.dumps(program_json, indent=2) + "\n")
        return out

    def to_dataframe(
        self,
        table: Literal["sequences", "constraints", "constructs", "optimization"] = "sequences",
        stage: int | None = None,
        segments: set[str] | None = None,
        constraints: set[str] | None = None,
        result_indices: set[int] | None = None,
        include_proposals: bool = False,
    ) -> pd.DataFrame:
        """Get a result table as a pandas DataFrame.

        Accepts the same filter arguments as :meth:`export`.

        Args:
            table (Literal['sequences', 'constraints', 'constructs', 'optimization']): Result
                table to return. Row grains: 'sequences' (result, construct, segment),
                'constraints' (+ constraint), 'constructs' (result, construct),
                'optimization' (timepoint, result).
            stage (int | None): Zero-based optimizer stage index to export from.
            segments (set[str] | None): Subset of segment labels to include, or None for all.
            constraints (set[str] | None): Subset of constraint labels to include, or None for all.
            result_indices (set[int] | None): Indices of specific results to include, or None for all.
            include_proposals (bool): Whether to include proposal sequences alongside accepted results.
        """
        return pd.DataFrame(
            flatten_table(
                table,
                self._results_for_stage(stage),
                self._collect_history(stage),
                segments=segments,
                result_indices=result_indices,
                constraints=constraints,
                include_proposals=include_proposals,
            )
        )

    def to_fasta(
        self,
        path: Path | str | None = None,
        stage: int | None = None,
        segments: set[str] | None = None,
        result_indices: set[int] | None = None,
        header_format: str = "{construct}_{segment}_result{result_idx}",
    ) -> str:
        """Export sequences in FASTA format.

        Args:
            path (Path | str | None): Output file path. If None, returns string only.
            header_format (str): Format string for headers. Available fields:
                construct, segment, result_idx, energy_score, sequence_type.
            stage (int | None): Zero-based optimizer stage index to export from.
            segments (set[str] | None): Subset of segment IDs to include, or None for all.
            result_indices (set[int] | None): Indices of specific results to include, or None for all.

        Returns:
            str: FASTA-formatted string.
        """
        return to_fasta(
            self._results_for_stage(stage),
            segments=segments,
            result_indices=result_indices,
            header_format=header_format,
            output=Path(path) if path else None,
        )
