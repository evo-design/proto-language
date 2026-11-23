"""PyRosetta interface-quality constraint for predicted complexes."""

from typing import Literal

from proto_tools.tools.structure_scoring.pyrosetta.pyrosetta_interface_analyzer import (
    InterfaceStructureInput,
    PyRosettaInterfaceAnalyzerConfig,
    PyRosettaInterfaceAnalyzerInput,
    run_pyrosetta_interface_analyzer,
)
from pydantic import model_validator

from proto_language.constraint.constraint_registry import InputSlot, constraint
from proto_language.constraint.protein_structure.structure_developability_constraint import _attached
from proto_language.core import ConstraintOutput, Sequence
from proto_language.utils import MAX_ENERGY, MIN_ENERGY
from proto_language.utils.base import BaseConfig, ConfigField

_MetricName = Literal[
    "interface_sc",
    "interface_hbonds",
    "interface_dG",
    "interface_dSASA",
    "interface_packstat",
    "interface_hydrophobicity",
    "surface_hydrophobicity",
    "delta_unsat_hbonds",
]
_Direction = Literal["higher", "lower"]


class PyRosettaInterfaceConfig(BaseConfig):
    """Configuration for PyRosetta interface metric scoring.

    Attributes:
        target_chains (list[str] | None): Target-side chains in the attached complex; ``None``
            uses every chain except the binder.
        binder_chain (str | None): Binder chain in the attached complex; ``None`` uses the chain
            whose sequence equals the input sequence, or the first chain not in ``target_chains``
            if every matching chain is listed there. The input's own chain is the binder however
            the complex was folded (``structure-plddt`` on ``[binder, target]`` makes it chain A;
            the AF2 binder backend makes it chain B).
        metric (_MetricName): PyRosetta interface metric to score.
        direction (_Direction): Whether larger or smaller metric values are better.
        desired_value (float): Metric value treated as a satisfied objective.
        tolerance (float): Distance from desired value at which score reaches 1.
        pyrosetta_config (PyRosettaInterfaceAnalyzerConfig): PyRosetta runtime settings.
    """

    target_chains: list[str] | None = ConfigField(
        default=None,
        title="Target Chains",
        description="Target chains in the attached complex; None uses every chain except the binder.",
    )
    binder_chain: str | None = ConfigField(
        default=None,
        title="Binder Chain",
        description="Binder chain in the complex; None uses the chain matching the input, else the first non-target.",
    )
    metric: _MetricName = ConfigField(
        default="interface_dG",
        title="Metric",
        description="PyRosetta interface metric to score.",
    )
    direction: _Direction = ConfigField(
        default="lower",
        title="Direction",
        description="Whether higher or lower metric values are better.",
    )
    desired_value: float = ConfigField(
        default=-10.0,
        title="Desired Value",
        description="Metric value treated as satisfied.",
    )
    tolerance: float = ConfigField(
        default=10.0,
        gt=0.0,
        title="Tolerance",
        description="Metric distance from desired value at which the score reaches 1.",
    )
    pyrosetta_config: PyRosettaInterfaceAnalyzerConfig = ConfigField(
        default_factory=PyRosettaInterfaceAnalyzerConfig,
        title="PyRosetta Config",
        description="PyRosetta interface analyzer configuration.",
    )

    @model_validator(mode="after")
    def _validate_chains(self) -> "PyRosettaInterfaceConfig":
        """Reject an empty target list or a binder that is also a target."""
        if self.target_chains is not None:
            if not self.target_chains:
                raise ValueError("target_chains cannot be empty; use None for every other chain.")
            if self.binder_chain in self.target_chains:
                raise ValueError("binder_chain cannot also be a target chain.")
        return self


def _score_metric(value: float, config: PyRosettaInterfaceConfig) -> float:
    if config.direction == "higher":
        if value >= config.desired_value:
            return MIN_ENERGY
        return min(MAX_ENERGY, (config.desired_value - value) / config.tolerance)
    if value <= config.desired_value:
        return MIN_ENERGY
    return min(MAX_ENERGY, (value - config.desired_value) / config.tolerance)


@constraint(
    key="pyrosetta-interface",
    label="PyRosetta Interface",
    config=PyRosettaInterfaceConfig,
    description="Score interface metrics on an attached predicted complex structure.",
    uses_gpu=False,
    tools_called=["pyrosetta-interface-analyzer"],
    category="protein_structure",
    supported_sequence_types=["protein"],
    input_labels=[InputSlot(label="Complex Carrier", requires_structure=True)],
)
def pyrosetta_interface_constraint(
    input_sequences: list[tuple[Sequence, ...]],
    config: PyRosettaInterfaceConfig,
) -> list[ConstraintOutput]:
    """Score PyRosetta interface metrics from attached complex structures.

    The input sequence must equal one chain of its attached structure, so a mutated
    proposal still carrying its parent's fold is refused rather than scored.

    Args:
        input_sequences (list[tuple[Sequence, ...]]): Per-proposal tuples holding the
            sequence that carries the complex structure.
        config (PyRosettaInterfaceConfig): Validated constraint config.

    Returns:
        list[ConstraintOutput]: Per-proposal score in ``[0, 1]`` (lower is better)
            with the metric value, the resolved binder and target chains, and all interface
            metrics in metadata.

    Raises:
        ValueError: If a proposal has no attached structure, its sequence matches no
            chain of it (stale or unrelated), it has fewer than two chains, ``target_chains``
            leave no chain for the binder, or the metric is unavailable.
    """
    if not input_sequences:
        return []

    interface_inputs = []
    resolved: list[tuple[str, list[str]]] = []
    for structure, matching in _attached(input_sequences, "pyrosetta-interface"):
        chain_ids = structure.get_chain_ids()
        if len(chain_ids) < 2:
            raise ValueError("pyrosetta-interface requires an attached complex with at least two chains.")
        listed_targets = config.target_chains or []
        binder = config.binder_chain or next((c for c in [*matching, *chain_ids] if c not in listed_targets), None)
        if binder is None:
            raise ValueError(f"pyrosetta-interface: target_chains {listed_targets} leave no chain for the binder.")
        targets = config.target_chains or [c for c in chain_ids if c != binder]
        resolved.append((binder, targets))
        interface_inputs.append(
            InterfaceStructureInput(structure=structure, target_chains=targets, binder_chain=binder)
        )

    output = run_pyrosetta_interface_analyzer(
        PyRosettaInterfaceAnalyzerInput(inputs=interface_inputs),
        config.pyrosetta_config,
    )

    results: list[ConstraintOutput] = []
    for metrics, (binder, targets) in zip(output.results, resolved, strict=True):
        value = getattr(metrics, config.metric)
        if value is None:
            raise ValueError(f"PyRosetta metric {config.metric!r} is unavailable for this structure.")
        metric_value = float(value)
        score = _score_metric(metric_value, config)
        results.append(
            ConstraintOutput(
                score=score,
                metadata={
                    "pyrosetta_interface_metric": config.metric,
                    "pyrosetta_interface_value": metric_value,
                    "pyrosetta_interface_score": score,
                    "pyrosetta_interface_direction": config.direction,
                    "pyrosetta_interface_desired_value": config.desired_value,
                    "pyrosetta_interface_tolerance": config.tolerance,
                    "pyrosetta_interface_binder_chain": binder,
                    "pyrosetta_interface_target_chains": targets,
                    "pyrosetta_interface_metrics": metrics.model_dump(mode="json"),
                },
            )
        )

    return results
