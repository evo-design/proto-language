"""Structure-derived developability and interface-quality constraints.

Each constraint scores the ``Structure`` already attached to its input sequence with a
proto-tools structure-scoring tool; none of them folds. Scores lie in ``[0, 1]`` (lower is
better). The structure must be attached upstream, like ``pyrosetta-interface``: list a
structure-predicting constraint (e.g. ``structure-plddt`` on ``[binder, target]``, which
attaches the folded complex to the binder) before this one in the same stage, or run after
a generator or stage that sets ``Sequence.structure``. Filters run before scorers, so when one
of these is a filter the structure-predicting constraint must be a filter too (or run in an
earlier stage). A missing structure raises, and so does a stale or unrelated one: the input
sequence must equal one of the structure's chains (a mutated proposal keeps its parent's fold
until a structure-predicting constraint runs again). That matching chain is also the default
chain each constraint scores, so the input need not be chain A.

Constraints:
- dssp-secondary-structure: DSSP helix/sheet/loop percentages of one chain vs. target ranges.
- pyrosetta-sap: PyRosetta Spatial Aggregation Propensity of one chain (solubility proxy).
- pyrosetta-energy: PyRosetta total energy per residue of one chain.
- pdockq2: pDockQ2 interface quality of a multi-chain complex (needs its PAE matrix).

Examples:
    Fold a binder with its target, then keep the binder mostly helical:

    >>> from proto_language.constraint import ConstraintRegistry
    >>> from proto_language.core import Constraint, Segment
    >>> binder = Segment(length=80, sequence_type="protein")
    >>> target = Segment(sequence="MKTAYIAKQRQISFVKSHFSRQ", sequence_type="protein")
    >>> fold = ConstraintRegistry.create("structure-plddt", segments=[binder, target], config_dict={})
    >>> dssp = Constraint(
    ...     inputs=[binder],
    ...     function=dssp_secondary_structure_constraint,
    ...     function_config={"chain": "A", "min_helix_pct": 60.0},
    ... )  # list ``fold`` before ``dssp`` in the optimizer's constraints
"""

from typing import Any

from proto_tools import Structure
from proto_tools.entities.structures.selection import ChainSelection, SingleChainSelection
from proto_tools.tools.structure_scoring.dssp.dssp import (
    DSSPSecondaryStructureConfig,
    DSSPSecondaryStructureInput,
    DSSPStructureInput,
    run_dssp_secondary_structure,
)
from proto_tools.tools.structure_scoring.pdockq2.pdockq2 import PDockQ2Config, PDockQ2Input, run_pdockq2
from proto_tools.tools.structure_scoring.pyrosetta.pyrosetta_energy import (
    PyRosettaEnergyConfig,
    PyRosettaEnergyInput,
    run_pyrosetta_energy,
)
from proto_tools.tools.structure_scoring.pyrosetta.pyrosetta_sap import (
    PyRosettaSAPConfig,
    PyRosettaSAPInput,
    run_pyrosetta_sap,
)
from proto_tools.tools.structure_scoring.pyrosetta.shared_data_models import ScoringStructureInput
from pydantic import field_validator, model_validator

from proto_language.constraint.constraint_registry import InputSlot, constraint
from proto_language.core import ConstraintOutput, Sequence
from proto_language.utils import MAX_ENERGY, MIN_ENERGY, calculate_percentage_range_deviation
from proto_language.utils.base import BaseConfig, ConfigField


def _attached(input_sequences: list[tuple[Sequence, ...]], key: str) -> list[tuple[Structure, list[str]]]:
    """Return each proposal's attached structure and the chains whose sequence equals the input.

    Raises:
        ValueError: If a proposal has no attached structure, or its sequence matches no chain of
            it (a stale structure from a parent proposal, or an unrelated one).
    """
    attached = []
    for (sequence,) in input_sequences:
        structure = sequence.structure
        if structure is None:
            raise ValueError(f"{key} requires the input sequence to carry an attached Structure.")
        chains = structure.get_chain_sequences()
        matching = [chain for chain, chain_seq in chains.items() if chain_seq.upper() == sequence.sequence.upper()]
        if not matching:
            raise ValueError(
                f"{key}: the input sequence matches no chain of its attached structure (chains "
                f"{sorted(chains)}), so the structure is stale or unrelated; refold it first."
            )
        attached.append((structure, matching))
    return attached


# ============================================================================
# dssp-secondary-structure
# ============================================================================


class DSSPSecondaryStructureConstraintConfig(BaseConfig):
    """Config for the DSSP secondary-structure composition constraint.

    Percentages are DSSP helix (H/G/I), sheet (E) and loop (other) fractions of
    ``chain`` in the attached structure, on a 0-100 scale.

    Attributes:
        chain (str | None): Chain to analyze in the attached structure; ``None`` uses the chain
            whose sequence equals the input sequence.
        min_helix_pct (float): Minimum acceptable helix percentage.
        max_helix_pct (float): Maximum acceptable helix percentage.
        min_sheet_pct (float): Minimum acceptable sheet percentage.
        max_sheet_pct (float): Maximum acceptable sheet percentage.
        min_loop_pct (float): Minimum acceptable loop percentage.
        max_loop_pct (float): Maximum acceptable loop percentage.
    """

    chain: str | None = ConfigField(
        default=None,
        title="Chain",
        description="Chain to analyze in the attached structure; None uses the chain matching the input.",
    )
    min_helix_pct: float = ConfigField(default=0.0, ge=0, le=100, title="Min Helix %", description="Min helix %.")
    max_helix_pct: float = ConfigField(default=100.0, ge=0, le=100, title="Max Helix %", description="Max helix %.")
    min_sheet_pct: float = ConfigField(default=0.0, ge=0, le=100, title="Min Sheet %", description="Min sheet %.")
    max_sheet_pct: float = ConfigField(default=100.0, ge=0, le=100, title="Max Sheet %", description="Max sheet %.")
    min_loop_pct: float = ConfigField(default=0.0, ge=0, le=100, title="Min Loop %", description="Min loop %.")
    max_loop_pct: float = ConfigField(default=100.0, ge=0, le=100, title="Max Loop %", description="Max loop %.")

    @model_validator(mode="after")
    def _validate_ranges(self) -> "DSSPSecondaryStructureConstraintConfig":
        """Ensure each min/max range is ordered."""
        for name in ("helix", "sheet", "loop"):
            if getattr(self, f"min_{name}_pct") > getattr(self, f"max_{name}_pct"):
                raise ValueError(f"min_{name}_pct must be <= max_{name}_pct")
        return self


@constraint(
    key="dssp-secondary-structure",
    label="DSSP Secondary Structure",
    config=DSSPSecondaryStructureConstraintConfig,
    description="Keep helix/sheet/loop percentages (DSSP) of an attached structure within target ranges",
    uses_gpu=False,
    tools_called=["dssp-secondary-structure"],
    category="protein_structure",
    supported_sequence_types=["protein"],
    input_labels=[InputSlot(label="Structure Carrier", requires_structure=True)],
)
def dssp_secondary_structure_constraint(
    input_sequences: list[tuple[Sequence, ...]],
    config: DSSPSecondaryStructureConstraintConfig,
) -> list[ConstraintOutput]:
    """Score one chain's secondary-structure composition against target ranges.

    The score is the mean of the helix, sheet and loop range deviations, each
    0 inside the range, linear outside it, capped at 1.

    Args:
        input_sequences (list[tuple[Sequence, ...]]): Per-proposal 1-tuples whose
            sequence carries an attached ``Structure``.
        config (DSSPSecondaryStructureConstraintConfig): Chain and target ranges.

    Returns:
        list[ConstraintOutput]: Per-proposal score in ``[0, 1]`` with
            ``helix_pct`` / ``sheet_pct`` / ``loop_pct`` / ``dssp_chain`` metadata.

    Raises:
        ValueError: If a proposal has no attached structure, or a stale or unrelated one.

    Examples:
        >>> from proto_language.core import Constraint, Segment
        >>> protein = Segment(length=80, sequence_type="protein")
        >>> dssp = Constraint(
        ...     inputs=[protein],
        ...     function=dssp_secondary_structure_constraint,
        ...     function_config={"min_helix_pct": 60.0, "max_loop_pct": 30.0},
        ... )
    """
    if not input_sequences:
        return []
    output = run_dssp_secondary_structure(
        DSSPSecondaryStructureInput(
            inputs=[
                DSSPStructureInput(structure=s, chain=SingleChainSelection(chain=config.chain or matching[0]))
                for s, matching in _attached(input_sequences, "dssp-secondary-structure")
            ]
        ),
        DSSPSecondaryStructureConfig(),
    )
    results: list[ConstraintOutput] = []
    for metrics in output.results:
        pcts = {name: float(getattr(metrics, f"{name}_pct")) for name in ("helix", "sheet", "loop")}
        deviations = [
            calculate_percentage_range_deviation(
                pct, getattr(config, f"min_{name}_pct"), getattr(config, f"max_{name}_pct")
            )
            for name, pct in pcts.items()
        ]
        metadata: dict[str, Any] = {f"{name}_pct": pct for name, pct in pcts.items()}
        metadata["dssp_chain"] = metrics.chain_id
        results.append(ConstraintOutput(score=sum(deviations) / len(deviations), metadata=metadata))
    return results


# ============================================================================
# pyrosetta-sap
# ============================================================================


class PyRosettaSAPConstraintConfig(BaseConfig):
    """Config for the PyRosetta SAP (aggregation propensity) constraint.

    Attributes:
        chain (str | None): Chain to score in the attached structure; ``None`` uses the chain
            whose sequence equals the input sequence. Only that chain is passed to PyRosetta, so a
            binder cut from a binder-target complex is scored as if isolated: target residues
            neither count nor bury its surface.
        max_sap_score (float): SAP score mapped to the worst score 1.0; the score is
            ``min(1, sap / max_sap_score)``. SAP is size-dependent, so tune per design length.
        pyrosetta_config (PyRosettaSAPConfig): PyRosetta SAP runtime settings.
    """

    chain: str | None = ConfigField(
        default=None,
        title="Chain",
        description="Chain to score in the attached structure; None uses the chain matching the input.",
    )
    max_sap_score: float = ConfigField(
        default=50.0,
        gt=0.0,
        title="Max SAP Score",
        description="SAP score mapped to the worst score 1.0 (score = min(1, sap / max_sap_score)).",
    )
    pyrosetta_config: PyRosettaSAPConfig = ConfigField(
        default_factory=PyRosettaSAPConfig,
        title="PyRosetta Config",
        description="PyRosetta SAP configuration.",
    )


@constraint(
    key="pyrosetta-sap",
    label="PyRosetta SAP",
    config=PyRosettaSAPConstraintConfig,
    description="Penalize surface aggregation propensity (SAP) of one chain of an attached structure",
    uses_gpu=False,
    tools_called=["pyrosetta-sap"],
    category="protein_structure",
    supported_sequence_types=["protein"],
    input_labels=[InputSlot(label="Structure Carrier", requires_structure=True)],
)
def pyrosetta_sap_constraint(
    input_sequences: list[tuple[Sequence, ...]],
    config: PyRosettaSAPConstraintConfig,
) -> list[ConstraintOutput]:
    """Score one chain's SAP score (lower is more soluble).

    ``chain`` is cut out of the attached structure (``Structure.select_chain``) and SAP is
    computed on that chain alone, so other chains add no residues and no burial context.
    The SAP score is mapped to ``min(1, sap / max_sap_score)``.

    Args:
        input_sequences (list[tuple[Sequence, ...]]): Per-proposal 1-tuples whose
            sequence carries an attached ``Structure``.
        config (PyRosettaSAPConstraintConfig): Chain, SAP normalization and PyRosetta settings.

    Returns:
        list[ConstraintOutput]: Per-proposal score in ``[0, 1]`` with
            ``sap_score`` / ``sap_chain`` metadata.

    Raises:
        ValueError: If a proposal has no attached structure, or a stale or unrelated one.

    Examples:
        >>> from proto_language.core import Constraint, Segment
        >>> protein = Segment(length=80, sequence_type="protein")
        >>> sap = Constraint(
        ...     inputs=[protein],
        ...     function=pyrosetta_sap_constraint,
        ...     function_config={"max_sap_score": 40.0},
        ... )
    """
    if not input_sequences:
        return []
    attached = _attached(input_sequences, "pyrosetta-sap")
    structures = [s for s, _ in attached]
    chains = [config.chain or matching[0] for _, matching in attached]
    output = run_pyrosetta_sap(
        PyRosettaSAPInput(
            inputs=[ScoringStructureInput(structure=s.select_chain(c)) for s, c in zip(structures, chains, strict=True)]
        ),
        config.pyrosetta_config,
    )
    results: list[ConstraintOutput] = []
    for metrics, chain in zip(output.results, chains, strict=True):
        sap = float(metrics.sap_score)
        score = min(MAX_ENERGY, max(MIN_ENERGY, sap / config.max_sap_score))
        results.append(ConstraintOutput(score=score, metadata={"sap_score": sap, "sap_chain": chain}))
    return results


# ============================================================================
# pyrosetta-energy
# ============================================================================


class PyRosettaEnergyConstraintConfig(BaseConfig):
    """Config for the PyRosetta total-energy constraint.

    Energies are in Rosetta Energy Units (REU), lower is better. ``total_energy`` grows with
    chain length, so the constraint scores it per residue. Values depend on the score function
    and on whether the structure was relaxed, so tune the thresholds per design setup.
    Unlike the bare ``pyrosetta-energy`` tool, the constraint runs FastRelax before scoring by
    default: attached structures are predicted, and the proto-tools README recommends relaxing raw
    predicted structures because their steric clashes can dominate the energy. FastRelax moves
    torsions, so it repairs clashes and side-chain strain but not distorted bond lengths or angles:
    a structure with distorted covalent geometry keeps a high energy after relaxing.

    Attributes:
        chain (str | None): Chain to score in the attached structure; ``None`` uses the chain
            whose sequence equals the input sequence. Only that chain is passed to PyRosetta, so a
            binder cut from a binder-target complex is scored as if isolated.
        desired_energy_per_residue (float): Energy per residue (REU) at or below which the score is 0.
        tolerance (float): REU per residue above ``desired_energy_per_residue`` at which the score
            reaches 1; the score rises linearly in between.
        pyrosetta_config (PyRosettaEnergyConfig): PyRosetta energy settings: score function and the
            FastRelax pre-pass (``pre_relax_structures``, on by default here; set it ``False`` to
            score the attached structure as given).
    """

    chain: str | None = ConfigField(
        default=None,
        title="Chain",
        description="Chain to score in the attached structure; None uses the chain matching the input.",
    )
    desired_energy_per_residue: float = ConfigField(
        default=-2.5,
        title="Desired REU per Residue",
        description="Energy per residue (REU) at or below which the score is 0.",
    )
    tolerance: float = ConfigField(
        default=2.0,
        gt=0.0,
        title="Tolerance (REU per Residue)",
        description="REU per residue above the desired value at which the score reaches 1.",
    )
    pyrosetta_config: PyRosettaEnergyConfig = ConfigField(
        default_factory=lambda: PyRosettaEnergyConfig(pre_relax_structures=True),
        title="PyRosetta Config",
        description="PyRosetta energy configuration (score function, FastRelax pre-pass on by default).",
    )

    @field_validator("pyrosetta_config", mode="before")
    @classmethod
    def _relax_unless_set(cls, value: Any) -> Any:
        """Keep the FastRelax pre-pass on unless set: a partial config would take proto-tools' ``False``."""
        if isinstance(value, dict) and "pre_relax_structures" not in value:
            return {**value, "pre_relax_structures": True}
        if isinstance(value, PyRosettaEnergyConfig) and "pre_relax_structures" not in value.model_fields_set:
            return value.model_copy(update={"pre_relax_structures": True})
        return value


@constraint(
    key="pyrosetta-energy",
    label="PyRosetta Energy",
    config=PyRosettaEnergyConstraintConfig,
    description="Penalize high Rosetta total energy per residue of one chain of an attached structure",
    uses_gpu=False,
    tools_called=["pyrosetta-energy"],
    category="protein_structure",
    supported_sequence_types=["protein"],
    input_labels=[InputSlot(label="Structure Carrier", requires_structure=True)],
)
def pyrosetta_energy_constraint(
    input_sequences: list[tuple[Sequence, ...]],
    config: PyRosettaEnergyConstraintConfig,
) -> list[ConstraintOutput]:
    """Score one chain's Rosetta total energy per residue (lower is more favourable).

    ``chain`` is cut out of the attached structure (``Structure.select_chain``) and scored
    alone, so other chains add no energy. With ``e`` the total energy divided by the number of
    scored residues, the score is ``clip((e - desired_energy_per_residue) / tolerance, 0, 1)``.

    Args:
        input_sequences (list[tuple[Sequence, ...]]): Per-proposal 1-tuples whose
            sequence carries an attached ``Structure``.
        config (PyRosettaEnergyConstraintConfig): Chain, per-residue target and PyRosetta settings.

    Returns:
        list[ConstraintOutput]: Per-proposal score in ``[0, 1]`` with ``total_energy`` /
            ``energy_per_residue`` / ``energy_terms`` / ``energy_chain`` metadata.

    Raises:
        ValueError: If a proposal has no attached structure, or a stale or unrelated one.

    Examples:
        >>> from proto_language.core import Constraint, Segment
        >>> protein = Segment(length=80, sequence_type="protein")
        >>> energy = Constraint(
        ...     inputs=[protein],
        ...     function=pyrosetta_energy_constraint,
        ...     function_config={"desired_energy_per_residue": -3.0, "tolerance": 1.5},
        ... )
    """
    if not input_sequences:
        return []
    attached = _attached(input_sequences, "pyrosetta-energy")
    chains = [config.chain or matching[0] for _, matching in attached]
    output = run_pyrosetta_energy(
        PyRosettaEnergyInput(
            inputs=[
                ScoringStructureInput(structure=s.select_chain(c)) for (s, _), c in zip(attached, chains, strict=True)
            ]
        ),
        config.pyrosetta_config,
    )
    results: list[ConstraintOutput] = []
    for metrics, chain in zip(output.results, chains, strict=True):
        total = float(metrics.total_energy)
        per_residue = total / len(metrics.per_residue)
        excess = (per_residue - config.desired_energy_per_residue) / config.tolerance
        metadata: dict[str, Any] = {
            "total_energy": total,
            "energy_per_residue": per_residue,
            "energy_terms": metrics.energy_terms,
            "energy_chain": chain,
        }
        results.append(ConstraintOutput(score=min(MAX_ENERGY, max(MIN_ENERGY, excess)), metadata=metadata))
    return results


# ============================================================================
# pdockq2
# ============================================================================


class PDockQ2ConstraintConfig(BaseConfig):
    """Config for the pDockQ2 interface-quality constraint.

    Attributes:
        binder_chain (str | None): Binder chain in the attached complex; ``None`` uses the chain
            whose sequence equals the input sequence, or the first chain not in ``target_chains``
            if every matching chain is listed there.
        target_chains (list[str] | None): Target chains; ``None`` uses every chain except the binder.
        distance_cutoff (float): CA-CA distance cutoff (Å) for interface contacts.
    """

    binder_chain: str | None = ConfigField(
        default=None,
        title="Binder Chain",
        description="Binder chain in the complex; None uses the chain matching the input, else the first non-target.",
    )
    target_chains: list[str] | None = ConfigField(
        default=None,
        title="Target Chains",
        description="Target chains in the attached complex; None uses every chain except the binder.",
    )
    distance_cutoff: float = ConfigField(
        default=8.0,
        gt=0.0,
        title="Distance Cutoff (Å)",
        description="CA-CA distance cutoff (Å) for interface contacts; 8.0 matches the published calibration.",
    )

    @model_validator(mode="after")
    def _validate_chains(self) -> "PDockQ2ConstraintConfig":
        """Reject an empty target list or a binder that is also a target."""
        if self.target_chains is not None:
            if not self.target_chains:
                raise ValueError("target_chains cannot be empty; use None for every other chain.")
            if self.binder_chain in self.target_chains:
                raise ValueError("binder_chain cannot also be a target chain.")
        return self


@constraint(
    key="pdockq2",
    label="pDockQ2 Interface",
    config=PDockQ2ConstraintConfig,
    description="Reward confident interfaces in an attached multi-chain complex (pDockQ2)",
    uses_gpu=False,
    tools_called=["pdockq2"],
    category="protein_structure",
    supported_sequence_types=["protein"],
    input_labels=[InputSlot(label="Structure Carrier", requires_structure=True)],
)
def pdockq2_constraint(
    input_sequences: list[tuple[Sequence, ...]],
    config: PDockQ2ConstraintConfig,
) -> list[ConstraintOutput]:
    """Score interface quality of the attached complex with pDockQ2 (score = 1 - pDockQ2).

    The attached structure needs pLDDT B-factors and the PAE matrix at
    ``metrics['pae']``, which predictors emit only with ``include_pae_matrix=True``: set it
    on the structure-predicting constraint's tool config, e.g. ``structure-plddt`` with
    ``{"structure_tool": "boltz2", "boltz2_config": {"include_pae_matrix": True}}``.
    Without it pDockQ2 raises ``structure.metrics['pae'] is missing``.

    Args:
        input_sequences (list[tuple[Sequence, ...]]): Per-proposal 1-tuples whose
            sequence carries an attached multi-chain ``Structure``.
        config (PDockQ2ConstraintConfig): Chain selection and contact cutoff.

    Returns:
        list[ConstraintOutput]: Per-proposal score in ``[0, 1]`` with ``pdockq2``
            / ``binder_chain`` / ``target_chains`` metadata.

    Raises:
        ValueError: If a proposal has no attached structure, a stale or unrelated one, fewer
            than two chains, no chain left for the binder, or no PAE matrix.

    Examples:
        >>> from proto_language.core import Constraint, Segment
        >>> binder = Segment(length=60, sequence_type="protein")
        >>> interface = Constraint(
        ...     inputs=[binder],
        ...     function=pdockq2_constraint,
        ...     function_config={"binder_chain": "A", "target_chains": ["B"]},
        ... )
    """
    if not input_sequences:
        return []
    pdockq2_config = PDockQ2Config(distance_cutoff=config.distance_cutoff)
    results: list[ConstraintOutput] = []
    for structure, matching in _attached(input_sequences, "pdockq2"):
        chain_ids = structure.get_chain_ids()
        if len(chain_ids) < 2:
            raise ValueError("pdockq2 requires an attached complex with at least two chains.")
        listed_targets = config.target_chains or []
        binder = config.binder_chain or next((c for c in [*matching, *chain_ids] if c not in listed_targets), None)
        if binder is None:
            raise ValueError(f"pdockq2: target_chains {listed_targets} leave no chain for the binder.")
        targets = config.target_chains or [c for c in chain_ids if c != binder]
        output = run_pdockq2(
            PDockQ2Input(
                structure=structure,
                binder_chain=SingleChainSelection(chain=binder),
                target_chains=ChainSelection(chains=targets),
            ),
            pdockq2_config,
        )
        pdockq2 = float(output.metrics.pdockq2)
        metadata: dict[str, Any] = {"pdockq2": pdockq2, "binder_chain": binder, "target_chains": targets}
        results.append(ConstraintOutput(score=min(MAX_ENERGY, max(MIN_ENERGY, 1.0 - pdockq2)), metadata=metadata))
    return results
