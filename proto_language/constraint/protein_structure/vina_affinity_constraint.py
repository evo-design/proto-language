"""AutoDock Vina small-molecule docking constraint.

Docks one configured ligand into each proposal's structure with the proto-tools
``vina-docking`` tool and scores the best pose's Vina affinity (kcal/mol; more negative ranks
better). The score rises linearly from 0.0 at ``target_affinity`` to 1.0 at
``target_affinity + affinity_tolerance``, the same transform ``boltz2-affinity`` applies to its
predicted affinity. Vina scores rank poses within one receptor, ligand, box and scoring setup;
they are not calibrated binding free energies.

Unlike ``boltz2-affinity``, which takes the ligand as a ``ligand`` Segment and predicts the
complex, the ligand here is config: Vina docks into a given receptor rather than co-folding, so
the ligand is fixed across proposals, can come from a ``.smi``/``.sdf`` file, and stays out of
the chains ``structure_preparation`` builds. A path is read once at config time.

The receptor comes from ``structure_preparation``, as in ``metal3d-probability``. The search
box is fixed in the configured coordinate frame, so the prepared structures must share it: a
scaffold-based mode (``fampnn_pack_from_scaffold`` or ``ligandmpnn_pack_from_scaffold``) threads
each sequence onto the scaffold the box was defined on, and ``proposal_structure`` fits when
proposals carry structures in that frame (e.g. from a fixed-backbone redesign). Structures
predicted de novo sit in arbitrary frames; a box that encloses no receptor atom raises.
Threading keeps the scaffold's HETATM records, so strip waters and co-crystal ligands from it
or set ``vina_config.allow_bad_residues=True``, or Vina rejects the receptor. The packers do
not minimize, so a side-chain clash can be read as a bond and fail Vina's receptor preparation
whatever ``allow_bad_residues`` says. LigandMPNN packs side chains only with
``implementation="original"``; the default returns a backbone, which Vina either rejects or,
with ``allow_bad_residues=True``, docks with almost every residue dropped. The
``configured_structure`` mode docks into the same receptor for every proposal, so the score
does not depend on the sequence.

Examples:
    >>> from proto_language.constraint import ConstraintRegistry
    >>> from proto_language.core import Segment
    >>> protein = Segment(length=80, sequence_type="protein")
    >>> config = {"ligand": "c1ccccc1O", "search_box": {"center": (0, 0, 0), "size": (20, 20, 20)}}
    >>> c = ConstraintRegistry.create("vina-affinity", segments=[protein], config_dict=config)
    >>> c.function_config.target_affinity  # -10.0
"""

from proto_tools import (
    Fragment,
    Structure,
    VinaDockingConfig,
    VinaDockingInput,
    VinaReferenceLigandBox,
    VinaSearchBox,
    run_vina_docking,
)
from proto_tools.entities.ligands.ligands import read_ligand_file_smiles
from proto_tools.utils.file_inputs import LIGAND_FILES
from pydantic import field_validator

from proto_language.constraint.constraint_registry import constraint
from proto_language.constraint.protein_structure.structure_preparation import (
    StructurePreparationConfig,
    prepare_structures_for_proposals,
)
from proto_language.core import ConstraintOutput, Sequence
from proto_language.utils import MAX_ENERGY, MIN_ENERGY
from proto_language.utils.base import BaseConfig, ConfigField


class VinaAffinityConfig(BaseConfig):
    """Configuration for the AutoDock Vina docking-affinity constraint.

    Attributes:
        ligand (str): Ligand SMILES to dock. A path to a ``.smi``/``.sdf`` file (optionally
            gzipped) holding exactly one molecule is read into its SMILES at config time.
            Encode protonation and stereochemistry explicitly; Vina docks the graph as given.
        search_box (VinaSearchBox | VinaReferenceLigandBox): Explicit box (center and size in
            angstroms) or a box padded around a reference ligand, in the prepared structures'
            coordinate frame.
        target_affinity (float): Best-pose Vina affinity (kcal/mol) at or below which the score
            is 0.0. A design target, not a calibrated binding energy.
        affinity_tolerance (float): kcal/mol above ``target_affinity`` at which the score
            reaches 1.0; the defaults map 0 kcal/mol and above to 1.0.
        vina_config (VinaDockingConfig): Vina tool settings (scoring function, exhaustiveness,
            poses, CPU threads, ``allow_bad_residues``, seed).
        structure_preparation (StructurePreparationConfig): How to obtain each proposal's
            receptor structure; it must share the search box's coordinate frame.
    """

    ligand: str = ConfigField(
        title="Ligand",
        description="Ligand SMILES, or a path to a .smi/.sdf file holding one molecule (read into its SMILES).",
    )
    search_box: VinaSearchBox | VinaReferenceLigandBox = ConfigField(
        title="Search Box",
        description="Explicit box or reference-ligand box, in the prepared structures' frame.",
    )
    target_affinity: float = ConfigField(
        default=-10.0,
        title="Target Affinity (kcal/mol)",
        description="Best-pose Vina affinity (kcal/mol) at or below which the score is 0.",
    )
    affinity_tolerance: float = ConfigField(
        default=10.0,
        gt=0.0,
        title="Affinity Tolerance (kcal/mol)",
        description="kcal/mol above target_affinity at which the score reaches 1.0.",
    )
    vina_config: VinaDockingConfig = ConfigField(
        default_factory=VinaDockingConfig,
        title="Vina Config",
        description="AutoDock Vina tool configuration.",
    )
    structure_preparation: StructurePreparationConfig = ConfigField(
        default_factory=StructurePreparationConfig,
        title="Structure Preparation",
        description="How to obtain each proposal's receptor; must share the search box's frame.",
    )

    @field_validator("ligand")
    @classmethod
    def _resolve_ligand(cls, value: str) -> str:
        """Read a ligand file into its one molecule's SMILES, so every proposal docks the same graph."""
        path = LIGAND_FILES.resolve(value)
        if path is None:
            return value
        smiles = read_ligand_file_smiles(path)
        if len(smiles) != 1:
            raise ValueError(f"vina-affinity: ligand file {value!r} holds {len(smiles)} molecules, expected 1.")
        return smiles[0]


@constraint(
    key="vina-affinity",
    label="AutoDock Vina Affinity",
    config=VinaAffinityConfig,
    description="Dock a configured ligand into each proposal's structure and score Vina's best-pose affinity.",
    uses_gpu=False,  # Vina docks on CPU; only the optional packing structure_preparation modes call GPU tools
    tools_called=["fampnn-pack", "ligandmpnn-sample", "vina-docking"],
    category="protein_structure",
    supported_sequence_types=["protein"],
    input_labels=None,
)
def vina_affinity_constraint(
    input_sequences: list[tuple[Sequence, ...]], config: VinaAffinityConfig
) -> list[ConstraintOutput]:
    """Dock the configured ligand into each proposal's prepared structure with AutoDock Vina.

    Args:
        input_sequences (list[tuple[Sequence, ...]]): Per-proposal protein chain tuples.
        config (VinaAffinityConfig): Ligand, search box, affinity target and tolerance, and the
            Vina and structure-preparation settings.

    Returns:
        list[ConstraintOutput]: One per proposal. ``score`` is
            ``(affinity - target_affinity) / affinity_tolerance`` clipped to ``[0, 1]``, where
            ``affinity`` is the best pose's Vina score. ``metadata`` carries ``affinity``,
            ``pose_affinities`` (all returned poses, best first), ``best_pose_sdf`` and
            ``vina_seed``.

    Raises:
        ValueError: If the search box encloses no atom of a prepared structure.

    Examples:
        >>> from proto_language.core import Sequence
        >>> receptor = Structure.from_file("example_receptor_1iep.pdb")  # proto-tools Vina fixture
        >>> box = VinaSearchBox(center=(15.19, 53.9, 16.92), size=(20.0, 20.0, 20.0))
        >>> config = VinaAffinityConfig(ligand="c1ccccc1O", search_box=box)
        >>> out = vina_affinity_constraint([(Sequence("MKT", "protein", structure=receptor),)], config)
        >>> out[0].metadata["affinity"]  # best-pose Vina affinity in kcal/mol
    """
    structures = prepare_structures_for_proposals(input_sequences, config.structure_preparation)
    results = []
    for structure in structures:
        inputs = VinaDockingInput(
            receptor=structure, ligands=[Fragment(smiles=config.ligand)], search_box=config.search_box
        )
        _require_atoms_in_box(structure, inputs.resolved_search_box())
        output = run_vina_docking(inputs, config.vina_config)
        poses = output.results[0].poses
        affinity = float(poses[0].metrics["affinity"])
        score = (affinity - config.target_affinity) / config.affinity_tolerance
        results.append(
            ConstraintOutput(
                score=min(MAX_ENERGY, max(MIN_ENERGY, score)),
                metadata={
                    "affinity": affinity,
                    "pose_affinities": [float(pose.metrics["affinity"]) for pose in poses],
                    "best_pose_sdf": poses[0].sdf,
                    "vina_seed": output.results[0].seed,
                },
            )
        )
    return results


def _require_atoms_in_box(structure: Structure, box: VinaSearchBox) -> None:
    """Raise if no atom of ``structure`` lies inside ``box``, i.e. the frames do not match."""
    lower = [c - s / 2.0 for c, s in zip(box.center, box.size, strict=True)]
    upper = [c + s / 2.0 for c, s in zip(box.center, box.size, strict=True)]
    for chain in structure.gemmi_struct[0]:
        for residue in chain:
            for atom in residue:
                xyz = (atom.pos.x, atom.pos.y, atom.pos.z)
                if all(lo <= v <= hi for lo, v, hi in zip(lower, xyz, upper, strict=True)):
                    return
    raise ValueError(
        f"vina-affinity: search box (center {box.center}, size {box.size}) encloses no atom of the prepared "
        "structure; the box must be in the structure's coordinate frame (see structure_preparation)."
    )
