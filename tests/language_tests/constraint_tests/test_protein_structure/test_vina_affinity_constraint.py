"""Tests for the AutoDock Vina docking-affinity constraint with the tool mocked."""

from typing import Any
from unittest.mock import patch

import pytest
from proto_tools import (
    Structure,
    VinaDockingOutput,
    VinaDockingPose,
    VinaDockingPoseMetrics,
    VinaLigandResult,
    VinaSearchBox,
)
from proto_tools.utils import ToolInstance

from proto_language.constraint import ConstraintRegistry
from proto_language.constraint.protein_structure.vina_affinity_constraint import (
    VinaAffinityConfig,
    vina_affinity_constraint,
)
from proto_language.core import Segment, Sequence

_PATCH = "proto_language.constraint.protein_structure.vina_affinity_constraint.run_vina_docking"
# Encloses the conftest sample PDB, whose atoms sit within x, y in [0, 15].
_BOX = VinaSearchBox(center=(5.0, 5.0, 0.0), size=(20.0, 20.0, 20.0))


def _pose(rank: int, affinity: float) -> VinaDockingPose:
    return VinaDockingPose(
        rank=rank,
        metrics=VinaDockingPoseMetrics(affinity=affinity, rmsd_lower_bound=0.0, rmsd_upper_bound=0.0),
        sdf=f"pose{rank}\n$$$$\n",
        pdbqt=f"MODEL {rank}\nENDMDL\n",
    )


def _output(*affinities: float) -> VinaDockingOutput:
    result = VinaLigandResult(
        smiles="Oc1ccccc1",
        seed=7,
        poses=[_pose(rank, affinity) for rank, affinity in enumerate(affinities, start=1)],
        poses_sdf="x",
        poses_pdbqt="x",
    )
    return VinaDockingOutput(
        tool_id="vina-docking",
        execution_time=0.0,
        success=True,
        results=[result],
        seed=7,
        search_box=_BOX,
        scoring_function="vina",
    )


def _proposal(pdb_path: str) -> list[tuple[Sequence, ...]]:
    return [(Sequence("AGSVL", "protein", structure=Structure.from_file(pdb_path)),)]


class TestVinaAffinityConstraint:
    """Score transform, receptor/box checks and ligand handling of ``vina-affinity``."""

    @pytest.mark.parametrize(
        ("target", "tolerance", "expected"),
        [
            (-10.0, 10.0, 0.2),  # (-8 + 10) / 10
            (-6.0, 10.0, 0.0),  # better than target clips to 0
            (-12.0, 2.0, 1.0),  # past tolerance clips to 1
        ],
    )
    def test_score_maps_best_pose_affinity(self, temp_pdb_file, target, tolerance, expected) -> None:
        """The best pose's kcal/mol affinity is scored linearly between target and tolerance."""
        config = VinaAffinityConfig(
            ligand="Oc1ccccc1", search_box=_BOX, target_affinity=target, affinity_tolerance=tolerance
        )
        with patch(_PATCH, return_value=_output(-8.0, -7.5)) as mock_run:
            out = vina_affinity_constraint(_proposal(temp_pdb_file), config)

        assert out[0].score == pytest.approx(expected)
        assert out[0].metadata["affinity"] == pytest.approx(-8.0)
        assert out[0].metadata["pose_affinities"] == [-8.0, -7.5]
        assert out[0].metadata["best_pose_sdf"] == "pose1\n$$$$\n"
        inputs = mock_run.call_args.args[0]
        assert [ligand.smiles for ligand in inputs.ligands] == ["Oc1ccccc1"]
        assert inputs.receptor.get_chain_ids() == ["A"]

    @pytest.mark.parametrize(
        ("program_seed", "vina_seed"),
        [(12345, 12345), (2**31 + 5, 6), (2**32 - 1, 1), (0, 2**31 - 1)],
    )
    def test_program_seed_reaches_vina_in_its_seed_range(
        self, temp_pdb_file, monkeypatch: pytest.MonkeyPatch, program_seed: int, vina_seed: int
    ) -> None:
        """Any program-derived seed in [0, 2**32) seeds the real wrapper, which folds it into Vina's [1, 2**31)."""
        dispatched: dict[str, Any] = {}

        def fake_dispatch(cls: type[ToolInstance], toolkit: str, input_dict: dict[str, Any], **kwargs: Any) -> Any:
            dispatched.update(input_dict["config"])
            pose = {"rank": 1, "affinity": -8.0, "rmsd_lower_bound": 0.0, "rmsd_upper_bound": 0.0}
            pose |= {"sdf": "pose1\n$$$$\n", "pdbqt": "MODEL 1\nENDMDL\n"}
            result = {"smiles": "Oc1ccccc1", "seed": input_dict["config"]["seed"], "poses": [pose]}
            result |= {"poses_sdf": "x", "poses_pdbqt": "x", "ligand_preparation": {}}
            return {"results": [result], "seed": input_dict["config"]["seed"]}

        monkeypatch.setattr(ToolInstance, "dispatch", classmethod(fake_dispatch))
        constraint = ConstraintRegistry.create(
            "vina-affinity",
            segments=[Segment(sequence="AGSVL", sequence_type="protein")],
            config_dict={"ligand": "Oc1ccccc1", "search_box": _BOX.model_dump()},
        )
        constraint._set_program_seed(program_seed)
        assert constraint.function_config.vina_config.seed == program_seed

        out = vina_affinity_constraint(_proposal(temp_pdb_file), constraint.function_config)

        assert dispatched["seed"] == vina_seed
        assert out[0].metadata["vina_seed"] == vina_seed

    def test_box_outside_the_structure_raises_before_docking(self, temp_pdb_file) -> None:
        """A box in another coordinate frame fails loudly instead of docking into empty space."""
        far_box = VinaSearchBox(center=(100.0, 100.0, 100.0), size=(20.0, 20.0, 20.0))
        config = VinaAffinityConfig(ligand="Oc1ccccc1", search_box=far_box)
        with patch(_PATCH) as mock_run, pytest.raises(ValueError, match="encloses no atom"):
            vina_affinity_constraint(_proposal(temp_pdb_file), config)
        mock_run.assert_not_called()

    def test_single_molecule_ligand_file_is_read_into_its_smiles(self, temp_pdb_file, tmp_path) -> None:
        """A one-molecule file is resolved once at config time and docked as that SMILES."""
        smi = tmp_path / "ligand.smi"
        smi.write_text("Oc1ccccc1 phenol\n")
        config = VinaAffinityConfig(ligand=str(smi), search_box=_BOX)
        assert config.ligand == "Oc1ccccc1"
        with patch(_PATCH, return_value=_output(-8.0)) as mock_run:
            vina_affinity_constraint(_proposal(temp_pdb_file), config)
        assert [ligand.smiles for ligand in mock_run.call_args.args[0].ligands] == ["Oc1ccccc1"]

    def test_multi_molecule_ligand_file_is_a_config_error(self, tmp_path) -> None:
        """The constraint docks one ligand, so a file holding several molecules fails at config time."""
        smi = tmp_path / "ligands.smi"
        smi.write_text("Oc1ccccc1 phenol\nCCO ethanol\n")
        with pytest.raises(ValueError, match="holds 2 molecules"):
            VinaAffinityConfig(ligand=str(smi), search_box=_BOX)

    def test_rejects_dna(self) -> None:
        """Only proteins are docked into."""
        segment = Segment(sequence="ATGCATGCATGC", sequence_type="dna")
        config = {"ligand": "Oc1ccccc1", "search_box": _BOX.model_dump()}
        with pytest.raises(TypeError, match="does not support sequence type"):
            ConstraintRegistry.create("vina-affinity", segments=[segment], config_dict=config)

    def test_rejects_nonpositive_tolerance(self) -> None:
        """affinity_tolerance must be positive."""
        segment = Segment(sequence="AGSVL", sequence_type="protein")
        config = {"ligand": "Oc1ccccc1", "search_box": _BOX.model_dump(), "affinity_tolerance": 0.0}
        with pytest.raises(ValueError, match="affinity_tolerance"):
            ConstraintRegistry.create("vina-affinity", segments=[segment], config_dict=config)
