"""Tests for the protein-DNA and protein-protein ipSAE interface constraints.

Covers config validation and the pure chain-layout / score-mapping helpers, the
active-tool-config PAE toggle, and the batched entry points with the structure
predictor and ipSAE tool mocked (no GPU or real prediction).
"""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
from proto_tools import BFactorType, Boltz2Config, ESMFold2Config, Structure
from proto_tools.tools.structure_scoring.ipsae.ipsae_scoring import (
    ChainPairScores,
    IPSAEMetrics,
    IPSAEScoringOutput,
)
from pydantic import ValidationError

from proto_language.constraint.constraint_registry import ConstraintRegistry
from proto_language.constraint.protein_structure.ipsae_constraint import (
    ProteinDNAIpsaeConfig,
    ProteinProteinIpsaeConfig,
    _build_chain_layout,
    _ipsae_score,
    _reverse_complement,
    _tool_config_with_pae,
    protein_dna_ipsae_constraint,
    protein_protein_ipsae_constraint,
)
from proto_language.core import Segment, Sequence
from proto_language.utils import MAX_ENERGY, MIN_ENERGY

# ============================================================================
# Config validation
# ============================================================================


def test_config_defaults():
    config = ProteinDNAIpsaeConfig()
    assert config.num_protein_copies == 2
    assert config.desired_ipsae == 0.5
    assert config.include_reverse_complement is True
    assert config.pae_cutoff == 10.0
    assert config.distance_cutoff == 10.0


def test_config_rejects_zero_protein_copies():
    with pytest.raises(ValueError):
        ProteinDNAIpsaeConfig(num_protein_copies=0)


@pytest.mark.parametrize("desired", [0.0, -0.1])
def test_config_rejects_non_positive_desired_ipsae(desired):
    with pytest.raises(ValueError):
        ProteinDNAIpsaeConfig(desired_ipsae=desired)


@pytest.mark.parametrize("field", ["pae_cutoff", "distance_cutoff"])
def test_config_rejects_non_positive_cutoffs(field):
    with pytest.raises(ValueError):
        ProteinDNAIpsaeConfig(**{field: 0.0})


# ============================================================================
# _reverse_complement
# ============================================================================


def test_reverse_complement():
    assert _reverse_complement("ACGT") == "ACGT"
    assert _reverse_complement("AAAA") == "TTTT"
    assert _reverse_complement("atcg") == "CGAT"


# ============================================================================
# _build_chain_layout
# ============================================================================


def test_build_chain_layout_duplicates_protein_to_copies():
    config = ProteinDNAIpsaeConfig(num_protein_copies=2, include_reverse_complement=False)
    candidate = (Sequence("MKTAYIAK", "protein"), Sequence("ACGTACGT", "dna"))
    chains, protein_indices, dna_indices = _build_chain_layout(candidate, config, 0)

    assert protein_indices == [0, 1]
    assert dna_indices == [2]
    assert len(chains) == 3
    assert chains[0]["sequence"] == chains[1]["sequence"] == "MKTAYIAK"
    assert chains[0]["entity_type"] == "protein"
    assert chains[2]["entity_type"] == "dna"


def test_build_chain_layout_adds_reverse_complement():
    config = ProteinDNAIpsaeConfig(num_protein_copies=1, include_reverse_complement=True)
    candidate = (Sequence("MKTAYIAK", "protein"), Sequence("ACGT", "dna"))
    chains, protein_indices, dna_indices = _build_chain_layout(candidate, config, 0)

    assert protein_indices == [0]
    assert dna_indices == [1, 2]
    assert chains[2]["sequence"] == _reverse_complement("ACGT")


def test_build_chain_layout_no_reverse_complement_when_two_dna():
    config = ProteinDNAIpsaeConfig(num_protein_copies=1, include_reverse_complement=True)
    candidate = (
        Sequence("MKTAYIAK", "protein"),
        Sequence("ACGT", "dna"),
        Sequence("TTTT", "dna"),
    )
    chains, _protein_indices, dna_indices = _build_chain_layout(candidate, config, 0)
    assert dna_indices == [1, 2]
    assert len(chains) == 3


def test_build_chain_layout_requires_protein():
    config = ProteinDNAIpsaeConfig()
    with pytest.raises(ValueError, match="at least one protein"):
        _build_chain_layout((Sequence("ACGT", "dna"),), config, 0)


def test_build_chain_layout_requires_dna():
    config = ProteinDNAIpsaeConfig()
    with pytest.raises(ValueError, match="at least one DNA"):
        _build_chain_layout((Sequence("MKTAYIAK", "protein"),), config, 0)


# ============================================================================
# _ipsae_score
# ============================================================================


def test_ipsae_score_best_when_at_or_above_desired():
    assert _ipsae_score(0.5, 0.5) == pytest.approx(MIN_ENERGY)
    assert _ipsae_score(0.8, 0.5) == pytest.approx(MIN_ENERGY)


def test_ipsae_score_worst_when_zero():
    assert _ipsae_score(0.0, 0.5) == pytest.approx(MAX_ENERGY)


def test_ipsae_score_linear_interpolation():
    # halfway to desired -> halfway cost.
    assert _ipsae_score(0.25, 0.5) == pytest.approx(0.5)


# ============================================================================
# _tool_config_with_pae
# ============================================================================


def test_tool_config_with_pae_enables_matrix_on_boltz2():
    config = ProteinDNAIpsaeConfig(structure_tool="boltz2")
    tool_config = _tool_config_with_pae(config)
    assert tool_config.include_pae_matrix is True
    # The original config field is left untouched (model_copy returns a new object).
    assert config.boltz2_config.include_pae_matrix is False


def test_tool_config_with_pae_enables_matrix_on_alphafold3():
    config = ProteinDNAIpsaeConfig(structure_tool="alphafold3")
    tool_config = _tool_config_with_pae(config)
    assert tool_config.include_pae_matrix is True


# ============================================================================
# Config tool default (must be DNA-capable; esmfold cannot fold DNA)
# ============================================================================


def test_config_default_tool_is_dna_capable():
    assert ProteinDNAIpsaeConfig().structure_tool == "alphafold3"


# ============================================================================
# protein_dna_ipsae_constraint entry point (predictor + ipSAE tool mocked)
# ============================================================================

_PREDICT = "proto_language.constraint.protein_structure.ipsae_constraint.predict_structures"
_SCORE = "proto_language.constraint.protein_structure.ipsae_constraint.run_ipsae_scoring"


def _two_chain_structure(*, with_pae: bool) -> Structure:
    """Build a CA-only protein(A)+DNA(B) complex with pLDDT B-factors and a PAE matrix."""
    lines = [
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 90.00           C  ",
        "ATOM      2  CA  ALA A   2       3.800   0.000   0.000  1.00 90.00           C  ",
        "ATOM      3  P    DA B   1      10.000   0.000   0.000  1.00 90.00           P  ",
        "ATOM      4  P    DA B   2      13.800   0.000   0.000  1.00 90.00           P  ",
        "END",
    ]
    metrics = {"pae": [[0.0] * 4 for _ in range(4)]} if with_pae else {}
    return Structure(
        structure="\n".join(lines),
        structure_format="pdb",
        b_factor_type=BFactorType.PLDDT,
        metrics=metrics,
    )


def _ipsae_output(value):
    """Mimic an IPSAEScoringOutput exposing ``metrics.primary_value``."""
    return SimpleNamespace(metrics=SimpleNamespace(primary_value=value))


@pytest.mark.parametrize(
    "ipsae,expected",
    [(0.8, MIN_ENERGY), (0.25, 0.5), (0.0, MAX_ENERGY)],
)
def test_constraint_scores_ipsae_direction(ipsae, expected):
    """Higher ipSAE yields a lower (better) cost; desired_ipsae=0.5 anchors the mapping."""
    config = ProteinDNAIpsaeConfig(num_protein_copies=1, include_reverse_complement=False)
    proposals = [(Sequence("MKTAYIAK", "protein"), Sequence("ACGT", "dna"))]

    with patch(_PREDICT) as mock_predict, patch(_SCORE) as mock_score:
        mock_predict.return_value = SimpleNamespace(structures=[_two_chain_structure(with_pae=True)])
        mock_score.return_value = _ipsae_output(ipsae)
        [result] = protein_dna_ipsae_constraint(proposals, config)

    assert result.score == pytest.approx(expected)
    assert result.metadata["ipsae"] == ipsae
    assert mock_predict.call_args[0][1] == "alphafold3"


def test_constraint_pae_missing_soft_fails(caplog):
    """A predictor that omits the PAE matrix soft-fails that candidate at MAX_ENERGY."""
    config = ProteinDNAIpsaeConfig(num_protein_copies=1, include_reverse_complement=False)
    proposals = [(Sequence("MKTAYIAK", "protein"), Sequence("ACGT", "dna"))]

    with patch(_PREDICT) as mock_predict, patch(_SCORE) as mock_score:
        mock_predict.return_value = SimpleNamespace(structures=[_two_chain_structure(with_pae=False)])
        with caplog.at_level("WARNING", logger="proto_language.constraint.protein_structure.ipsae_constraint"):
            [result] = protein_dna_ipsae_constraint(proposals, config)

    assert result.score == MAX_ENERGY
    assert result.metadata["ipsae_error"] == "pae matrix unavailable"
    assert "PAE matrix unavailable" in caplog.text
    mock_score.assert_not_called()


# ============================================================================
# protein_protein_ipsae_constraint (predictor + ipSAE tool mocked)
# ============================================================================


def _protein_complex(chain_ids: str, *, with_pae: bool = True) -> Structure:
    """Build a CA-only protein complex, two residues per chain, with pLDDT B-factors and a PAE matrix."""
    lines, n = [], 0
    for chain in chain_ids:
        for resnum in (1, 2):
            n += 1
            lines.append(
                f"ATOM  {n:5d}  CA  ALA {chain}{resnum:4d}    {3.8 * n:8.3f}   0.000   0.000  1.00 90.00           C  "
            )
    lines.append("END")
    metrics = {"pae": [[0.0] * n for _ in range(n)]} if with_pae else {}
    return Structure(
        structure="\n".join(lines), structure_format="pdb", b_factor_type=BFactorType.PLDDT, metrics=metrics
    )


def _pp_ipsae_output(directional: dict[tuple[str, str], float], headline: float | None = None) -> IPSAEScoringOutput:
    """Mimic the ipsae-scoring output: one ``asym`` row per direction; headline is the max unless given."""
    rows = [
        ChainPairScores(
            chain1=c1,
            chain2=c2,
            pair_type="asym",
            ipsae=value,
            ipsae_d0chn=0.0,
            ipsae_d0dom=0.0,
            iptm_af=-1.0,
            iptm_d0chn=0.0,
            pdockq=0.0,
            pdockq2=0.0,
            lis=0.0,
        )
        for (c1, c2), value in directional.items()
    ]
    top = max(directional.values()) if headline is None else headline
    metrics = IPSAEMetrics(ipsae=top, pdockq2=0.0, lis=0.0, pdockq=0.0, iptm_d0chn=0.0, chain_pair_results=rows)
    return IPSAEScoringOutput(metrics=metrics)


def _run_pp(config, proposals, structure, ipsae_output):
    with patch(_PREDICT) as mock_predict, patch(_SCORE) as mock_score:
        mock_predict.return_value = SimpleNamespace(structures=[structure])
        mock_score.return_value = ipsae_output
        results = protein_protein_ipsae_constraint(proposals, config)
    return results, mock_predict, mock_score


_BINDER_TARGET = [(Sequence("MKTAYIAK", "protein"), Sequence("GSHMLEDP", "protein"))]


@pytest.mark.parametrize(
    "tool,reason",
    [
        ("esmfold", "includes the inter-chain linker"),
        ("alphafold2_binder", "not a predict_structures predictor"),
        ("rf3", "emits no per-token PAE matrix"),
    ],
)
def test_pp_config_refuses_predictors_without_aligned_pae(tool, reason):
    with pytest.raises(ValidationError, match=reason):
        ProteinProteinIpsaeConfig(structure_tool=tool)


@pytest.mark.parametrize(
    "direction,expected_ipsae",
    [("max", 0.4), ("min", 0.2), ("binder_to_target", 0.2), ("target_to_binder", 0.4)],
)
def test_pp_constraint_scores_selected_direction(direction, expected_ipsae):
    """The asym row (A, B) is binder-to-target, (B, A) target-to-binder; desired_ipsae=0.5 anchors the cost."""
    config = ProteinProteinIpsaeConfig(structure_tool="boltz2", ipsae_direction=direction)
    [result], _, _ = _run_pp(
        config, _BINDER_TARGET, _protein_complex("AB"), _pp_ipsae_output({("A", "B"): 0.2, ("B", "A"): 0.4})
    )

    assert result.metadata["ipsae"] == expected_ipsae
    assert result.metadata["ipsae_binder_to_target"] == 0.2
    assert result.metadata["ipsae_target_to_binder"] == 0.4
    assert result.score == pytest.approx((0.5 - expected_ipsae) / 0.5)


@pytest.mark.parametrize(
    "structure_tool,resolved,config_class",
    [("auto", "esmfold2", ESMFold2Config), ("boltz2", "boltz2", Boltz2Config)],
)
def test_pp_constraint_folds_binder_first_and_picks_best_target(structure_tool, resolved, config_class):
    """First input is the binder chain, the rest are targets; the PAE matrix is requested from the resolved tool."""
    config = ProteinProteinIpsaeConfig(structure_tool=structure_tool)
    proposals = [(Sequence("MKTAYIAK", "protein"), Sequence("GSHMLEDP", "protein"), Sequence("PEPTIDEK", "protein"))]
    directional = {("A", "B"): 0.1, ("B", "A"): 0.2, ("A", "C"): 0.3, ("C", "A"): 0.6}
    [result], mock_predict, mock_score = _run_pp(
        config, proposals, _protein_complex("ABC"), _pp_ipsae_output(directional)
    )

    [complex_], tool, tool_config = mock_predict.call_args[0][:3]
    assert [(c.sequence, c.entity_type) for c in complex_.chains] == [
        ("MKTAYIAK", "protein"),
        ("GSHMLEDP", "protein"),
        ("PEPTIDEK", "protein"),
    ]
    assert tool == resolved
    assert isinstance(tool_config, config_class) and tool_config.include_pae_matrix is True
    ipsae_input = mock_score.call_args[0][0]
    assert ipsae_input.binder_chain.chain == "A"
    assert list(ipsae_input.target_chains.chains) == ["B", "C"]
    assert result.metadata["binder_chain"] == "A"
    assert result.metadata["target_chains"] == ["B", "C"]
    assert result.metadata["ipsae_target_chain"] == "C"
    assert result.metadata["ipsae"] == 0.6
    assert result.metadata["structure_tool"] == resolved
    assert result.structures[0] is not None and result.structures[1:] == (None, None)


def test_pp_constraint_raises_without_pae_matrix():
    config = ProteinProteinIpsaeConfig(structure_tool="boltz2")
    with pytest.raises(RuntimeError, match="no PAE matrix"):
        _run_pp(config, _BINDER_TARGET, _protein_complex("AB", with_pae=False), None)


@pytest.mark.parametrize(
    "ipsae_output,match",
    [
        (_pp_ipsae_output({("A", "B"): 0.2}), "no asym rows"),
        (_pp_ipsae_output({("A", "B"): 0.2, ("B", "A"): 0.4}, headline=0.9), "tool reports 0.900000"),
    ],
)
def test_pp_constraint_rejects_inconsistent_ipsae_rows(ipsae_output, match):
    """A missing direction, or rows whose max is not the tool's headline ipSAE, mean the rows were misread."""
    config = ProteinProteinIpsaeConfig(structure_tool="boltz2")
    with pytest.raises(RuntimeError, match=match):
        _run_pp(config, _BINDER_TARGET, _protein_complex("AB"), ipsae_output)


def test_pp_constraint_needs_binder_and_target():
    with patch(_PREDICT) as mock_predict, pytest.raises(ValueError, match="binder and at least one target"):
        protein_protein_ipsae_constraint([(Sequence("MKTAYIAK", "protein"),)], ProteinProteinIpsaeConfig())
    mock_predict.assert_not_called()


def test_pp_constraint_rejects_nucleic_acid_inputs():
    with pytest.raises(TypeError, match="does not support sequence type"):
        ConstraintRegistry.create(
            key="protein-protein-ipsae",
            segments=[Segment(length=8, sequence_type="protein"), Segment(length=8, sequence_type="dna")],
            config_dict={},
        )
