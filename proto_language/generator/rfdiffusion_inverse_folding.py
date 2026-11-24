"""Inverse-folding choice shared by the RFdiffusion backbone generators.

The monomer, motif-scaffold and binder generators diffuse backbones and then design each
backbone's sequence with one of four inverse-folding models. ``InverseFoldingChoiceConfig``
holds the ``inverse_folding`` selector and one nested config per model, defaulting the
selected one, and ``run_inverse_folding`` calls the matching tool, so the generators offer
the same models and dispatch them the same way.

Only LigandMPNN conditions on non-protein atoms (ligands, nucleotides, metals). ProteinMPNN
and ESM-IF1 read protein backbones, and Caliby's featurizer keeps only protein chains of at
least five residues, so with those three any DNA, RNA or ligand in the structure is ignored.

Examples:
    >>> InverseFoldingChoiceConfig(
    ...     inverse_folding="caliby"
    ... ).inverse_folding_config.__class__.__name__  # 'CalibySampleConfig'
"""

from typing import Any, Literal

from proto_tools import (
    CalibySampleConfig,
    CalibySampleInput,
    CalibyStructureInput,
    ESMIF1SampleConfig,
    InverseFoldingInput,
    InverseFoldingStructureInput,
    LigandMPNNSampleConfig,
    ProteinMPNNSampleConfig,
    run_caliby_sample,
    run_esm_if1_sample,
    run_ligandmpnn_sample,
    run_proteinmpnn_sample,
)
from pydantic import model_validator

from proto_language.utils.base import BaseConfig, ConfigField

InverseFoldingModel = Literal["proteinmpnn", "ligandmpnn", "esm-if1", "caliby"]
InverseFoldingToolConfig = ProteinMPNNSampleConfig | LigandMPNNSampleConfig | ESMIF1SampleConfig | CalibySampleConfig


class InverseFoldingChoiceConfig(BaseConfig):
    """The inverse-folding model selector and one nested config per model.

    Only the config matching ``inverse_folding`` is used, and it defaults to the tool's
    defaults when omitted. A generator sets ``seed`` on it at sample time and reads
    ``num_sequences_per_structure`` as the number of sequences designed per backbone.

    Attributes:
        inverse_folding (InverseFoldingModel): Sequence-design model: ``"proteinmpnn"``
            (default), ``"ligandmpnn"`` (also conditions on ligand, nucleotide and metal atoms),
            ``"esm-if1"`` (ProteinDPO weights by default) or ``"caliby"``.
        proteinmpnn_config (ProteinMPNNSampleConfig | None): Advanced ProteinMPNN settings;
            used when ``inverse_folding="proteinmpnn"``.
        ligandmpnn_config (LigandMPNNSampleConfig | None): Advanced LigandMPNN settings;
            used when ``inverse_folding="ligandmpnn"``.
        esm_if1_config (ESMIF1SampleConfig | None): Advanced ESM-IF1 settings, including
            ``weights_variant``; used when ``inverse_folding="esm-if1"``.
        caliby_config (CalibySampleConfig | None): Advanced Caliby settings; used when
            ``inverse_folding="caliby"``.
    """

    inverse_folding: InverseFoldingModel = ConfigField(
        default="proteinmpnn",
        title="Inverse Folding Model",
        description="Sequence-design model: 'proteinmpnn', 'ligandmpnn' (ligand/DNA-aware), 'esm-if1' or 'caliby'.",
    )
    proteinmpnn_config: ProteinMPNNSampleConfig | None = ConfigField(
        default=None,
        title="ProteinMPNN Config",
        description="Advanced ProteinMPNN settings; used when inverse_folding='proteinmpnn'.",
    )
    ligandmpnn_config: LigandMPNNSampleConfig | None = ConfigField(
        default=None,
        title="LigandMPNN Config",
        description="Advanced LigandMPNN settings; used when inverse_folding='ligandmpnn'.",
    )
    esm_if1_config: ESMIF1SampleConfig | None = ConfigField(
        default=None,
        title="ESM-IF1 Config",
        description="Advanced ESM-IF1/ProteinDPO settings; used when inverse_folding='esm-if1'.",
    )
    caliby_config: CalibySampleConfig | None = ConfigField(
        default=None,
        title="Caliby Config",
        description="Advanced Caliby settings; used when inverse_folding='caliby'.",
    )

    @model_validator(mode="after")
    def _default_inverse_folding_config(self) -> "InverseFoldingChoiceConfig":
        """Default the selected inverse-folding config when omitted."""
        if self.inverse_folding == "proteinmpnn" and self.proteinmpnn_config is None:
            self.proteinmpnn_config = ProteinMPNNSampleConfig()
        elif self.inverse_folding == "ligandmpnn" and self.ligandmpnn_config is None:
            self.ligandmpnn_config = LigandMPNNSampleConfig()
        elif self.inverse_folding == "esm-if1" and self.esm_if1_config is None:
            self.esm_if1_config = ESMIF1SampleConfig()
        elif self.inverse_folding == "caliby" and self.caliby_config is None:
            self.caliby_config = CalibySampleConfig()
        return self

    @property
    def inverse_folding_config(self) -> InverseFoldingToolConfig:
        """The nested config of the selected inverse-folding model."""
        selected = {
            "proteinmpnn": self.proteinmpnn_config,
            "ligandmpnn": self.ligandmpnn_config,
            "esm-if1": self.esm_if1_config,
            "caliby": self.caliby_config,
        }[self.inverse_folding]
        assert selected is not None  # noqa: S101 -- guaranteed by _default_inverse_folding_config
        return selected


def run_inverse_folding(
    config: InverseFoldingToolConfig, structure_inputs: list[InverseFoldingStructureInput]
) -> list[Any]:
    """Design sequences for every input with the tool ``config`` belongs to.

    Args:
        config (InverseFoldingToolConfig): The selected model's config, seed already set.
        structure_inputs (list[InverseFoldingStructureInput]): One input per backbone, carrying
            its chains to redesign and any fixed positions.

    Returns:
        list[Any]: One design set per input, in input order; each design exposes ``chains``,
            ``designed`` and ``metrics``.
    """
    if isinstance(config, CalibySampleConfig):
        caliby_inputs = [
            CalibyStructureInput(
                structure=inp.structure, chains_to_redesign=inp.chains_to_redesign, fixed_positions=inp.fixed_positions
            )
            for inp in structure_inputs
        ]
        return list(run_caliby_sample(inputs=CalibySampleInput(inputs=caliby_inputs), config=config).design_sets)
    inputs = InverseFoldingInput(inputs=structure_inputs)
    if isinstance(config, ESMIF1SampleConfig):
        return list(run_esm_if1_sample(inputs=inputs, config=config).design_sets)
    if isinstance(config, LigandMPNNSampleConfig):
        return list(run_ligandmpnn_sample(inputs=inputs, config=config).design_sets)
    return list(run_proteinmpnn_sample(inputs=inputs, config=config).design_sets)
