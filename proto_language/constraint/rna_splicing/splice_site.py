"""Score donor/acceptor splice sites with SpliceAI, SpliceAI2, or Pangolin.

Concatenates the input segments into one target, flanks it with optional
genomic context, predicts per-position splice probabilities with the selected
tool, and scores the requested donor/acceptor positions toward presence
(``direction="max"``) or absence (``direction="min"``).

Examples:
    >>> config = SpliceSiteConfig(splice_tool="spliceai", donor_pos=[100], acceptor_pos=[400])
    >>> config.splice_tool  # 'spliceai'
"""

import logging
from typing import Literal

import numpy as np
from proto_tools import (
    PANGOLIN_FLANK,
    SPLICEAI2_FLANK,
    PangolinPredictConfig,
    PangolinPredictInput,
    SpliceAI2PredictConfig,
    SpliceAI2PredictInput,
    SpliceAIPredictConfig,
    SpliceAIPredictInput,
    run_pangolin_predict,
    run_spliceai2_predict,
    run_spliceai_predict,
)
from pydantic import field_validator, model_validator
from typing_extensions import Self

from proto_language.constraint.constraint_registry import constraint
from proto_language.constraint.rna_splicing.splice_positions import as_position_list, peak_windows
from proto_language.core import ConstraintOutput, Sequence, return_invalid_dna_chars
from proto_language.utils.base import BaseConfig, ConfigField

logger = logging.getLogger(__name__)

SpliceTool = Literal["spliceai", "spliceai2", "pangolin"]


class SpliceSiteConfig(BaseConfig):
    """Configuration for the multi-tool splice-site constraint.

    Attributes:
        splice_tool (SpliceTool): Predictor: ``spliceai``, ``spliceai2``, or
            ``pangolin``. Pangolin predicts a single P(splice) per position, so
            donor and acceptor sites are both scored on that channel (tissue mean).
        donor_pos (list[int]): Zero-indexed donor position(s) in the concatenated target
            (context excluded); negative positions count from its end (``-1`` is the last
            base) and positions outside it raise. SpliceAI2 scores the donor at the intron's
            first base and the acceptor at its last base. The SpliceAI and Pangolin wrappers
            do not document their anchor base, so with ``peak_search_radius=0`` check
            positions (or use a radius of 1-2) when switching ``splice_tool``.
        acceptor_pos (list[int]): Zero-indexed acceptor position(s), indexed like ``donor_pos``.
        direction (Literal['max', 'min']): ``max`` rewards splice sites at the
            positions (presence); ``min`` penalizes them (absence).
        reduction (Literal['mean', 'worst']): Combine per-site penalties: ``mean`` averages
            every donor and acceptor site equally; ``worst`` takes the largest single-site
            penalty, so every site must satisfy the direction. Unlike
            ``splice-transformer-intron-boundary``'s ``min``, which takes the weaker of the
            donor-group and acceptor-group mean probabilities, ``worst`` acts per site.
        peak_search_radius (int): Max-probability window (+/- positions) around each
            site; 0 scores exactly at the requested index.
        left_context (str): Optional genomic DNA placed 5' of the target. SpliceAI and
            SpliceAI2 pad context internally; Pangolin context is N-padded to
            ``PANGOLIN_FLANK`` (5000 bp) per side. SpliceAI2 reads up to ``SPLICEAI2_FLANK``
            (65,536 bp) per side, was evaluated only with real flanking genome, and reads
            ``N`` as ``A``; a warning is logged when either context is shorter.
        right_context (str): Optional genomic DNA placed 3' of the target.
        spliceai_config (SpliceAIPredictConfig): Config used when ``splice_tool == "spliceai"``.
        spliceai2_config (SpliceAI2PredictConfig): Config used when ``splice_tool == "spliceai2"``.
        pangolin_config (PangolinPredictConfig): Config used when ``splice_tool == "pangolin"``.
    """

    splice_tool: SpliceTool = ConfigField(
        title="Splice Tool",
        default="spliceai",
        description="Splice-site predictor: 'spliceai', 'spliceai2', or 'pangolin'",
    )
    donor_pos: list[int] = ConfigField(
        title="Donor Position(s)",
        default_factory=list,
        description="0-indexed donor position(s) in the concatenated target; negatives count from its end",
    )
    acceptor_pos: list[int] = ConfigField(
        title="Acceptor Position(s)",
        default_factory=list,
        description="0-indexed acceptor position(s) in the concatenated target; negatives count from its end",
    )
    direction: Literal["max", "min"] = ConfigField(
        title="Direction",
        default="max",
        description="'max' rewards splice sites at the positions; 'min' penalizes them",
    )
    reduction: Literal["mean", "worst"] = ConfigField(
        title="Site Reduction",
        default="mean",
        description="Combine per-site penalties: 'mean' over all sites or 'worst' (largest penalty)",
    )
    peak_search_radius: int = ConfigField(
        title="Peak Search Radius",
        default=0,
        ge=0,
        description="Max probability within +/- this many positions of each site; 0 = exact index",
    )
    left_context: str = ConfigField(
        title="Left Context",
        default="",
        description="Genomic DNA 5' of the target; supply real flanks for spliceai2",
    )
    right_context: str = ConfigField(
        title="Right Context",
        default="",
        description="Genomic DNA 3' of the target; supply real flanks for spliceai2",
    )
    spliceai_config: SpliceAIPredictConfig = ConfigField(
        title="SpliceAI Config",
        default_factory=SpliceAIPredictConfig,
        description="SpliceAI prediction config (used when splice_tool='spliceai')",
    )
    spliceai2_config: SpliceAI2PredictConfig = ConfigField(
        title="SpliceAI2 Config",
        default_factory=SpliceAI2PredictConfig,
        description="SpliceAI2 prediction config (used when splice_tool='spliceai2')",
    )
    pangolin_config: PangolinPredictConfig = ConfigField(
        title="Pangolin Config",
        default_factory=PangolinPredictConfig,
        description="Pangolin prediction config (used when splice_tool='pangolin')",
    )

    convert_pos_to_list = field_validator("donor_pos", "acceptor_pos", mode="before")(as_position_list)

    @field_validator("left_context", "right_context")
    @classmethod
    def normalize_context(cls, v: str) -> str:
        """Uppercase context, strip whitespace, and require A/C/G/T/N."""
        v = "".join(v.upper().split())
        invalid = return_invalid_dna_chars(v, additional_valid_chars="N")
        if invalid:
            raise ValueError(f"Context has invalid nucleotide characters: {', '.join(sorted(invalid))}")
        return v

    @model_validator(mode="after")
    def validate_positions(self) -> Self:
        """Require at least one site position."""
        if not (self.donor_pos or self.acceptor_pos):
            raise ValueError("splice-site requires at least one donor_pos or acceptor_pos.")
        return self

    @model_validator(mode="after")
    def warn_short_spliceai2_context(self) -> Self:
        """Warn when SpliceAI2 will see unknown padding instead of real flanking genome."""
        if self.splice_tool == "spliceai2" and min(len(self.left_context), len(self.right_context)) < SPLICEAI2_FLANK:
            logger.warning(
                "splice-site: spliceai2 reads %d bp of context per side but got left=%d, right=%d bp; "
                "the rest is padded with unknown bases, unlike the real flanking genome it was evaluated on.",
                SPLICEAI2_FLANK,
                len(self.left_context),
                len(self.right_context),
            )
        return self


def _predict_donor_acceptor(full_seqs: list[str], config: SpliceSiteConfig) -> list[tuple[np.ndarray, np.ndarray]]:
    """Run the selected predictor; return per-sequence (donor, acceptor) probabilities over ``full_seqs``.

    For Pangolin, ``full_seqs`` must already carry ``PANGOLIN_FLANK`` bp per side; the
    returned arrays cover only the central (scored) positions.
    """
    if config.splice_tool == "spliceai":
        out = run_spliceai_predict(SpliceAIPredictInput(sequences=full_seqs), config.spliceai_config)
        arrays = [np.asarray(p, dtype=float) for p in out.predictions]
        # Channels are [neither, acceptor, donor].
        return [(a[:, 2], a[:, 1]) for a in arrays]
    if config.splice_tool == "spliceai2":
        out2 = run_spliceai2_predict(SpliceAI2PredictInput(sequences=full_seqs), config.spliceai2_config)
        return [
            (np.asarray(r.donor_probabilities, dtype=float), np.asarray(r.acceptor_probabilities, dtype=float))
            for r in out2.results
        ]
    out3 = run_pangolin_predict(PangolinPredictInput(sequences=full_seqs), config.pangolin_config)
    results = []
    for r in out3.results:
        splice_prob = np.asarray(r.scores, dtype=float).mean(axis=1)
        results.append((splice_prob, splice_prob))
    return results


@constraint(
    key="splice-site",
    label="Splice-site score (SpliceAI / SpliceAI2 / Pangolin)",
    config=SpliceSiteConfig,
    description="Score donor/acceptor splice-site presence or absence with SpliceAI, SpliceAI2, or Pangolin.",
    uses_gpu=True,
    tools_called=["spliceai-predict", "spliceai2-predict", "pangolin-predict"],
    category="rna_splicing",
    supported_sequence_types=["dna"],
    input_labels=None,
)
def splice_site_constraint(
    input_sequences: list[tuple[Sequence, ...]],
    config: SpliceSiteConfig,
) -> list[ConstraintOutput]:
    """Score requested donor/acceptor positions with the selected splice predictor.

    Each site's probability ``p`` (peak within ``peak_search_radius``) becomes a
    penalty ``1 - p`` (``direction="max"``) or ``p`` (``direction="min"``);
    penalties are combined by ``reduction``. Scores lie in ``[0, 1]``, lower is better.

    Args:
        input_sequences (list[tuple[Sequence, ...]]): Segment tuples, concatenated
            in order to form each target.
        config (SpliceSiteConfig): Constraint configuration.

    Returns:
        list[ConstraintOutput]: One result per input. ``metadata`` carries the tool,
            per-site ``donor_probs``/``acceptor_probs`` and ``direction``.
    """
    if not input_sequences:
        return []

    targets = ["".join(seq.sequence.upper() for seq in candidate) for candidate in input_sequences]
    # Resolve every site's peak-search rows up front so a bad position fails before inference.
    radius = config.peak_search_radius
    windows = [
        (peak_windows(config.donor_pos, radius, len(t)), peak_windows(config.acceptor_pos, radius, len(t)))
        for t in targets
    ]

    left, right = config.left_context, config.right_context
    if config.splice_tool == "pangolin":
        # Pangolin scores only positions with PANGOLIN_FLANK bp on both sides; N-pad the rest.
        left = "N" * max(0, PANGOLIN_FLANK - len(left)) + left
        right = right + "N" * max(0, PANGOLIN_FLANK - len(right))
        offset = len(left) - PANGOLIN_FLANK
    else:
        offset = len(left)

    tracks = _predict_donor_acceptor([left + target + right for target in targets], config)
    if len(tracks) != len(targets):
        raise ValueError(f"{config.splice_tool} returned {len(tracks)} predictions for {len(targets)} inputs.")

    results: list[ConstraintOutput] = []
    for target, (donor_windows, acceptor_windows), (donor_full, acceptor_full) in zip(
        targets, windows, tracks, strict=True
    ):
        donor_track = donor_full[offset : offset + len(target)]
        acceptor_track = acceptor_full[offset : offset + len(target)]
        if len(donor_track) != len(target) or len(acceptor_track) != len(target):
            raise ValueError(f"{config.splice_tool} output does not cover the {len(target)} bp target.")

        donor_probs = [float(donor_track[w].max()) for w in donor_windows]
        acceptor_probs = [float(acceptor_track[w].max()) for w in acceptor_windows]
        site_probs = donor_probs + acceptor_probs
        penalties = [1.0 - p if config.direction == "max" else p for p in site_probs]
        score = max(penalties) if config.reduction == "worst" else sum(penalties) / len(penalties)

        metadata = {
            "splice_tool": config.splice_tool,
            "direction": config.direction,
            "donor_pos": config.donor_pos,
            "acceptor_pos": config.acceptor_pos,
            "donor_probs": donor_probs,
            "acceptor_probs": acceptor_probs,
        }
        results.append(ConstraintOutput(score=score, metadata=metadata))

    return results
