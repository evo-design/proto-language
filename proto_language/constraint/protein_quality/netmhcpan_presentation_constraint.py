"""MHC class I presentation (immunogenicity-risk) constraint backed by netMHCpan.

Each protein is scanned with the proto-tools ``netmhcpan-protein`` tool, which scores every
``peptide_lengths`` window against every allele in the configured panel and summarizes the
predictions per protein. The score is one of those summaries, both in ``[0, 1]`` with lower
meaning fewer predicted class I ligands:

- ``binding_propensity`` (default): the mean over window-allele pairs of a logistic in log
  %rank, 0.5 at ``weak_rank``. The tool's README recommends it as the optimization target
  because, unlike a binder count, it moves before a window crosses a threshold.
- ``strong_binder_fraction``: the fraction of window-allele pairs at or below ``strong_rank``
  (default 0.5 %rank).

%rank is a percentile against random natural peptides scored on the same allele, so about
``strong_rank / 100`` of random natural peptides are strong binders by construction: expect
small values and weight the constraint accordingly. Presentation is not immunogenicity;
processing, TAP transport and T-cell tolerance are not modelled.

netMHCpan is license-gated software that proto-tools cannot download. Without a local install
the tool call raises an error naming how to provision it (``netmhcpan/SETUP.md`` in
proto-tools), and this constraint lets it propagate.

Examples:
    >>> from proto_language.constraint import ConstraintRegistry
    >>> from proto_language.core import Segment
    >>> protein = Segment(length=80, sequence_type="protein")
    >>> c = ConstraintRegistry.create("netmhcpan-presentation", segments=[protein], config_dict={})
    >>> c.function_config.metric  # "binding_propensity"
"""

import logging
from typing import Literal

from proto_tools import NetMHCpanProteinConfig, NetMHCpanProteinInput, run_netmhcpan_protein

from proto_language.constraint.constraint_registry import constraint
from proto_language.core import PROTEIN_AMINO_ACIDS, ConstraintOutput, Sequence
from proto_language.utils import MAX_ENERGY
from proto_language.utils.base import BaseConfig, ConfigField

logger = logging.getLogger(__name__)


class NetMHCpanPresentationConfig(BaseConfig):
    """Configuration for the netMHCpan MHC class I presentation constraint.

    Attributes:
        metric (Literal['binding_propensity', 'strong_binder_fraction']): Per-protein netMHCpan
            summary used as the score; both lie in ``[0, 1]`` and lower is better.
        netmhcpan_config (NetMHCpanProteinConfig): netMHCpan protein-scan settings: the allele
            panel (default ``["HLA-A02:01"]``), ``peptide_lengths`` (default 8-11), the
            ``strong_rank``/``weak_rank`` %rank thresholds (0.5/2.0), and the install path.
    """

    metric: Literal["binding_propensity", "strong_binder_fraction"] = ConfigField(
        default="binding_propensity",
        title="Metric",
        description="netMHCpan summary scored: smooth binding_propensity or strong_binder_fraction.",
    )
    netmhcpan_config: NetMHCpanProteinConfig = ConfigField(
        default_factory=NetMHCpanProteinConfig,
        title="netMHCpan Config",
        description="netMHCpan protein-scan settings: alleles, peptide lengths, %rank thresholds.",
    )


@constraint(
    key="netmhcpan-presentation",
    label="netMHCpan MHC-I Presentation",
    config=NetMHCpanPresentationConfig,
    description="Penalize proteins with predicted MHC class I ligands across a netMHCpan allele panel.",
    tools_called=["netmhcpan-protein"],
    category="protein_quality",
    supported_sequence_types=["protein"],
)
def netmhcpan_presentation_constraint(
    input_sequences: list[tuple[Sequence, ...]], config: NetMHCpanPresentationConfig
) -> list[ConstraintOutput]:
    """Score each protein by its predicted MHC class I presentation across the allele panel.

    Args:
        input_sequences (list[tuple[Sequence, ...]]): One single-protein tuple per proposal.
        config (NetMHCpanPresentationConfig): Scored metric and netMHCpan scan settings.

    Returns:
        list[ConstraintOutput]: One per proposal. ``score`` is the configured metric in
            ``[0, 1]``, 0.0 when no window-allele pair is predicted to bind. ``metadata``
            carries netMHCpan's per-protein summaries (``binding_propensity``,
            ``strong_binder_count``, ``weak_binder_count``, ``strong_binder_fraction``,
            ``best_rank``, ``strong_binders_per_100_residues``, ``num_windows``) and
            ``strong_binders``, the strong-binder pairs (1-indexed ``position``) or ``None``.
            A proposal with a non-standard residue gets ``MAX_ENERGY`` and
            ``netmhcpan_presentation_error`` instead.

    Raises:
        ValueError: If netMHCpan returns a different number of scans than it was sent, or
            rejects a sequence shorter than the shortest peptide length.

    Examples:
        >>> from proto_language.core import Sequence
        >>> config = NetMHCpanPresentationConfig()
        >>> out = netmhcpan_presentation_constraint([(Sequence("MKTIIALSYIFCLVFA", "protein"),)], config)
        >>> out[0].metadata["strong_binder_count"]  # strong binders across the panel
    """
    sequences = [seq.sequence for (seq,) in input_sequences]
    # A non-standard residue is local to its proposal: score it worst and scan the rest in one batch
    errors: dict[int, ConstraintOutput] = {}
    for index, sequence in enumerate(sequences):
        invalid = sorted(set(sequence) - set(PROTEIN_AMINO_ACIDS))
        if invalid:
            message = f"non-standard residue(s) {invalid}; netMHCpan scores only the 20 standard amino acids"
            logger.warning("netmhcpan-presentation: proposal %d has %s", index, message)
            errors[index] = ConstraintOutput(score=MAX_ENERGY, metadata={"netmhcpan_presentation_error": message})
    clean = [sequence for index, sequence in enumerate(sequences) if index not in errors]

    scored = []
    if clean:
        output = run_netmhcpan_protein(inputs=NetMHCpanProteinInput(sequences=clean), config=config.netmhcpan_config)
        if len(output.results) != len(clean):
            raise ValueError(
                f"netmhcpan-presentation: netMHCpan returned {len(output.results)} scans for {len(clean)} proteins."
            )
        for scan in output.results:
            strong = [
                {"peptide": b.peptide, "position": b.position, "allele": b.allele, "rank_el": b.rank_el}
                for b in scan.bindings
                if b.binder_class == "strong"
            ]
            metadata = {
                key: scan[key]
                for key in (
                    "binding_propensity",
                    "strong_binder_count",
                    "weak_binder_count",
                    "strong_binder_fraction",
                    "best_rank",
                    "strong_binders_per_100_residues",
                )
            }
            metadata["num_windows"] = scan.num_windows
            metadata["strong_binders"] = strong or None
            scored.append(ConstraintOutput(score=float(scan[config.metric]), metadata=metadata))
    scored_iter = iter(scored)
    return [errors[index] if index in errors else next(scored_iter) for index in range(len(sequences))]
