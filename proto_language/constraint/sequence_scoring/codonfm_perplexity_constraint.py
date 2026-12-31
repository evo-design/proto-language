"""CodonFM coding-sequence perplexity constraint (dual-mode: discrete scoring + gradient).

Takes one DNA coding ``Segment`` (length a multiple of 3, read in frame from the first
nucleotide) and scores it by CodonFM (Encodon) codon-level masked pseudo-log-likelihood.
The score is mean negative log-likelihood per codon (lower is more natural); perplexity is
reported in metadata as ``exp(mean_nll)``. The gradient mode maps ``(L, 4)`` nucleotide logits
to ``(L/3, 64)`` codon logits by summing the three per-position logits of each codon (so the
codon softmax is the product of nucleotide softmaxes) and maps the codon gradient back exactly.

Examples:
    >>> from proto_language.core import Constraint, Segment
    >>> seg = Segment(sequence="ATG" * 10, sequence_type="dna")
    >>> c = Constraint(
    ...     inputs=[seg],
    ...     function=codonfm_perplexity_constraint,
    ...     function_config={"model_checkpoint": "encodon_80m", "temperature": 1.0},
    ... )
    >>> scores = c.evaluate()  # list[float]; mean NLL per codon, lower = more natural
"""

from typing import Any

import numpy as np
from proto_tools.tools.masked_models.codonfm.codonfm_gradient import (
    CodonFMGradientConfig,
    CodonFMGradientInput,
    run_codonfm_gradient,
)
from proto_tools.tools.masked_models.codonfm.shared_data_models import (
    CODONFM_CODON_VOCAB,
    CodonFMCheckpoint,
    CodonSequenceLogits,
    one_hot_codon_logits,
)

from proto_language.constraint.constraint_registry import InputSlot, constraint
from proto_language.core import ConstraintOutput, Sequence
from proto_language.core.constraint import GradientConstraintOutput
from proto_language.utils.base import BaseConfig, ConfigField


class CodonFMPerplexityConfig(BaseConfig):
    """Configuration for CodonFM perplexity scoring (forward + gradient).

    Attributes:
        model_checkpoint (CodonFMCheckpoint): Encodon checkpoint to use.
        temperature (float): Softmax temperature for CodonFM. Required, no default.
        use_ste (bool): Use straight-through estimation: a hard one-hot forward
            pass with gradients through soft probabilities.
        device (str): Device for CodonFM execution, for example ``"cuda"``.
        batch_size (int | None): Codon positions per CodonFM forward pass. ``None``
            selects the proto-tools backend default.
    """

    model_checkpoint: CodonFMCheckpoint = ConfigField(
        default="encodon_80m",
        title="Model Checkpoint",
        description="Encodon checkpoint to use",
    )
    temperature: float = ConfigField(
        title="CodonFM Temperature",
        gt=0.0,
        description="Softmax temperature for CodonFM (fixed for this constraint).",
    )
    use_ste: bool = ConfigField(
        default=True,
        title="Straight-Through Estimator",
        description="Hard one-hot forward pass with soft-probability gradients.",
    )
    device: str = ConfigField(
        default="cuda",
        title="Device",
        description="Device for CodonFM execution, e.g. 'cuda' or 'cuda:0'.",
    )
    batch_size: int | None = ConfigField(
        default=None,
        title="PLL Batch Size",
        description="Codon positions per CodonFM forward pass. Lower if OOM, higher for throughput.",
        gt=0,
    )


# (3, 64, 4) one-hot of each codon position's nucleotide, in CodonFM's codon vocabulary order.
_CODON_NT = np.array([[[float(codon[p] == nt) for nt in "ACGT"] for codon in CODONFM_CODON_VOCAB] for p in range(3)])


def _tool_config(config: CodonFMPerplexityConfig, *, compute_gradient: bool) -> CodonFMGradientConfig:
    """Build the CodonFM gradient-tool config."""
    # dict[str, Any], not dict[str, int]: unpacking into the config would otherwise be checked
    # against every remaining field, including proto-tools' ``backend: str | None``.
    batch_size: dict[str, Any] = {} if config.batch_size is None else {"batch_size": config.batch_size}
    return CodonFMGradientConfig(
        model_checkpoint=config.model_checkpoint,
        hard=1.0 if config.use_ste else 0.0,
        compute_gradient=compute_gradient,
        device=config.device,
        **batch_size,
    )


def _check_frame(length: int) -> None:
    """Raise unless ``length`` is a whole number of codons."""
    if length == 0 or length % 3:
        raise ValueError(f"codonfm-perplexity requires a coding sequence length that is a multiple of 3, got {length}.")


def _codonfm_metadata(nll: float, metrics: dict[str, Any], config: CodonFMPerplexityConfig) -> dict[str, Any]:
    """Return normalized CodonFM metadata while preserving backend metrics."""
    return {
        **metrics,
        "codonfm_nll": nll,
        "codonfm_perplexity": float(np.exp(nll)),
        "codonfm_model_checkpoint": config.model_checkpoint,
    }


def codonfm_perplexity_gradient_backward(
    input_sequences: list[tuple[Sequence, ...]],
    *,
    config: CodonFMPerplexityConfig,
    **kwargs: Any,  # noqa: ARG001
) -> list[GradientConstraintOutput]:
    """Compute CodonFM mean-NLL gradients w.r.t. ``(L, 4)`` nucleotide logits."""
    if not input_sequences:
        return []
    codon_logits: list[list[list[float]]] = []
    for (cds,) in input_sequences:
        nt_logits = cds.logits
        assert nt_logits is not None  # noqa: S101 -- input slot validation guarantees logits
        _check_frame(nt_logits.shape[0])
        x = np.asarray(nt_logits, dtype=np.float64).reshape(-1, 3, 4)
        # Codon logit = sum of its three nucleotide logits, (n, 64).
        codon_logits.append(np.einsum("npk,pck->nc", x, _CODON_NT).tolist())

    tool_results = run_codonfm_gradient(
        CodonFMGradientInput(inputs=[CodonSequenceLogits(m) for m in codon_logits], temperature=config.temperature),
        _tool_config(config, compute_gradient=True),
    ).results
    results: list[GradientConstraintOutput] = []
    for result in tool_results:
        (term,) = result.terms
        g = np.asarray(term.gradient, dtype=np.float64)
        grad = np.einsum("nc,pck->npk", g, _CODON_NT).reshape(-1, 4)
        nll = term.term_value
        results.append(
            GradientConstraintOutput(gradient=(grad,), loss=nll, metrics=_codonfm_metadata(nll, result.metrics, config))
        )
    return results


@constraint(
    key="codonfm-perplexity",
    label="CodonFM Perplexity",
    config=CodonFMPerplexityConfig,
    description="Score coding-sequence naturalness by CodonFM mean codon NLL and report perplexity.",
    tools_called=["codonfm-gradient"],
    uses_gpu=True,
    category="sequence_scoring",
    supported_sequence_types=["dna"],
    input_labels=[InputSlot(label="Sequence", requires_logits=True)],
    backward=codonfm_perplexity_gradient_backward,
    backward_config=CodonFMPerplexityConfig,
)
def codonfm_perplexity_constraint(
    input_sequences: list[tuple[Sequence, ...]],
    *,
    config: CodonFMPerplexityConfig,
) -> list[ConstraintOutput]:
    """Forward CodonFM coding-sequence scoring via masked pseudo-log-likelihood."""
    if not input_sequences:
        return []
    for (cds,) in input_sequences:
        _check_frame(len(cds.sequence))
    tool_results = run_codonfm_gradient(
        CodonFMGradientInput(
            inputs=[CodonSequenceLogits(one_hot_codon_logits(cds.sequence)) for (cds,) in input_sequences],
            temperature=config.temperature,
        ),
        _tool_config(config, compute_gradient=False),
    ).results
    results: list[ConstraintOutput] = []
    for result in tool_results:
        nll = result.terms[0].term_value
        results.append(ConstraintOutput(score=nll, metadata=_codonfm_metadata(nll, result.metrics, config)))
    return results


# Intentional exception: semigreedy ranking can use the raw LM objective directly.
codonfm_perplexity_constraint._constraint_allow_raw_scores = True  # type: ignore[attr-defined]
