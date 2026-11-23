"""AbLang antibody perplexity constraint (dual-mode: discrete scoring + gradient).

Takes one binder ``Segment``. Optional ``heavy_slice`` / ``light_slice`` config
fields enable single-chain scFv mode, where VH and VL are sliced out of one
binder and scored as a paired antibody. When both slices are unset, the whole
binder is scored as a heavy-only chain, matching VHH / nanobody usage.

The score is AbLang mean negative log-likelihood (lower is more natural under
the antibody language model). Perplexity is reported in metadata as
``exp(mean_nll)`` for interpretability. The default score remains raw mean NLL
for Germinal compatibility, while ``score_mode="ppl"`` makes forward and
gradient modes optimize/report perplexity instead.
"""

from typing import Any, Literal

import numpy as np
from proto_tools.entities.antibody import AntibodyLogits
from proto_tools.tools.masked_models.ablang import (
    AbLangGradientConfig,
    AbLangGradientInput,
    run_ablang_gradient,
)
from proto_tools.utils import ProteinSequenceLogits
from pydantic import model_validator

from proto_language.constraint.constraint_registry import InputSlot, constraint
from proto_language.core import ConstraintOutput, Sequence
from proto_language.core.constraint import GradientConstraintOutput
from proto_language.utils import one_hot_protein_matrix
from proto_language.utils.base import BaseConfig, ConfigField
from proto_language.utils.sequence_matrices import (
    SequenceLogitBiasConfig,
    build_sequence_logit_bias_matrix_from_sequence,
)


class AbLangPerplexityConfig(BaseConfig):
    """Configuration for AbLang perplexity scoring (forward + gradient).

    Attributes:
        temperature (float): Softmax temperature for AbLang. Required, no
            default: this is a scientific parameter of the optimization
            program rather than a framework default, so callers must choose it
            deliberately.
        use_ste (bool): Use straight-through estimation: a hard one-hot forward
            pass with gradients through soft probabilities. This matches the
            Germinal-style antibody LM path.
        device (str): Device for AbLang execution, for example ``"cuda"`` or
            ``"cuda:0"``. Most programs should set it at the execution
            environment level.
        heavy_slice (tuple[int, int] | None): Optional half-open ``(start, end)``
            over the binder Segment for the VH region. Set together with
            ``light_slice`` to enable single-chain scFv mode; leave both
            ``None`` for VHH / heavy-only scoring.
        light_slice (tuple[int, int] | None): Optional half-open ``(start, end)``
            over the binder Segment for the VL region. Must be set together
            with ``heavy_slice``.
        score_mode (Literal["nll", "ppl"]): Score/loss returned by the
            constraint. ``"nll"`` preserves Germinal compatibility;
            ``"ppl"`` returns perplexity and scales gradients by ``exp(NLL)``.
        logit_scale (float): Multiplier applied to raw optimizer logits before
            AbLang. The backward pass multiplies returned gradients by the same
            scale via the chain rule.
        sequence_bias (SequenceLogitBiasConfig | None): Optional declarative
            per-position symbol bias resolved against the binder's 20-AA
            protein vocabulary; added to logits after scaling and before AbLang.
    """

    temperature: float = ConfigField(
        title="AbLang Temperature",
        gt=0.0,
        description="Softmax temperature for AbLang (fixed for this constraint, not varied per optimizer step).",
    )
    use_ste: bool = ConfigField(
        default=True,
        title="Straight-Through Estimator",
        description="Hard one-hot forward pass with soft-probability gradients.",
    )
    device: str = ConfigField(
        default="cuda",
        title="Device",
        description="Device for AbLang execution, e.g. 'cuda' or 'cuda:0'.",
    )
    heavy_slice: tuple[int, int] | None = ConfigField(
        default=None,
        title="Heavy Chain Slice",
        description="VH region (start, end) within the binder; set with light_slice for scFv mode.",
    )
    light_slice: tuple[int, int] | None = ConfigField(
        default=None,
        title="Light Chain Slice",
        description="VL region (start, end) within the binder; set with heavy_slice for scFv mode.",
    )
    score_mode: Literal["nll", "ppl"] = ConfigField(
        default="nll",
        title="Score Mode",
        description="Return raw mean NLL by default, or AbLang perplexity when set to 'ppl'.",
    )
    logit_scale: float = ConfigField(
        default=1.0,
        title="Logit Scale",
        description="Pre-scale raw logits before AbLang; gradients are scaled back by the same factor.",
        gt=0.0,
    )
    sequence_bias: SequenceLogitBiasConfig | None = ConfigField(
        default=None,
        title="Sequence Bias",
        description="Declarative sequence-symbol bias (canonical 20-AA protein) added before AbLang.",
    )

    @model_validator(mode="after")
    def _validate_slices(self) -> "AbLangPerplexityConfig":
        """Slices must be both set or both omitted, non-empty, and non-overlapping."""
        heavy, light = self.heavy_slice, self.light_slice
        if (heavy is None) != (light is None):
            raise ValueError("heavy_slice and light_slice must be set together (both None for VHH mode).")
        if heavy is None or light is None:
            return self
        for name, (start, end) in (("heavy_slice", heavy), ("light_slice", light)):
            if start < 0 or end <= start:
                raise ValueError(f"{name}={(start, end)} must be a non-empty range with start >= 0 and end > start.")
        if heavy[0] < light[1] and light[0] < heavy[1]:
            raise ValueError(f"heavy_slice {heavy} overlaps light_slice {light}.")
        return self


def ablang_perplexity_gradient_backward(
    input_sequences: list[tuple[Sequence, ...]],
    *,
    config: AbLangPerplexityConfig,
    **kwargs: Any,  # noqa: ARG001
) -> list[GradientConstraintOutput]:
    """Compute AbLang mean-NLL gradients with perplexity metadata.

    VHH mode (no slices): the whole binder is one heavy chain. scFv mode
    (slices set): slice VH and VL out of the binder, call AbLang in paired mode,
    and scatter per-chain gradients back into a full-binder-shaped array with
    linker or non-antibody rows set to zero. The returned loss follows
    ``score_mode``; metadata always includes log-likelihood, NLL, and
    perplexity.

    Args:
        input_sequences (list[tuple[Sequence, ...]]): Per-proposal binder inputs.
        config (AbLangPerplexityConfig): AbLang scoring configuration.
        kwargs (Any): Optimizer-supplied values ignored by AbLang.

    Returns:
        list[GradientConstraintOutput]: Per-proposal loss, gradient, and metrics.
    """
    results: list[GradientConstraintOutput] = []
    if not input_sequences:
        return results
    # Bias resolves from binder length + sequence_type + valid_chars — all invariant across proposals.
    seq_bias = build_sequence_logit_bias_matrix_from_sequence(config.sequence_bias, input_sequences[0][0])
    bias: np.ndarray | float = seq_bias if seq_bias is not None else 0.0
    for (binder_seq,) in input_sequences:
        raw_logits = binder_seq.logits
        assert raw_logits is not None  # noqa: S101 -- input slot validation guarantees logits
        logits = config.logit_scale * raw_logits + bias

        if config.heavy_slice is None:
            (result,) = run_ablang_gradient(
                AbLangGradientInput(
                    inputs=[AntibodyLogits(heavy_chain=logits.tolist())],
                    temperature=config.temperature,
                ),
                AbLangGradientConfig(hard=1.0 if config.use_ste else 0.0, compute_gradient=True, device=config.device),
            ).results
            (term,) = result.terms
            assert term.gradient is not None  # noqa: S101 -- compute_gradient=True guarantees it
            grad = np.array(term.gradient, dtype=np.float64) * config.logit_scale
        else:
            assert config.light_slice is not None  # noqa: S101 -- validator guarantees both-or-neither
            h_start, h_end = config.heavy_slice
            l_start, l_end = config.light_slice
            if max(h_end, l_end) > logits.shape[0]:
                raise ValueError(
                    f"slices (heavy={config.heavy_slice}, light={config.light_slice}) "
                    f"extend past binder length {logits.shape[0]}."
                )
            vh_logits, vl_logits = logits[h_start:h_end], logits[l_start:l_end]
            (result,) = run_ablang_gradient(
                AbLangGradientInput(
                    inputs=[AntibodyLogits(heavy_chain=vh_logits.tolist(), light_chain=vl_logits.tolist())],
                    temperature=config.temperature,
                ),
                AbLangGradientConfig(hard=1.0 if config.use_ste else 0.0, compute_gradient=True, device=config.device),
            ).results
            (term,) = result.terms
            assert term.gradient is not None  # noqa: S101 -- compute_gradient=True guarantees it
            paired_grad = np.array(term.gradient, dtype=np.float64) * config.logit_scale
            grad = np.zeros_like(raw_logits, dtype=np.float64)
            grad[h_start:h_end] = paired_grad[: h_end - h_start]
            grad[l_start:l_end] = paired_grad[h_end - h_start :]

        nll = term.term_value
        perplexity = float(np.exp(nll))
        score = nll if config.score_mode == "nll" else perplexity
        if config.score_mode == "ppl":
            if not np.isfinite(perplexity):
                raise ValueError(
                    f"AbLang perplexity {perplexity} is non-finite (mean NLL={nll}); "
                    "cannot scale gradient for score_mode='ppl'."
                )
            grad = grad * perplexity
        results.append(
            GradientConstraintOutput(
                gradient=(grad,),
                loss=score,
                metrics={
                    **result.metrics,
                    "ablang_log_likelihood": result.metrics.get("log_likelihood"),
                    "ablang_avg_log_likelihood": result.metrics.get("avg_log_likelihood"),
                    "ablang_loss": nll,
                    "ablang_nll": nll,
                    "ablang_perplexity": perplexity,
                    "ablang_score_mode": config.score_mode,
                },
            )
        )
    return results


@constraint(
    key="ablang-perplexity",
    label="AbLang Perplexity",
    config=AbLangPerplexityConfig,
    description="Score antibody naturalness by AbLang mean NLL and report perplexity.",
    tools_called=["ablang-gradient"],
    uses_gpu=True,
    category="sequence_scoring",
    supported_sequence_types=["protein"],
    input_labels=[InputSlot(label="Sequence", requires_logits=True)],
    backward=ablang_perplexity_gradient_backward,
    backward_config=AbLangPerplexityConfig,
)
def ablang_perplexity_constraint(
    input_sequences: list[tuple[Sequence, ...]],
    *,
    config: AbLangPerplexityConfig,
) -> list[ConstraintOutput]:
    """Forward AbLang antibody scoring via masked pseudo-log-likelihood.

    The returned score is raw AbLang mean negative log-likelihood by default,
    so lower is better and the forward score matches the loss used by
    ``ablang_perplexity_gradient_backward``. Set ``score_mode="ppl"`` to return
    perplexity instead. Metadata always includes ``ablang_log_likelihood``
    (sum of per-residue log-likelihoods), ``ablang_avg_log_likelihood``
    (mean), ``ablang_nll``, ``ablang_loss``, and ``ablang_perplexity``.

    With no slices, the whole binder is scored as a heavy-only VHH/nanobody.
    With ``heavy_slice`` and ``light_slice`` set, the function extracts VH and
    VL from a single binder Segment and scores them as a paired scFv.

    Args:
        input_sequences (list[tuple[Sequence, ...]]): Per-proposal binder inputs.
        config (AbLangPerplexityConfig): Forward-mode config; slice fields
            control VHH versus paired scFv mode.

    Returns:
        list[ConstraintOutput]: Per-proposal AbLang scores with log-likelihood,
            NLL, loss, and perplexity metadata.
    """
    results: list[ConstraintOutput] = []
    for (binder_seq,) in input_sequences:
        if config.heavy_slice is None:
            antibody = AntibodyLogits(heavy_chain=ProteinSequenceLogits(one_hot_protein_matrix(binder_seq.sequence)))
        else:
            assert config.light_slice is not None  # noqa: S101 -- validator guarantees both-or-neither
            h_start, h_end = config.heavy_slice
            l_start, l_end = config.light_slice
            if max(h_end, l_end) > len(binder_seq.sequence):
                raise ValueError(
                    f"slices (heavy={config.heavy_slice}, light={config.light_slice}) "
                    f"extend past binder length {len(binder_seq.sequence)}."
                )
            antibody = AntibodyLogits(
                heavy_chain=ProteinSequenceLogits(one_hot_protein_matrix(binder_seq.sequence[h_start:h_end])),
                light_chain=ProteinSequenceLogits(one_hot_protein_matrix(binder_seq.sequence[l_start:l_end])),
            )
        (result,) = run_ablang_gradient(
            AbLangGradientInput(inputs=[antibody], temperature=config.temperature),
            AbLangGradientConfig(hard=1.0 if config.use_ste else 0.0, compute_gradient=False, device=config.device),
        ).results
        nll = result.terms[0].term_value
        perplexity = float(np.exp(nll))
        score = nll if config.score_mode == "nll" else perplexity
        results.append(
            ConstraintOutput(
                score=score,
                metadata={
                    **result.metrics,
                    "ablang_log_likelihood": result.metrics.get("log_likelihood"),
                    "ablang_avg_log_likelihood": result.metrics.get("avg_log_likelihood"),
                    "ablang_loss": nll,
                    "ablang_nll": nll,
                    "ablang_perplexity": perplexity,
                    "ablang_score_mode": config.score_mode,
                },
            )
        )
    return results


# Germinal-style semigreedy ranking uses the raw antibody-LM loss, so this
# intentional exception keeps discrete scoring aligned with the gradient target.
ablang_perplexity_constraint._constraint_allow_raw_scores = True  # type: ignore[attr-defined]
