"""Generator for substitutions ranked by a first-order (gradient) estimate of the energy change.

Provides ``GradientGuidedMutationGenerator``, a starting-sequence generator that
proposes substitutions using the gradients of the stage's differentiable constraints,
which the owning optimizer binds before sampling.

Examples:
    >>> from proto_language.core import Segment
    >>> from proto_language.generator import (
    ...     GradientGuidedMutationGenerator,
    ...     GradientGuidedMutationGeneratorConfig,
    ... )
    >>> from proto_tools.transforms.masking import MaskingStrategy
    >>> gen = GradientGuidedMutationGenerator(
    ...     GradientGuidedMutationGeneratorConfig(masking_strategy=MaskingStrategy(num_mutations=2))
    ... )
    >>> gen.assign(Segment(sequence="ACDEFGHIKL", sequence_type="protein"))
    >>> gen.input_type.value  # 'starting_sequence'
"""

from typing import Any, final

import numpy as np
from proto_tools.transforms.masking import MASK_TOKEN, MaskingStrategy

from proto_language.core import Constraint, Generator, GeneratorInputType
from proto_language.generator.generator_registry import generator
from proto_language.utils import softmax
from proto_language.utils.base import BaseConfig, ConfigField

# A spread of estimates at or below this fraction of the largest |gradient| is float32 rounding,
# e.g. a gradient that is constant along each position, so the draw is uniform.
_ROUNDING_SPREAD = 8 * float(np.finfo(np.float32).eps)


class GradientGuidedMutationGeneratorConfig(BaseConfig):
    """Configuration for gradient-guided substitution sampling.

    Attributes:
        masking_strategy (MaskingStrategy): Sets how many substitutions each proposal gets
            (``num_mutations`` / ``mask_fraction``) and which positions stay fixed
            (``fixed_positions``, 1-indexed). Positions are then chosen by the gradient.
        relative_temperature (float): Softmax temperature over negated estimated energy changes,
            in units of their standard deviation across the allowed substitutions.
    """

    masking_strategy: MaskingStrategy = ConfigField(
        title="Masking Strategy",
        default_factory=MaskingStrategy,
        description="Mutation count and fixed positions; the gradient picks which free positions change.",
    )
    relative_temperature: float = ConfigField(
        default=1.0,
        gt=0.0,
        title="Relative Temperature",
        description="Softmax temperature over -estimated energy change, in units of its std; lower is greedier.",
    )


@generator(
    key="gradient-guided-mutation",
    label="Gradient-Guided Mutation Generator",
    config=GradientGuidedMutationGeneratorConfig,
    description="Substitutions sampled by first-order gradient estimate of the energy change",
    uses_gpu=False,
    tools_called=[],
    supported_sequence_types=["dna", "rna", "protein"],
)
@final
class GradientGuidedMutationGenerator(Generator):
    """Sample substitutions ranked by a first-order estimate of their energy change.

    For each proposal the current sequence is written as one-hot logits ``(L, V)``
    and the stage's differentiable constraints (compiled with
    ``compile_gradient_providers``) return the weighted gradient
    ``d(energy)/d(logits)``. Substituting ``new`` at position ``i`` is estimated
    to change the energy by ``grad[i, new] - grad[i, current]``. ``masking_strategy``
    sets the substitution count and fixed positions; that many substitutions at
    distinct free positions are drawn from a softmax over
    ``-estimate / (relative_temperature * std)``, where ``std`` is the spread of the estimates
    over the allowed substitutions, so the draw does not depend on the energy's scale. The draw
    is uniform when the spread is at float32 rounding level relative to the largest gradient
    entry, which includes every estimate being equal. The owning optimizer supplies its
    constraints via ``_bind_constraints``; non-differentiable ones are ignored.

    Unlike the ``temperature`` of the other generators, which divides a model's log-probabilities,
    and of ``MCMCOptimizer``, which divides raw energy differences, ``relative_temperature`` is in
    units of the estimates' spread. Constraint energies are weighted ``[0, 1]`` scores, not
    log-probabilities, and their per-substitution estimates span orders of magnitude across
    constraints, so no single raw-unit default suits them. Gibbs-with-gradients samplers divide
    raw estimates instead (Grathwohl et al., 2021).

    Attributes:
        config (GradientGuidedMutationGeneratorConfig): Generator configuration.

    Example:
        >>> from proto_language.core import Segment
        >>> from proto_tools.transforms.masking import MaskingStrategy
        >>> gen = GradientGuidedMutationGenerator(
        ...     GradientGuidedMutationGeneratorConfig(masking_strategy=MaskingStrategy(num_mutations=2))
        ... )
        >>> gen.assign(Segment(sequence="ACDEF", sequence_type="protein"))
        >>> # An optimizer binds its constraints, then calls gen.sample()
    """

    input_type = GeneratorInputType.STARTING_SEQUENCE

    def __init__(self, config: GradientGuidedMutationGeneratorConfig) -> None:
        """Initialize the gradient-guided mutation generator."""
        super().__init__()
        self.config = config
        self._constraints: list[Constraint] = []
        self._providers: list[Any] | None = None

    def _bind_constraints(self, constraints: list[Constraint]) -> None:
        """Store the stage constraints; called only by ``Optimizer.__init__``, compiled lazily."""
        self._constraints = list(constraints)
        self._providers = None

    def _gradient(self) -> list[np.ndarray]:
        """Return the summed weighted ``d(energy)/d(logits)`` per proposal."""
        # Lazy import: proto_language.optimizer imports proto_language.generator.
        from proto_language.optimizer.constraint_compiler.compiler import (
            compile_gradient_providers,
            constraint_supports_compiled_gradient,
        )

        if self._providers is None:
            checks = [(c, *constraint_supports_compiled_gradient(c, self.segment)) for c in self._constraints]
            usable = [c for c, ok, _ in checks if ok]
            if not usable:
                reasons = "".join(f" {reason}" for _, _, reason in checks if reason)
                raise RuntimeError(
                    f"{type(self).__name__} found no differentiable constraint for segment "
                    f"'{self.segment.label}'.{reasons}"
                )
            self._providers = compile_gradient_providers(usable, self.segment)
        # Gradient at the one-hot current sequence: unit temperature/soft/hard weights
        # leave the logits unscaled so d(energy)/d(logits) is the first-order estimate.
        outputs = [
            p.compute(temperature=1.0, soft=1.0, hard=1.0, step=0, effective_weight=lambda c, _s: c.weight)
            for p in self._providers
        ]
        return [np.sum([o.gradients[k] for o in outputs], axis=0) for k in range(self.segment.num_proposals)]

    def _sample(self) -> None:
        """Apply ``masking_strategy``-sized gradient-ranked substitutions to every proposal.

        Raises:
            RuntimeError: If called before ``assign()`` or no bound constraint is differentiable.
            ValueError: If a gradient has the wrong shape or is non-finite, or too few
                positions are free for the requested mutation count.
        """
        self._validate_generator()
        vocab = self.segment.ordered_vocab()
        index = {aa: j for j, aa in enumerate(vocab)}
        seq_len = self.segment.sequence_length
        rng = np.random.default_rng(self._next_seed())

        saved_logits = [p.logits for p in self.segment.proposal_sequences]
        currents = [np.array([index.get(ch, -1) for ch in p.sequence]) for p in self.segment.proposal_sequences]
        for proposal, cur in zip(self.segment.proposal_sequences, currents, strict=True):
            one_hot = np.zeros((seq_len, len(vocab)))
            one_hot[cur >= 0, cur[cur >= 0]] = 1.0
            proposal.logits = one_hot
        try:
            grads = self._gradient()
        finally:  # the one-hot is only a gradient probe; don't leave it on the mutated proposal
            for proposal, logits in zip(self.segment.proposal_sequences, saved_logits, strict=True):
                proposal.logits = logits
        # The strategy resolves the per-proposal count (and validates it against free positions).
        masked = self.config.masking_strategy.mask(
            [p.sequence for p in self.segment.proposal_sequences], seed=self._next_seed()
        )
        fixed = [i - 1 for i in self.config.masking_strategy.fixed_positions or [] if i <= seq_len]

        for proposal, cur, grad, masked_seq in zip(
            self.segment.proposal_sequences, currents, grads, masked, strict=True
        ):
            if grad.shape != (seq_len, len(vocab)) or not np.isfinite(grad).all():
                raise ValueError(f"Gradient must be finite with shape {(seq_len, len(vocab))}, got {grad.shape}.")
            cur_grad = np.where(cur >= 0, grad[np.arange(seq_len), np.maximum(cur, 0)], 0.0)
            estimate = grad - cur_grad[:, None]
            mask = np.zeros_like(estimate, dtype=bool)
            mask[cur >= 0, cur[cur >= 0]] = True  # current residue is not a substitution
            mask[fixed, :] = True
            # Energies are bounded scores whose per-substitution changes are tiny in absolute terms.
            spread = float(np.std(estimate[~mask])) if (~mask).any() else 0.0
            if spread > _ROUNDING_SPREAD * float(np.abs(grad).max()):
                scores = -estimate / (self.config.relative_temperature * spread)
            else:
                scores = np.zeros_like(estimate)
            seq_list = list(proposal.sequence)
            for _ in range(masked_seq.count(MASK_TOKEN)):
                probs = softmax(np.where(mask, -np.inf, scores).reshape(1, -1))[0]
                pos, aa = divmod(int(rng.choice(probs.size, p=probs)), len(vocab))
                seq_list[pos] = vocab[aa]
                mask[pos, :] = True
            proposal.sequence = "".join(seq_list)
