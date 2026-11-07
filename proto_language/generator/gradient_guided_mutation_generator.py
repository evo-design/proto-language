"""Generator for substitutions ranked by a first-order (gradient) estimate of the energy change."""

from collections.abc import Iterable
from typing import Any, final

import numpy as np
from pydantic import field_validator

from proto_language.core import Constraint, Generator, GeneratorInputType, Segment
from proto_language.generator.generator_registry import generator
from proto_language.utils import softmax
from proto_language.utils.base import BaseConfig, ConfigField


class GradientGuidedMutationGeneratorConfig(BaseConfig):
    """Configuration for gradient-guided substitution sampling.

    Attributes:
        num_mutations (int): Substitutions per proposal, at distinct positions.
        temperature (float): Softmax temperature over negated estimated energy changes.
        fixed_positions (list[int] | None): Zero-based positions never mutated.
    """

    num_mutations: int = ConfigField(
        default=1,
        ge=1,
        title="Number of Mutations",
        description="Substitutions per proposal, each at a distinct position.",
    )
    temperature: float = ConfigField(
        default=1.0,
        gt=0.0,
        title="Temperature",
        description="Softmax temperature over -estimated energy change. Lower is greedier (> 0).",
    )
    fixed_positions: list[int] | None = ConfigField(
        default=None,
        title="Fixed Positions",
        description="Zero-based positions never mutated.",
    )

    @field_validator("fixed_positions")
    @classmethod
    def validate_fixed_positions(cls, v: Any) -> Any:
        """Validate fixed_positions are non-negative indices."""
        if v is not None and any(p < 0 for p in v):
            raise ValueError(f"fixed_positions must all be non-negative, got {v}.")
        return v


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
    to change the energy by ``grad[i, new] - grad[i, current]``; ``num_mutations``
    substitutions at distinct, non-fixed positions are drawn from a softmax over
    ``-estimate / temperature``. The owning optimizer supplies its constraints via
    ``_bind_constraints``; non-differentiable ones are ignored.

    Attributes:
        config (GradientGuidedMutationGeneratorConfig): Generator configuration.

    Example:
        >>> from proto_language.core import Segment
        >>> gen = GradientGuidedMutationGenerator(GradientGuidedMutationGeneratorConfig(num_mutations=2))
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

    def assign(self, segments: Segment | Iterable[Segment]) -> None:
        """Assign segment(s) and validate fixed positions against the sequence length."""
        super().assign(segments)
        seq_len = self.segment.sequence_length
        fixed = set(self.config.fixed_positions or [])
        if any(p >= seq_len for p in fixed):
            raise ValueError(f"fixed_positions {sorted(fixed)} out of range for sequence length {seq_len}.")
        if seq_len - len(fixed) < self.config.num_mutations:
            raise ValueError(f"num_mutations={self.config.num_mutations} exceeds the {seq_len - len(fixed)} free positions.")  # fmt: skip

    def _bind_constraints(self, constraints: list[Constraint]) -> None:
        """Keep the optimizer's constraints; providers are compiled lazily on first sample."""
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
            usable = [c for c in self._constraints if constraint_supports_compiled_gradient(c, self.segment)[0]]
            if not usable:
                raise RuntimeError(
                    f"{type(self).__name__} found no differentiable constraint for segment '{self.segment.label}'."
                )
            self._providers = compile_gradient_providers(usable, self.segment)
        outputs = [
            p.compute(temperature=1.0, soft=1.0, hard=1.0, step=0, effective_weight=lambda c, _s: c.weight)
            for p in self._providers
        ]
        return [np.sum([o.gradients[k] for o in outputs], axis=0) for k in range(self.segment.num_proposals)]

    def _sample(self) -> None:
        """Apply ``num_mutations`` gradient-ranked substitutions to every proposal.

        Raises:
            RuntimeError: If called before ``assign()`` or no bound constraint is differentiable.
            ValueError: If a gradient has the wrong shape or is non-finite.
        """
        self._validate_generator()
        vocab = self.segment.ordered_vocab()
        index = {aa: j for j, aa in enumerate(vocab)}
        seq_len = self.segment.sequence_length
        rng = np.random.default_rng(self._next_seed())

        currents = [np.array([index.get(ch, -1) for ch in p.sequence]) for p in self.segment.proposal_sequences]
        for proposal, cur in zip(self.segment.proposal_sequences, currents, strict=True):
            one_hot = np.zeros((seq_len, len(vocab)))
            one_hot[cur >= 0, cur[cur >= 0]] = 1.0
            proposal.logits = one_hot
        grads = self._gradient()

        for proposal, cur, grad in zip(self.segment.proposal_sequences, currents, grads, strict=True):
            if grad.shape != (seq_len, len(vocab)) or not np.isfinite(grad).all():
                raise ValueError(f"Gradient must be finite with shape {(seq_len, len(vocab))}, got {grad.shape}.")
            cur_grad = np.where(cur >= 0, grad[np.arange(seq_len), np.maximum(cur, 0)], 0.0)
            scores = -(grad - cur_grad[:, None]) / self.config.temperature
            mask = np.zeros_like(scores, dtype=bool)
            mask[cur >= 0, cur[cur >= 0]] = True  # current residue is not a substitution
            mask[list(self.config.fixed_positions or []), :] = True
            seq_list = list(proposal.sequence)
            for _ in range(self.config.num_mutations):
                probs = softmax(np.where(mask, -np.inf, scores).reshape(1, -1))[0]
                pos, aa = divmod(int(rng.choice(probs.size, p=probs)), len(vocab))
                seq_list[pos] = vocab[aa]
                mask[pos, :] = True
            proposal.sequence = "".join(seq_list)
