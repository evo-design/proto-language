"""Stand-in for ``mmseqs2-clustering`` so diversity selection is testable without the MMseqs2 env."""

from typing import Any

import pytest
from proto_tools import Mmseqs2ClusteringConfig, Mmseqs2ClusteringInput, Mmseqs2ClusteringOutput, Mmseqs2ClusterResult

import proto_language.core.optimizer


def _identity(a: str, b: str) -> float:
    return sum(x == y for x, y in zip(a, b, strict=False)) / max(len(a), len(b))


def fake_mmseqs2_clustering(inputs: Mmseqs2ClusteringInput, config: Mmseqs2ClusteringConfig) -> Mmseqs2ClusteringOutput:
    """Greedy clustering in input order: join the first representative at least ``min_seq_id`` identical."""
    assert inputs.input_sequences is not None
    sequences = inputs.input_sequences
    representatives: list[int] = []
    results = []
    for i, sequence in enumerate(sequences):
        rep = next((j for j in representatives if _identity(sequence, sequences[j]) >= config.min_seq_id), i)
        if rep == i:
            representatives.append(i)
        results.append(
            Mmseqs2ClusterResult(
                sequence_id=f"seq_{i}", input_sequence=sequence, cluster_id=f"seq_{rep}", is_representative=rep == i
            )
        )
    return Mmseqs2ClusteringOutput(results=results, metadata={})


def patch_clustering(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """Replace the optimizers' ``run_mmseqs2_clustering`` with the fake; returns the inputs of each call."""
    calls: list[list[str]] = []

    def recording(inputs: Mmseqs2ClusteringInput, config: Mmseqs2ClusteringConfig, **kwargs: Any) -> Any:
        calls.append(list(inputs.input_sequences or []))
        return fake_mmseqs2_clustering(inputs, config)

    monkeypatch.setattr(proto_language.core.optimizer, "run_mmseqs2_clustering", recording)
    return calls
