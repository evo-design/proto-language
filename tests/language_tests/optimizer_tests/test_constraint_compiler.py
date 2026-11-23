"""Tests for compiler-backed gradient support metadata."""

import pytest

from proto_language.constraint import ConstraintRegistry
from proto_language.optimizer.constraint_compiler import gradient_support_for_constraint_spec


@pytest.mark.parametrize(
    ("constraint_key", "backend_ids"),
    [
        ("structure-plddt", ["esmfold", "alphafold2_binder", "alphafold2_hallucination", "alphafold2_fixbb"]),
        ("structure-radius-gyration", ["alphafold2_binder", "alphafold2_hallucination"]),
        ("structure-distogram-cce", ["alphafold2_binder", "alphafold2_fixbb"]),
        ("structure-ptm", ["esmfold"]),
        ("malinois-activity", ["malinois"]),
    ],
)
def test_compiled_rules_match_supporting_backends(constraint_key: str, backend_ids: list[str]) -> None:
    support = gradient_support_for_constraint_spec(ConstraintRegistry.get(constraint_key))
    assert support is not None
    assert [r.structure_tool for r in support.rules] == backend_ids


def test_discrete_only_constraint_has_no_compiled_metadata() -> None:
    assert gradient_support_for_constraint_spec(ConstraintRegistry.get("gc-content")) is None


def test_af2_binder_rule_targets_binder_input() -> None:
    support = gradient_support_for_constraint_spec(ConstraintRegistry.get("structure-distogram-cce"))
    assert support is not None
    rule = support.rules[0]
    assert rule.structure_tool == "alphafold2_binder"
    assert rule.target_input_config_path == "alphafold2_binder_config.binder_input_index"
    assert sorted(req.config_path for req in rule.input_requirements) == [
        "alphafold2_binder_config.binder_input_index",
        "alphafold2_binder_config.target_input_indices",
    ]
