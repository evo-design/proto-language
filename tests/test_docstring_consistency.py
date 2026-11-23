"""Docstring consistency tests for type accuracy and formatting conventions."""

import ast
import contextlib
import re
from fnmatch import fnmatch
from pathlib import Path

import pytest
from docstring_parser import DocstringStyle
from docstring_parser import parse as parse_docstring

_REPO_ROOT = Path(__file__).resolve().parents[1]

_SOURCE_DIRS = ["proto_language"]

_EXCLUDE_PATTERNS = [
    # Git submodule (has its own tests)
    "proto-tools/*",
]

# Directory basenames to skip when walking the tree (venvs, caches, etc.)
_SKIP_DIRS = {".venv", ".venvs", "venv", "site-packages", "node_modules", "__pycache__"}


# ── Type normalization ──────────────────────────────────────────────────────

_TYPING_TO_BUILTIN = {
    "List": "list",
    "Dict": "dict",
    "Tuple": "tuple",
    "Set": "set",
    "FrozenSet": "frozenset",
    "Type": "type",
}


def _normalize_type(type_string: str) -> str:
    """Normalize a type string to canonical modern Python form."""
    if not type_string or not type_string.strip():
        return type_string

    t = type_string.strip()

    # Strip surrounding quotes from forward references: 'ClassName' -> ClassName
    if (t.startswith("'") and t.endswith("'")) or (t.startswith('"') and t.endswith('"')):
        t = t[1:-1]

    t = re.sub(r"\btyping\.", "", t)

    try:
        tree = ast.parse(t, mode="eval")
        new_tree = _normalize_ast(tree.body)
        return ast.unparse(new_tree)
    except (SyntaxError, ValueError):
        for old, new in _TYPING_TO_BUILTIN.items():
            t = re.sub(rf"\b{old}\b", new, t)
        return re.sub(r"\s+", " ", t).strip()


def _normalize_ast(node: ast.expr) -> ast.expr:
    if isinstance(node, ast.Name):
        if node.id in _TYPING_TO_BUILTIN:
            return ast.Name(id=_TYPING_TO_BUILTIN[node.id], ctx=ast.Load())
        return node

    if isinstance(node, ast.Attribute):
        if isinstance(node.value, ast.Name) and node.value.id == "typing":
            return _normalize_ast(ast.Name(id=node.attr, ctx=ast.Load()))
        return node

    if isinstance(node, ast.Subscript):
        if isinstance(node.value, ast.Name) and node.value.id == "Optional":
            inner = _normalize_ast(node.slice)
            return ast.BinOp(left=inner, op=ast.BitOr(), right=ast.Constant(value=None))

        if isinstance(node.value, ast.Name) and node.value.id == "Union":
            if isinstance(node.slice, ast.Tuple):
                elements = [_normalize_ast(e) for e in node.slice.elts]
            else:
                elements = [_normalize_ast(node.slice)]
            return _make_bitor_chain(elements)

        new_value = _normalize_ast(node.value)
        if isinstance(node.slice, ast.Tuple):
            new_slice = ast.Tuple(elts=[_normalize_ast(e) for e in node.slice.elts], ctx=ast.Load())
        else:
            new_slice = _normalize_ast(node.slice)
        return ast.Subscript(value=new_value, slice=new_slice, ctx=ast.Load())

    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        left = _normalize_ast(node.left)
        right = _normalize_ast(node.right)
        elements = _flatten_bitor(left) + _flatten_bitor(right)
        return _make_bitor_chain(elements)

    if isinstance(node, (ast.Constant, ast.List, ast.Tuple)):
        if isinstance(node, (ast.List, ast.Tuple)):
            return type(node)(elts=[_normalize_ast(e) for e in node.elts], ctx=ast.Load())
        return node

    return node


def _flatten_bitor(node: ast.expr) -> list[ast.expr]:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        return _flatten_bitor(node.left) + _flatten_bitor(node.right)
    return [node]


def _is_none(node: ast.expr) -> bool:
    return isinstance(node, ast.Constant) and node.value is None


def _make_bitor_chain(elements: list[ast.expr]) -> ast.expr:
    none_elts = [e for e in elements if _is_none(e)]
    non_none = [e for e in elements if not _is_none(e)]
    ordered = non_none + none_elts
    if len(ordered) == 1:
        return ordered[0]
    result = ordered[0]
    for elem in ordered[1:]:
        result = ast.BinOp(left=result, op=ast.BitOr(), right=elem)
    return result


# ── Continuation-line indentation checking ─────────────────────────────────

# Sections where entries follow the pattern: name (type): description
_NAMED_SECTIONS = {"Args", "Arguments", "Attributes"}

# Sections where entries follow the pattern: type: description
_TYPED_SECTIONS = {"Returns", "Yields"}

# Sections where entries follow the pattern: ExceptionType: description
_RAISES_SECTIONS = {"Raises"}

_ALL_SECTION_NAMES = _NAMED_SECTIONS | _TYPED_SECTIONS | _RAISES_SECTIONS

# Matches a section header like "    Args:" or "    Returns:"
_SECTION_HEADER_RE = re.compile(r"^(\s*)(" + "|".join(_ALL_SECTION_NAMES) + r")\s*:\s*$")

# Named entry: "name (type): desc" or "name: desc"
_NAMED_ENTRY_RE = re.compile(r"^\w[\w\d_]*\s*(?:\(.*?\))?\s*:")

# Typed entry (Returns/Yields): a type expression followed by ": desc"
# Must start with a word character (not punctuation like [ or {)
_TYPED_ENTRY_RE = re.compile(r"^\w[^\s:]*(?:\[.*?\])?(?:\s*\|\s*\w[^\s:]*(?:\[.*?\])?)*\s*:")

# Raises entry: "ExceptionName: desc"
_RAISES_ENTRY_RE = re.compile(r"^\w[\w\d_]*\s*:")


def _is_entry_line(stripped_line: str, section_name: str) -> bool:
    """Check whether a stripped line looks like the start of a new entry."""
    if section_name in _NAMED_SECTIONS:
        return bool(_NAMED_ENTRY_RE.match(stripped_line))
    if section_name in _TYPED_SECTIONS:
        return bool(_TYPED_ENTRY_RE.match(stripped_line))
    if section_name in _RAISES_SECTIONS:
        return bool(_RAISES_ENTRY_RE.match(stripped_line))
    return False


def _find_continuation_indent_violations(
    docstring: str,
) -> list[tuple[str, int, str]]:
    """Find continuation lines in docstring sections with incorrect indentation.

    Args:
        docstring (str): The raw docstring text.

    Returns:
        list[tuple[str, int, str]]: List of (section_name, line_number, line_text)
            for each violation found. Line numbers are 1-indexed within the
            docstring.
    """
    lines = docstring.split("\n")
    violations: list[tuple[str, int, str]] = []
    i = 0

    while i < len(lines):
        header_match = _SECTION_HEADER_RE.match(lines[i])
        if not header_match:
            i += 1
            continue

        section_name = header_match.group(2)
        section_indent = len(header_match.group(1))
        i += 1

        # Find the entry indent from first non-blank content line
        entry_indent = None
        while i < len(lines):
            if not lines[i].strip():
                i += 1
                continue
            entry_indent = len(lines[i]) - len(lines[i].lstrip())
            break

        if entry_indent is None:
            continue

        # Process lines within this section
        in_entry = False
        while i < len(lines):
            line = lines[i]
            stripped = line.strip()

            # Blank line, skip
            if not stripped:
                i += 1
                continue

            current_indent = len(line) - len(line.lstrip())

            # Left the section: dedented to or past section header level,
            # or hit a new section header
            if current_indent <= section_indent:
                break
            if _SECTION_HEADER_RE.match(line):
                break

            if current_indent == entry_indent:
                if _is_entry_line(stripped, section_name):
                    in_entry = True
                elif in_entry:
                    # Continuation at entry indent: violation
                    violations.append((section_name, i + 1, stripped))
            # Lines indented more than entry_indent are fine (proper continuation)

            i += 1

    return violations


# ── Returns type extraction (workaround for docstring_parser union bug) ────

_RETURNS_TYPE_RE = re.compile(
    r"^\s*"
    r"("
    r"[^\s:]+(?:\[.*?\])?"
    r"(?:\s*\|\s*[^\s:]+(?:\[.*?\])?)*"
    r")"
    r"\s*:\s*"
    r"(.+)",
    re.DOTALL,
)


def _extract_returns_type(docstring: str) -> str | None:
    """Extract return type from Returns: section via regex fallback."""
    match = re.search(
        r"(?:^|\n)\s*Returns:\s*\n(.*?)(?=\n\s*(?:Raises|Examples?|Note|Yields|$)|\Z)",
        docstring,
        re.DOTALL,
    )
    if not match:
        return None
    body = match.group(1)
    for line in body.split("\n"):
        stripped = line.strip()
        if not stripped:
            continue
        type_match = _RETURNS_TYPE_RE.match(stripped)
        if type_match:
            return type_match.group(1).strip()
        return None
    return None


# ── Collection helpers ──────────────────────────────────────────────────────


def _matches_exclude(path: str) -> bool:
    return any(fnmatch(path, pat) for pat in _EXCLUDE_PATTERNS)


def _extract_function_annotations(node) -> dict[str, str]:
    annotations = {}
    all_args = node.args.args + node.args.posonlyargs + node.args.kwonlyargs
    for arg in all_args:
        if arg.arg in ("self", "cls"):
            continue
        if arg.annotation is not None:
            with contextlib.suppress(Exception):
                annotations[arg.arg] = ast.unparse(arg.annotation)
    if node.args.vararg and node.args.vararg.annotation:
        with contextlib.suppress(Exception):
            annotations[f"*{node.args.vararg.arg}"] = ast.unparse(node.args.vararg.annotation)
    if node.args.kwarg and node.args.kwarg.annotation:
        with contextlib.suppress(Exception):
            annotations[f"**{node.args.kwarg.arg}"] = ast.unparse(node.args.kwarg.annotation)
    return annotations


def _extract_class_annotations(node) -> dict[str, str]:
    annotations = {}
    for item in node.body:
        if not isinstance(item, ast.AnnAssign):
            continue
        if not isinstance(item.target, ast.Name):
            continue
        name = item.target.id
        if name.startswith("_") or name.isupper():
            continue
        try:
            type_str = ast.unparse(item.annotation)
        except Exception:
            continue
        if "ClassVar" in type_str:
            continue
        annotations[name] = type_str
    return annotations


def _collect_docstrings_with_annotations(
    directories: list[str],
) -> list[tuple[str, str, str, dict[str, str], str | None, str]]:
    """Collect multi-line docstrings with type annotations from AST."""
    results = []
    class_annotations: dict[str, dict[str, str]] = {}
    all_trees: list[tuple[str, ast.Module]] = []

    for directory in directories:
        dir_path = _REPO_ROOT / directory
        if not dir_path.is_dir():
            continue
        for py_file in sorted(dir_path.rglob("*.py")):
            if _SKIP_DIRS & set(py_file.parts):
                continue
            rel_path = str(py_file.relative_to(_REPO_ROOT))
            if _matches_exclude(rel_path):
                continue
            try:
                source = py_file.read_text(encoding="utf-8")
                tree = ast.parse(source, filename=str(py_file))
            except (SyntaxError, UnicodeDecodeError):
                continue
            all_trees.append((rel_path, tree))
            for node in ast.walk(tree):
                if isinstance(node, ast.ClassDef):
                    attrs = _extract_class_annotations(node)
                    if attrs:
                        class_annotations[node.name] = attrs

    for rel_path, tree in all_trees:
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            docstring = ast.get_docstring(node)
            if docstring is None or "\n\n" not in docstring.strip():
                continue

            qualified_name = _get_qualified_name(node, tree)

            if isinstance(node, ast.ClassDef):
                own = _extract_class_annotations(node)
                resolved = {}
                for base in node.bases:
                    base_name = (
                        base.id
                        if isinstance(base, ast.Name)
                        else (base.attr if isinstance(base, ast.Attribute) else None)
                    )
                    if base_name and base_name in class_annotations:
                        resolved.update(class_annotations[base_name])
                resolved.update(own)
                results.append((rel_path, qualified_name, docstring, resolved, None, "class", own))
            else:
                annotations = _extract_function_annotations(node)
                return_type = None
                if node.returns is not None:
                    with contextlib.suppress(Exception):
                        return_type = ast.unparse(node.returns)
                results.append((rel_path, qualified_name, docstring, annotations, return_type, "function", annotations))

    return sorted(results, key=lambda x: (x[0], x[1]))


def _get_qualified_name(node: ast.AST, tree: ast.Module) -> str:
    name = getattr(node, "name", "?")
    for parent in ast.walk(tree):
        if not isinstance(parent, ast.ClassDef):
            continue
        for child in ast.iter_child_nodes(parent):
            if child is node:
                return f"{parent.name}.{name}"
    return name


# ── Parametrize data ────────────────────────────────────────────────────────

_DOCSTRINGS_WITH_ANNOTATIONS = _collect_docstrings_with_annotations(_SOURCE_DIRS)


# ── Docstring type matching tests ──────────────────────────────────────────


@pytest.mark.parametrize(
    "file_path, name, docstring, annotations, return_type, node_kind, own_annotations",
    _DOCSTRINGS_WITH_ANNOTATIONS,
    ids=[f"{fp}::{n}" for fp, n, *_ in _DOCSTRINGS_WITH_ANNOTATIONS],
)
def test_docstring_types_match_signatures(
    file_path: str,
    name: str,
    docstring: str,
    annotations: dict[str, str],
    return_type: str | None,
    node_kind: str,
    own_annotations: dict[str, str],
):
    """Docstring Args/Attributes types must be present and match signatures."""
    try:
        parsed = parse_docstring(docstring, style=DocstringStyle.GOOGLE)
    except Exception:
        pytest.skip(f"Could not parse docstring for {file_path}::{name}")
        return

    violations = []

    for param in parsed.params:
        if param.arg_name.startswith("*"):
            continue

        sig_type = annotations.get(param.arg_name)
        if sig_type is None:
            continue

        norm_sig = _normalize_type(sig_type)

        if param.type_name is None:
            violations.append(f"  {param.arg_name}: missing type in docstring (should be '{norm_sig}')")
            continue

        norm_doc = _normalize_type(param.type_name)

        if norm_doc != norm_sig:
            violations.append(
                f"  {param.arg_name}: docstring type '{param.type_name}' "
                f"!= signature type '{sig_type}' "
                f"(normalized: '{norm_doc}' vs '{norm_sig}')"
            )

    assert not violations, f"{file_path}::{name} has docstring param type mismatches:\n" + "\n".join(violations)


@pytest.mark.parametrize(
    "file_path, name, docstring, annotations, return_type, node_kind, own_annotations",
    [item for item in _DOCSTRINGS_WITH_ANNOTATIONS if item[5] == "function" and item[4] is not None],
    ids=[
        f"{fp}::{n}" for fp, n, _, _, rt, nk, _ in _DOCSTRINGS_WITH_ANNOTATIONS if nk == "function" and rt is not None
    ],
)
def test_docstring_return_type_matches_signature(
    file_path: str,
    name: str,
    docstring: str,
    annotations: dict[str, str],
    return_type: str | None,
    node_kind: str,
    own_annotations: dict[str, str],
):
    """Docstring Returns: type must match the return annotation."""
    if return_type is None:
        pytest.skip("No return annotation")
        return

    norm_sig = _normalize_type(return_type)
    if norm_sig == "None":
        pytest.skip("Returns None")
        return

    try:
        parsed = parse_docstring(docstring, style=DocstringStyle.GOOGLE)
    except Exception:
        pytest.skip(f"Could not parse docstring for {file_path}::{name}")
        return

    if not parsed.returns:
        pytest.skip("No Returns: section in docstring")
        return

    doc_return_type = parsed.returns.type_name

    # Fallback: docstring_parser can't handle union types with spaces
    if doc_return_type is None:
        doc_return_type = _extract_returns_type(docstring)

    if doc_return_type is None:
        pytest.fail(f"{file_path}::{name}: Returns: section missing type (should be '{norm_sig}')")
        return

    norm_doc = _normalize_type(doc_return_type)

    assert norm_doc == norm_sig, (
        f"{file_path}::{name}: return type mismatch: "
        f"docstring '{doc_return_type}' != signature '{return_type}' "
        f"(normalized: '{norm_doc}' vs '{norm_sig}')"
    )


# ── Continuation indentation tests ───────────────────────────────────────────


@pytest.mark.parametrize(
    "file_path, name, docstring, annotations, return_type, node_kind, own_annotations",
    _DOCSTRINGS_WITH_ANNOTATIONS,
    ids=[f"{fp}::{n}" for fp, n, *_ in _DOCSTRINGS_WITH_ANNOTATIONS],
)
def test_docstring_continuation_indentation(
    file_path: str,
    name: str,
    docstring: str,
    annotations: dict[str, str],
    return_type: str | None,
    node_kind: str,
    own_annotations: dict[str, str],
):
    """Continuation lines in docstring sections must be indented past the entry line."""
    violations = _find_continuation_indent_violations(docstring)
    if not violations:
        return

    details = "\n".join(f"  {section} line {lineno}: {text}" for section, lineno, text in violations)
    pytest.fail(f"{file_path}::{name} has continuation lines at entry indent (should be indented further):\n{details}")


# ── Documentation standard: module headers + class examples ──────────────────
# Every proto_language module (except package __init__ aggregators) has a header: summary,
# blank line, role overview, and an Examples: section with a ``>>>`` snippet. Every public
# behavioral class has an Examples: section with a ``>>>`` snippet; Pydantic models, enums,
# and other data shapes (dataclasses, NamedTuples, TypedDicts) document via Attributes:/values
# instead. See CLAUDE.md and notes/dev.md.

_PACKAGE_DIR = _REPO_ROOT / "proto_language"

# Bases (direct or inherited within proto_language) whose classes document via Attributes:/values.
_EXAMPLES_EXEMPT_BASES = {"BaseModel", "Enum", "IntEnum", "StrEnum", "NamedTuple", "TypedDict"}

# Shrinking ratchets of modules and classes that predate the package-wide standard. Delete an entry
# once it meets the standard; never add one — document the new module or class instead. The tests
# below keep both lists exact: an entry that now passes, or names nothing, fails the run.
_KNOWN_UNDOCUMENTED_MODULES: frozenset[str] = frozenset(
    {
        "proto_language/__main__.py",
        "proto_language/cli.py",
        "proto_language/constraint/constraint_registry.py",
        "proto_language/constraint/protein_quality/balanced_aa_constraint.py",
        "proto_language/constraint/protein_quality/overall_protein_quality_constraint.py",
        "proto_language/constraint/protein_quality/protein_complexity_constraint.py",
        "proto_language/constraint/protein_quality/protein_diversity_constraint.py",
        "proto_language/constraint/protein_quality/protein_domain_constraint.py",
        "proto_language/constraint/protein_quality/protein_length_constraint.py",
        "proto_language/constraint/protein_quality/protein_max_identity_constraint.py",
        "proto_language/constraint/protein_quality/protein_nearest_neighbor_gap_gini_constraint.py",
        "proto_language/constraint/protein_quality/protein_profile_hmm_constraint.py",
        "proto_language/constraint/protein_quality/protein_repetitiveness_constraint.py",
        "proto_language/constraint/protein_structure/boltz_binding_strength_constraint.py",
        "proto_language/constraint/protein_structure/gyration_radius_constraint.py",
        "proto_language/constraint/protein_structure/metal3d_probability_constraint.py",
        "proto_language/constraint/protein_structure/protein_globularity_constraint.py",
        "proto_language/constraint/protein_structure/protein_symmetry_ring_constraint.py",
        "proto_language/constraint/protein_structure/pyrosetta_interface_constraint.py",
        "proto_language/constraint/protein_structure/structure_confidence_constraint.py",
        "proto_language/constraint/protein_structure/structure_constraint_config.py",
        "proto_language/constraint/protein_structure/structure_ensemble_similarity_constraint.py",
        "proto_language/constraint/protein_structure/structure_geometry_constraint.py",
        "proto_language/constraint/protein_structure/structure_preparation.py",
        "proto_language/constraint/protein_structure/structure_similarity_constraint.py",
        "proto_language/constraint/rna_secondary_structure/structure_similarity_constraint.py",
        "proto_language/constraint/rna_splicing/alphagenome_splice_junction.py",
        "proto_language/constraint/rna_splicing/alphagenome_splice_site_usage.py",
        "proto_language/constraint/rna_splicing/splice_transformer_intron_boundary.py",
        "proto_language/constraint/rna_splicing/splice_transformer_specificity.py",
        "proto_language/constraint/sequence_alignment/gap_gini_constraint.py",
        "proto_language/constraint/sequence_annotation/alphagenome_interval_track_constraint.py",
        "proto_language/constraint/sequence_annotation/borzoi_chromatin_accessibility_morse_constraint.py",
        "proto_language/constraint/sequence_annotation/borzoi_track_activity_constraint.py",
        "proto_language/constraint/sequence_annotation/chromatin_accessibility_morse_utils.py",
        "proto_language/constraint/sequence_annotation/crispr_array_constraint.py",
        "proto_language/constraint/sequence_annotation/enformer_chromatin_accessibility_morse_constraint.py",
        "proto_language/constraint/sequence_annotation/malinois_activity_constraint.py",
        "proto_language/constraint/sequence_annotation/mirna_specificity_constraint.py",
        "proto_language/constraint/sequence_annotation/mmseqs_similarity_constraint.py",
        "proto_language/constraint/sequence_annotation/orf_length_constraint.py",
        "proto_language/constraint/sequence_annotation/promoter_strength_constraint.py",
        "proto_language/constraint/sequence_annotation/puffin_promoter_activity_constraint.py",
        "proto_language/constraint/sequence_annotation/seq_motif_constraint.py",
        "proto_language/constraint/sequence_annotation/sigma70_promoter_constraint.py",
        "proto_language/constraint/sequence_annotation/tracr_rna_constraint.py",
        "proto_language/constraint/sequence_composition/gc_content_constraint.py",
        "proto_language/constraint/sequence_composition/kmer_frequency_constraint.py",
        "proto_language/constraint/sequence_composition/max_homopolymer_constraint.py",
        "proto_language/constraint/sequence_composition/sequence_length_constraint.py",
        "proto_language/constraint/sequence_composition/specific_kmer_constraint.py",
        "proto_language/constraint/sequence_scoring/ablang_perplexity_constraint.py",
        "proto_language/constraint/sequence_scoring/esm2_perplexity_constraint.py",
        "proto_language/constraint/sequence_scoring/mpnn_perplexity_constraint.py",
        "proto_language/constraint/sequence_scoring/mpnn_sequence_probability_constraint.py",
        "proto_language/generator/esm2_generator.py",
        "proto_language/generator/esm3_generator.py",
        "proto_language/generator/evo1_generator.py",
        "proto_language/generator/evo2_generator.py",
        "proto_language/generator/fampnn_generator.py",
        "proto_language/generator/generator_registry.py",
        "proto_language/generator/ligandmpnn_generator.py",
        "proto_language/generator/mpnn_mutation_generator.py",
        "proto_language/generator/msa_generator.py",
        "proto_language/generator/position_weight_generator.py",
        "proto_language/generator/progen2_generator.py",
        "proto_language/generator/proteinmpnn_generator.py",
        "proto_language/generator/random_nucleotide_generator.py",
        "proto_language/generator/random_protein_generator.py",
        "proto_language/generator/semigreedy_mutation_generator.py",
        "proto_language/modal.py",
        "proto_language/optimizer/constraint_compiler/alphafold2_binder_provider.py",
        "proto_language/optimizer/constraint_compiler/base.py",
        "proto_language/optimizer/constraint_compiler/compiler.py",
        "proto_language/optimizer/constraint_compiler/esmfold_provider.py",
        "proto_language/optimizer/constraint_compiler/malinois_provider.py",
        "proto_language/optimizer/constraint_compiler/protenix_provider.py",
        "proto_language/optimizer/optimizer_registry.py",
        "proto_language/utils/alphafold2_binder.py",
        "proto_language/utils/base.py",
        "proto_language/utils/docs_api.py",
        "proto_language/utils/field_docs.py",
        "proto_language/utils/io.py",
        "proto_language/utils/logging_config.py",
        "proto_language/utils/ml_optimizers.py",
        "proto_language/utils/orf_selection.py",
        "proto_language/utils/pareto.py",
        "proto_language/utils/scheduling.py",
        "proto_language/utils/scoring.py",
        "proto_language/utils/sequence_matrices.py",
        "proto_language/utils/serialization.py",
    }
)
_KNOWN_CLASSES_WITHOUT_EXAMPLES: frozenset[str] = frozenset(
    {
        "proto_language/generator/fampnn_generator.py::FAMPNNGenerator",
        "proto_language/generator/mpnn_mutation_generator.py::MPNNMutationGenerator",
        "proto_language/generator/progen2_generator.py::ProGen2Generator",
        "proto_language/optimizer/constraint_compiler/alphafold2_binder_provider.py::AF2BinderGradientProvider",
        "proto_language/optimizer/constraint_compiler/base.py::GradientProvider",
        "proto_language/optimizer/constraint_compiler/compiler.py::DirectGradientProvider",
        "proto_language/optimizer/constraint_compiler/esmfold_provider.py::ESMFoldGradientProvider",
        "proto_language/optimizer/constraint_compiler/malinois_provider.py::MalinoisGradientProvider",
        "proto_language/utils/base.py::BaseRegistry",
        "proto_language/utils/gradients.py::GradientMerger",
        "proto_language/utils/gradients.py::MGDAMerger",
        "proto_language/utils/gradients.py::PCGradMerger",
        "proto_language/utils/gradients.py::WeightedSumMerger",
        "proto_language/utils/logging_config.py::ProtoLanguageOnlyFilter",
        "proto_language/utils/logging_config.py::SelectiveLevelFormatter",
        "proto_language/utils/ml_optimizers.py::Adam",
        "proto_language/utils/ml_optimizers.py::MLOptimizer",
        "proto_language/utils/ml_optimizers.py::SGD",
    }
)


def _module_header_problem(docstring: str | None) -> str | None:
    """Return why a module header misses the standard, or None when it meets it."""
    if docstring is None:
        return "missing module-level docstring"
    if "\n\n" not in docstring.strip():
        return "module header needs an extended description (summary + body)"
    if not _has_examples(docstring):
        return "module header needs an 'Examples:' section with a '>>>' snippet"
    return None


def _has_examples(docstring: str) -> bool:
    return ("Examples:" in docstring or "Example:" in docstring) and ">>>" in docstring


def _base_names(node: ast.ClassDef) -> list[str]:
    """Return the bare names of a class's bases (``pkg.Base`` -> ``Base``, ``Base[T]`` -> ``Base``)."""
    names = []
    for base in node.bases:
        target = base.value if isinstance(base, ast.Subscript) else base
        if isinstance(target, ast.Name):
            names.append(target.id)
        elif isinstance(target, ast.Attribute):
            names.append(target.attr)
    return names


def _is_dataclass(node: ast.ClassDef) -> bool:
    """Return whether a class is decorated with ``@dataclass`` (bare, called, or module-qualified)."""
    for decorator in node.decorator_list:
        target = decorator.func if isinstance(decorator, ast.Call) else decorator
        if (isinstance(target, ast.Name) and target.id == "dataclass") or (
            isinstance(target, ast.Attribute) and target.attr == "dataclass"
        ):
            return True
    return False


def _collect_documentation_targets() -> tuple[list[tuple[str, str | None]], list[tuple[str, str | None]]]:
    """Return (module_rows, class_rows) for the package-wide documentation standard.

    Module rows are ``(rel_path, module_docstring)`` for every module except ``__init__.py``.
    Class rows are ``("rel_path::ClassName", class_docstring)`` for public top-level classes that
    are not dataclasses and do not inherit, directly or through other proto_language classes, from
    an exempt base.
    """
    trees = []
    bases_by_class: dict[str, set[str]] = {}
    dataclass_names: set[str] = set()
    for py_file in sorted(_PACKAGE_DIR.rglob("*.py")):
        if _SKIP_DIRS & set(py_file.parts):
            continue
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        trees.append((py_file, tree))
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                bases_by_class.setdefault(node.name, set()).update(_base_names(node))
                if _is_dataclass(node):
                    dataclass_names.add(node.name)

    def is_exempt(name: str, seen: frozenset[str] = frozenset()) -> bool:
        if name in _EXAMPLES_EXEMPT_BASES or name in dataclass_names:
            return True
        return name not in seen and any(is_exempt(b, seen | {name}) for b in bases_by_class.get(name, ()))

    module_rows: list[tuple[str, str | None]] = []
    class_rows: list[tuple[str, str | None]] = []
    for py_file, tree in trees:
        rel_path = str(py_file.relative_to(_REPO_ROOT))
        if py_file.name != "__init__.py":
            module_rows.append((rel_path, ast.get_docstring(tree)))
        class_rows.extend(
            (f"{rel_path}::{node.name}", ast.get_docstring(node))
            for node in tree.body
            if isinstance(node, ast.ClassDef) and not node.name.startswith("_") and not is_exempt(node.name)
        )
    return module_rows, class_rows


_DOC_MODULES, _DOC_CLASSES = _collect_documentation_targets()


@pytest.mark.parametrize("file_path, docstring", _DOC_MODULES, ids=[fp for fp, _ in _DOC_MODULES])
def test_module_header_documented(file_path: str, docstring: str | None):
    """Every module has a header (summary, overview, Examples: with ``>>>``), bar the ratchet."""
    problem = _module_header_problem(docstring)
    if file_path in _KNOWN_UNDOCUMENTED_MODULES:
        assert problem is not None, (
            f"{file_path} now meets the module-header standard: delete it from _KNOWN_UNDOCUMENTED_MODULES."
        )
        return
    assert problem is None, (
        f"{file_path}: {problem}. Follow the module-header template in notes/dev.md; "
        "do not add the module to _KNOWN_UNDOCUMENTED_MODULES."
    )


@pytest.mark.parametrize("target, docstring", _DOC_CLASSES, ids=[t for t, _ in _DOC_CLASSES])
def test_class_has_examples(target: str, docstring: str | None):
    """Public behavioral classes carry an Examples: section with ``>>>``, bar the ratchet."""
    documented = docstring is not None and _has_examples(docstring)
    if target in _KNOWN_CLASSES_WITHOUT_EXAMPLES:
        assert not documented, f"{target} now has Examples: delete it from _KNOWN_CLASSES_WITHOUT_EXAMPLES."
        return
    assert documented, (
        f"{target}: public behavioral class needs an 'Examples:' section with a '>>>' snippet "
        "(Pydantic models and enums are exempt). Do not add it to _KNOWN_CLASSES_WITHOUT_EXAMPLES."
    )


def test_documentation_ratchets_name_existing_targets():
    """Ratchet entries must name a current module or non-exempt class (catches renames and deletions)."""
    stale_modules = sorted(_KNOWN_UNDOCUMENTED_MODULES - {fp for fp, _ in _DOC_MODULES})
    stale_classes = sorted(_KNOWN_CLASSES_WITHOUT_EXAMPLES - {t for t, _ in _DOC_CLASSES})
    assert not stale_modules, f"_KNOWN_UNDOCUMENTED_MODULES names no current module: {stale_modules}. Remove them."
    assert not stale_classes, (
        f"_KNOWN_CLASSES_WITHOUT_EXAMPLES names no current non-exempt class: {stale_classes}. Remove them."
    )
