"""Sequence: the atomic unit of design in the proto-language.

A Sequence is a typed string (``dna``, ``rna``, ``protein``, or ``ligand``) with character
validation, three metadata bags (free-form user metadata plus namespaced ``constraints`` and
``generators`` views), and two optional payloads: per-position ``logits`` for gradient-based
optimizers and a folded ``Structure`` for structure-conditioned workflows. Sequences are what
Generators propose and what Constraints score and annotate, so each optimization iteration
flows entirely through Sequence objects before survivors become a Segment's result. This module
also exports the alphabet constants (``DNA_NUCLEOTIDES``, ``RNA_NUCLEOTIDES``,
``PROTEIN_AMINO_ACIDS``) and helpers ``detect_sequence_type``, ``create_concatenated_sequence``,
and ``validate_smiles``.

Examples:
    >>> from proto_language.core import Sequence
    >>> seq = Sequence(sequence="ACGTACGT", sequence_type="dna")
    >>> len(seq)  # 8
    >>> seq.sequence_type  # 'dna'
    >>> seq.ordered_vocab()  # ['A', 'C', 'G', 'T']

    >>> from proto_language.core import detect_sequence_type
    >>> detect_sequence_type("ACGUACGU")  # 'rna'
"""

import copy
import logging
from collections.abc import Iterable
from typing import Any, Literal

import numpy as np
from proto_tools.entities.structures import Structure

logger = logging.getLogger(__name__)

# Valid characters for different sequence types
DNA_NUCLEOTIDES = "ACGT"
RNA_NUCLEOTIDES = "ACGU"
PROTEIN_AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"

# MEMORY OPTIMIZATION FOR DEEPCOPYING: shared default character sets (frozenset for immutability)
_DEFAULT_DNA_CHARS: frozenset[str] = frozenset(DNA_NUCLEOTIDES)
_DEFAULT_RNA_CHARS: frozenset[str] = frozenset(RNA_NUCLEOTIDES)
_DEFAULT_PROTEIN_CHARS: frozenset[str] = frozenset(PROTEIN_AMINO_ACIDS)


# Type alias for supported biological sequence types
SequenceType = Literal["dna", "rna", "protein", "ligand"]


# Reserved keys in the computed .metadata property: the .metadata view injects
# these identity fields, so user-provided metadata must not use them.
_RESERVED_METADATA_KEYS = frozenset({"sequence", "sequence_length", "constraints", "generators"})


class Sequence:
    """Internal data structure for the basic unit of the programming language.

    Represents a single DNA, RNA, protein, or ligand sequence. The class enforces
    sequence type constraints and maintains metadata that gets updated when the
    sequence changes.

    For ligands, we assume SMILES string representations. Because there is no
    authoritative set of characters, and SMILES strings have a unique syntax,
    the validation relies on RDKit.

    Validation is performed on all sequences. Invalid genetic characters or SMILES
    syntax results in a warning but does not terminate the program.

    Examples:
        >>> from proto_language.core import Sequence
        >>> seq = Sequence(sequence="ACGTACGT", sequence_type="dna")
        >>> len(seq)  # 8
        >>> seq.sequence_type  # 'dna'
        >>> seq.ordered_vocab()  # ['A', 'C', 'G', 'T']
    """

    def __init__(
        self,
        sequence: str = "",
        sequence_type: SequenceType = "dna",
        valid_chars: set[str] | frozenset[str] | None = None,
        metadata: dict[str, Any] | None = None,
        logits: np.ndarray | None = None,
        structure: Structure | None = None,
    ) -> None:
        """Initialize a Sequence with sequence data and metadata.

        Args:
            sequence (str): The biological sequence string. Defaults to empty string.
            sequence_type (SequenceType): Type of biological sequence ("dna", "rna", "protein", or "ligand"). Defaults to "dna".
            valid_chars (set[str] | frozenset[str] | None): Optional custom set of valid characters for sequence validation.
                If provided, overrides the default character set for the sequence_type.
            metadata (dict[str, Any] | None): Additional data associated with this sequence.
            logits (np.ndarray | None): Optional continuous relaxation as unnormalized
                log-probabilities over the alphabet at each position. Shape
                ``(L, vocab_size)``. Used by gradient-based optimizers.
            structure (Structure | None): Optional predicted 3D structure (PDB/CIF coordinates)
                associated with this sequence. Used by structure-conditioned workflows.
        """
        self._sequence_type: SequenceType = sequence_type
        # Normalize custom valid_chars to frozenset so deepcopies share the
        # reference; defaults reuse shared module-level frozensets.
        if valid_chars:
            self._valid_chars: frozenset[str] | None = frozenset(valid_chars)
        elif self._sequence_type == "dna":
            self._valid_chars = _DEFAULT_DNA_CHARS
        elif self._sequence_type == "rna":
            self._valid_chars = _DEFAULT_RNA_CHARS
        elif self._sequence_type == "protein":
            self._valid_chars = _DEFAULT_PROTEIN_CHARS
        elif self._sequence_type == "ligand":
            self._valid_chars = None  # Validation handled by RDKit.
        else:
            raise ValueError(
                f"Unsupported sequence_type {self._sequence_type!r}; valid: 'dna', 'rna', 'protein', 'ligand'"
            )

        self._validate_sequence(sequence)
        self._sequence: str = sequence
        self._metadata: dict[str, Any] = dict(metadata) if metadata else {}
        self._constraints_metadata: dict[str, Any] = {}
        self._generator_metadata: dict[str, dict[str, Any]] = {}

        self._logits: np.ndarray | None = None
        self.logits = logits  # validates via setter
        self.structure: Structure | None = structure

        # Warn about reserved key collisions in user-provided metadata
        if self._metadata:
            collisions = _RESERVED_METADATA_KEYS & self._metadata.keys()
            if collisions:
                logger.warning(
                    "Sequence metadata contains reserved keys %s that will be overwritten by identity fields",
                    collisions,
                )

    def _validate_sequence(self, sequence: str) -> None:
        """Validate that genetic sequences contain only allowed characters for their types.

        or that ligand sequences follow the RDKit SMILES syntax.

        Args:
            sequence (str): The sequence string to validate.

        Invalid genetic characters are logged as a warning, not raised.
        """
        if self.sequence_type == "ligand":
            validate_smiles(sequence)
            return

        assert self._valid_chars is not None  # noqa: S101 -- mypy type narrowing
        invalid_chars = _return_invalid_chars(sequence, self._valid_chars)
        if invalid_chars:
            logger.warning(
                "Invalid characters %s; valid: %s",
                ", ".join(invalid_chars),
                ", ".join(sorted(self._valid_chars)),
            )

    @property
    def sequence_type(self) -> SequenceType:
        """Sequence type (read-only after construction)."""
        return self._sequence_type

    @property
    def valid_chars(self) -> frozenset[str] | None:
        """Valid characters for this sequence (read-only, immutable frozenset)."""
        return self._valid_chars

    def ordered_vocab(self) -> list[str]:
        """Canonical alphabet for the sequence's type, filtered to ``valid_chars``.

        Canonical order is preserved; any custom ``valid_chars`` outside the canonical
        alphabet are appended alphabetically. Raises ``ValueError`` for ligands.
        """
        if self._sequence_type == "ligand":
            raise ValueError("Sequence is a ligand; no fixed vocab.")
        canonical = {"dna": DNA_NUCLEOTIDES, "rna": RNA_NUCLEOTIDES, "protein": PROTEIN_AMINO_ACIDS}[
            self._sequence_type
        ]
        valid = set(self._valid_chars or ())
        return [c for c in canonical if c in valid] + sorted(valid - set(canonical))

    @property
    def metadata(self) -> dict[str, Any]:
        """Computed read-only view combining identity, user metadata, constraints, and generators.

        Identity fields (sequence, sequence_length, constraints, generators)
        always take precedence over user-provided metadata with the same keys.
        Non-finite floats (NaN/Inf) are converted to None for JSON compatibility.
        """
        from proto_language.utils.serialization import make_json_safe

        result = dict(self._metadata)
        result["sequence"] = self._sequence
        result["sequence_length"] = len(self._sequence)
        result["constraints"] = self._constraints_metadata
        result["generators"] = self._generator_metadata
        return make_json_safe(result)  # type: ignore[no-any-return]

    @property
    def sequence(self) -> str:
        """Get the current sequence string.

        Returns:
            str: The sequence string.
        """
        return self._sequence

    @sequence.setter
    def sequence(self, new_sequence: str) -> None:
        """Set a new sequence string with validation (invalid characters are warned about).

        Args:
            new_sequence (str): The new sequence string to set.
        """
        self._validate_sequence(new_sequence)
        self._sequence = new_sequence

    def set_placeholder(self, length: int) -> None:
        """Fill with ``length`` unknown residues (``'X'``) for a generator to replace, skipping validation.

        Args:
            length (int): Number of placeholder positions.
        """
        self._sequence = "X" * length

    @property
    def logits(self) -> np.ndarray | None:
        """Continuous relaxation as logits over the alphabet (read/write).

        Returns:
            np.ndarray | None: Shape ``(L, vocab_size)`` when set, ``None`` for discrete-only sequences.
        """
        return self._logits

    @logits.setter
    def logits(self, value: np.ndarray | None) -> None:
        if value is not None and value.ndim != 2:
            raise ValueError(f"logits must be 2D (L, vocab_size), got shape {value.shape}")
        self._logits = value

    def __len__(self) -> int:
        """Get the length of the sequence.

        Returns:
            int: Number of characters in the sequence.
        """
        return len(self._sequence)

    def __str__(self) -> str:
        """Get the sequence as a string.

        Returns:
            str: The sequence string.
        """
        return self._sequence

    def __getitem__(self, key: int | slice) -> str:
        """Support subscripting and slicing of the sequence.

        Args:
            key (int | slice): Index or slice object.

        Returns:
            str: Character at index or substring for slice.
        """
        return self._sequence[key]

    def __deepcopy__(self, memo: dict[int, Any]) -> "Sequence":
        """Optimized deepcopy: share stable data, only copy mutable dicts.

        - _valid_chars, _sequence_type, _sequence: Immutable, share reference
        - _metadata, _constraints_metadata, _generator_metadata: Mutable, must deep copy
        - _logits: ndarray, copy if present
        - structure: Pydantic BaseModel, treated as immutable by convention — do not mutate after construction
        """
        new_seq = object.__new__(Sequence)
        new_seq._sequence = self._sequence
        new_seq._sequence_type = self._sequence_type
        new_seq._valid_chars = self._valid_chars
        new_seq._metadata = copy.deepcopy(self._metadata, memo)
        new_seq._constraints_metadata = copy.deepcopy(self._constraints_metadata, memo)
        new_seq._generator_metadata = copy.deepcopy(self._generator_metadata, memo)
        new_seq._logits = self._logits.copy() if self._logits is not None else None
        new_seq.structure = self.structure
        memo[id(self)] = new_seq
        return new_seq

    def to_dict(self, *, include_logits: bool = False, include_structure: bool = False) -> dict[str, Any]:
        """Serialize Sequence to a JSON-safe dictionary.

        Sorts ``valid_chars`` for reproducible exports and runs metadata payloads
        through :func:`make_json_safe` (NaN/Inf become ``None``). ``logits`` stores
        its shape so empty ``(0, vocab)`` arrays survive the round-trip.
        """
        from proto_language.utils.serialization import make_json_safe

        result: dict[str, Any] = {
            "sequence": self._sequence,
            "sequence_type": self.sequence_type,
            "valid_chars": sorted(self._valid_chars) if self._valid_chars else None,
            "metadata": make_json_safe(copy.deepcopy(self._metadata)) if self._metadata else {},
            "constraints": make_json_safe(copy.deepcopy(self._constraints_metadata))
            if self._constraints_metadata
            else {},
            "generators": make_json_safe(copy.deepcopy(self._generator_metadata)) if self._generator_metadata else {},
        }
        if include_logits and self._logits is not None:
            result["logits"] = self._logits.tolist()
            result["logits_shape"] = list(self._logits.shape)
        if include_structure and self.structure is not None:
            result["structure"] = self.structure.model_dump()
        return result

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Sequence":
        """Deserialize Sequence from dictionary."""
        if data.get("valid_chars"):
            chars = frozenset(data["valid_chars"])
            if chars == _DEFAULT_DNA_CHARS:
                valid_chars = _DEFAULT_DNA_CHARS
            elif chars == _DEFAULT_RNA_CHARS:
                valid_chars = _DEFAULT_RNA_CHARS
            elif chars == _DEFAULT_PROTEIN_CHARS:
                valid_chars = _DEFAULT_PROTEIN_CHARS
            else:
                valid_chars = chars
        else:
            valid_chars = None
        if data.get("logits") is not None:
            logits = np.array(data["logits"], dtype=np.float64)
            # Restore explicit shape so empty (0, vocab) arrays survive the round-trip.
            logits_shape = data.get("logits_shape")
            if logits_shape is not None:
                logits = logits.reshape(tuple(logits_shape))
        else:
            logits = None
        structure_data = data.get("structure")
        structure = Structure(**copy.deepcopy(structure_data)) if structure_data is not None else None
        seq = cls(
            sequence=data["sequence"],
            sequence_type=data["sequence_type"],
            valid_chars=valid_chars,
            metadata=copy.deepcopy(data.get("metadata")) or None,
            logits=logits,
            structure=structure,
        )
        seq._constraints_metadata = copy.deepcopy(data.get("constraints") or {})
        seq._generator_metadata = copy.deepcopy(data.get("generators") or {})
        return seq


def create_concatenated_sequence(
    subsequences: Iterable[Sequence], segment_labels: list[str | None] | None = None
) -> Sequence:
    """Concatenate subsequences into a single Sequence object.

    Args:
        subsequences (Iterable[Sequence]): Iterable of Sequence objects to concatenate
        segment_labels (list[str | None] | None): Optional list of segment labels for metadata nesting

    Returns:
        Sequence: Single Sequence with concatenated content. If segment_labels provided,
            includes segment metadata nested under _metadata["segments"][label].
    """
    seq_list = list(subsequences)
    if not seq_list:
        raise ValueError("Cannot concatenate an empty sequence list")
    combined_sequence_string = "".join(seq.sequence for seq in seq_list)

    joined_seq = Sequence(
        sequence=combined_sequence_string,
        sequence_type=seq_list[0].sequence_type,
        valid_chars=seq_list[0].valid_chars,
    )

    # Merge segment metadata if labels provided
    if segment_labels:
        if len(segment_labels) != len(seq_list):
            raise ValueError(
                f"Length mismatch: {len(segment_labels)} labels provided but {len(seq_list)} sequences to concatenate"
            )
        segments_metadata = {
            label: {
                **copy.deepcopy(seq._metadata),
                "constraints": copy.deepcopy(seq._constraints_metadata),
                "generators": copy.deepcopy(seq._generator_metadata),
            }
            for label, seq in zip(segment_labels, seq_list, strict=False)
        }
        joined_seq._metadata["segments"] = segments_metadata
    return joined_seq


# =============================================================================
# Sequence Validation Helpers
# =============================================================================
def _return_invalid_chars(sequence: str, valid_chars: set[str] | frozenset[str]) -> set[str]:
    """Return the invalid characters in a sequence given a set of valid characters.

    Args:
        sequence (str): The sequence string to validate.
        valid_chars (set[str] | frozenset[str]): The set of valid characters.

    Returns:
        set[str]: The set of invalid characters.
    """
    return set(sequence) - valid_chars


def return_invalid_dna_chars(
    sequence: str,
    additional_valid_chars: str | None = None,
) -> set[str]:
    """Helper function that returns the invalid characters in a DNA sequence.

    Args:
        sequence (str): The sequence string to validate.
        additional_valid_chars (str | None): Additional valid characters to add to the default DNA characters.

    Returns:
        Set[str]: The set of invalid characters.
    """
    if additional_valid_chars is None:
        additional_valid_chars = ""

    valid_chars = DNA_NUCLEOTIDES + additional_valid_chars

    return _return_invalid_chars(sequence, set(valid_chars))


def return_invalid_rna_chars(
    sequence: str,
    additional_valid_chars: str | None = None,
) -> set[str]:
    """Helper function that returns the invalid characters in a RNA sequence.

    Args:
        sequence (str): The sequence string to validate.
        additional_valid_chars (str | None): Additional valid characters to add to the default RNA characters.

    Returns:
        Set[str]: The set of invalid characters.
    """
    if additional_valid_chars is None:
        additional_valid_chars = ""

    valid_chars = RNA_NUCLEOTIDES + additional_valid_chars
    return _return_invalid_chars(sequence, set(valid_chars))


def return_invalid_nucleotide_chars(
    sequence: str,
    additional_valid_chars: str | None = None,
) -> set[str]:
    """Helper function that returns the invalid characters in a nucleotide sequence.

    Args:
        sequence (str): The sequence string to validate.
        additional_valid_chars (str | None): Additional valid characters to add to the default nucleotide characters.

    Returns:
        Set[str]: The set of invalid characters.
    """
    if additional_valid_chars is None:
        additional_valid_chars = ""

    valid_chars = DNA_NUCLEOTIDES + RNA_NUCLEOTIDES + additional_valid_chars
    return _return_invalid_chars(sequence, set(valid_chars))


def return_invalid_protein_chars(
    sequence: str,
    additional_valid_chars: str | None = None,
) -> set[str]:
    """Return the invalid characters in a protein sequence.

    Args:
        sequence (str): The sequence string to validate.
        additional_valid_chars (str | None): Additional valid characters to add to the default protein amino acids.

    Returns:
        Set[str]: The set of invalid characters.
    """
    if additional_valid_chars is None:
        additional_valid_chars = ""

    valid_chars = PROTEIN_AMINO_ACIDS + additional_valid_chars
    return _return_invalid_chars(sequence, set(valid_chars))


def validate_smiles(smiles: str, verbose: bool = True) -> bool:
    """Validate SMILES string using RDKit if available.

    Args:
        smiles (str): The SMILES string to validate.
        verbose (bool): Print warnings.

    Returns:
        bool: True if valid SMILES, False if invalid or RDKit unavailable.
    """
    from rdkit import Chem

    mol: object = Chem.MolFromSmiles(smiles)
    if mol is None:
        if verbose:
            logger.warning("RDKit could not parse SMILES %r; not a valid molecule", smiles)
        return False
    return True


def detect_sequence_type(sequence: str) -> str:
    """Attempts to determine the type of a sequence based on the characters it contains.

    Starts with more specific sequence types (less characters allowed) and works
    its way down to the least specific. Returns "unknown" if the sequence type
    cannot be determined.

    Note that there are ambiguous cases (e.g., "CCCCCC" could be DNA, RNA, protein, or
    ligand SMILES). Prority is: DNA, RNA, protein, ligand.

    Args:
        sequence (str): The sequence string to detect the type of.

    Returns:
       str: The type of the sequence ("dna", "rna", "protein", "ligand", or "unknown").
    """
    # DNA ================================================================
    invalid_chars = return_invalid_dna_chars(sequence, additional_valid_chars="N")
    if not invalid_chars:
        return "dna"

    # RNA ================================================================
    invalid_chars = return_invalid_rna_chars(sequence, additional_valid_chars="TN")
    if not invalid_chars:
        return "rna"

    # Protein =============================================================
    invalid_chars = return_invalid_protein_chars(sequence, additional_valid_chars="X*")
    if not invalid_chars:
        return "protein"

    # Ligand/SMILES ========================================================
    if validate_smiles(sequence, verbose=False):
        return "ligand"

    # Otherwise, return unknown
    return "unknown"
