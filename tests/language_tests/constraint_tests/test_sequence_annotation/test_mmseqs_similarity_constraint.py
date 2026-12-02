"""Tests the MMseqs2 similarity constraint for protein sequences."""

from unittest.mock import patch

import pytest
from proto_tools import (
    ORF,
    Mmseqs2Hit,
    Mmseqs2SearchProteinsConfig,
    Mmseqs2SearchProteinsOutput,
    Mmseqs2SequenceSearchResult,
    OrfipyOutput,
    OrfPredictionResult,
    ProdigalOutput,
)

from proto_language.constraint import (
    ConstraintRegistry,
    mmseqs_similarity_constraint,
)
from proto_language.constraint.sequence_annotation.mmseqs_similarity_constraint import (
    MMseqsSimilarityConfig,
)
from proto_language.core import Constraint, Segment


class TestMMseqsSimilarityConstraint:
    """Tests for MMseqs2 similarity constraint."""

    @pytest.fixture
    def dummy_db_path(self, tmp_path):
        """Create a dummy database path."""
        db_path = tmp_path / "test_db"
        db_path.mkdir()
        return str(db_path)

    def _create_mock_output(self, results):
        """Helper to create mock output with success=True."""
        return Mmseqs2SearchProteinsOutput(
            metadata={},
            results=results,
            success=True,
        )

    def test_config_validation(self, dummy_db_path):
        """Test configuration validation."""
        config = MMseqsSimilarityConfig(
            min_similarity=80.0,
            max_similarity=100.0,
            mmseqs_db=dummy_db_path,
        )

        assert config.min_similarity == 80.0
        assert config.max_similarity == 100.0
        assert config.mmseqs_db == dummy_db_path

    def test_with_mocked_mmseqs(self, dummy_db_path):
        """Test constraint with mocked MMseqs2 results."""
        segment = Segment(sequence="MVLSPADKTNVKAAW", sequence_type="protein")

        config = MMseqsSimilarityConfig(
            min_similarity=80.0,
            max_similarity=100.0,
            mmseqs_db=dummy_db_path,
            mmseqs_config=Mmseqs2SearchProteinsConfig(threads=1),
        )

        # Mock MMseqs2 search with new output structure
        with patch(
            "proto_language.constraint.sequence_annotation.mmseqs_similarity_constraint.run_mmseqs2_search_proteins"
        ) as mock_mmseqs:
            mock_mmseqs.return_value = self._create_mock_output(
                [
                    Mmseqs2SequenceSearchResult(
                        query_id="seq_0",
                        query_sequence="MVLSPADKTNVKAAW",
                        hits=[
                            Mmseqs2Hit(target_id="hit1", pident=90.0, evalue=1e-10),
                        ],
                    )
                ]
            )

            constraint = Constraint(
                inputs=[segment],
                function=mmseqs_similarity_constraint,
                function_config=config,
            )

            scores = constraint.evaluate()
            assert len(scores) == 1
            assert isinstance(scores[0], float)
            assert scores[0] >= 0.0

            constraints = segment.proposal_sequences[0]._constraints_metadata
            data = constraints["mmseqs_similarity_constraint"]["data"]
            results = data["mmseqs_results"]
            assert len(results) == 1
            assert results[0]["pident"] == 90.0
            assert "unique_orfs_with_hits" in data

    def test_no_hits_scenario(self, dummy_db_path):
        """Test when no MMseqs2 hits are found."""
        segment = Segment(sequence="MVLSP", sequence_type="protein")

        config = MMseqsSimilarityConfig(
            min_similarity=80.0,
            max_similarity=100.0,
            mmseqs_db=dummy_db_path,
        )

        # Mock MMseqs2 with no results
        with patch(
            "proto_language.constraint.sequence_annotation.mmseqs_similarity_constraint.run_mmseqs2_search_proteins"
        ) as mock_mmseqs:
            mock_mmseqs.return_value = self._create_mock_output(
                [
                    Mmseqs2SequenceSearchResult(
                        query_id="seq_0",
                        query_sequence="MVLSP",
                        hits=[],  # No hits
                    )
                ]
            )

            constraint = Constraint(
                inputs=[segment],
                function=mmseqs_similarity_constraint,
                function_config=config,
            )

            scores = constraint.evaluate()
            assert len(scores) == 1
            # Score depends on implementation - MAX_ENERGY (1.0) for no hits
            assert isinstance(scores[0], float)
            assert scores[0] == 1.0  # MAX_ENERGY

    def test_registry_integration(self):
        """Test that constraint is properly registered."""
        spec = ConstraintRegistry.get("mmseqs-gene-similarity")
        assert spec.key == "mmseqs-gene-similarity"
        assert spec.label == "Gene/Protein Similarity"  # Actual label in registry
        assert "protein" in spec.supported_sequence_types

    def test_dna_sequence_with_orf_prediction(self, dummy_db_path):
        """DNA is scored through the ORFs Prodigal predicts, which are searched with MMseqs2."""
        segment = Segment(sequence="ATGGTGCTGAGCCCGGCGGACAAGTAA", sequence_type="dna")

        config = MMseqsSimilarityConfig(
            min_similarity=80.0,
            max_similarity=100.0,
            mmseqs_db=dummy_db_path,
        )

        orf = ORF(
            parent_id="seq_0",
            orf_id="gene_1",
            strand="+",
            frame=1,
            amino_acid_sequence="MVLSPADK",
            nucleotide_sequence="ATGGTGCTGAGCCCGGCGGACAAGTAA",
            amino_acid_length=8,
            nucleotide_length=27,
            nucleotide_start=1,
            nucleotide_end=27,
        )
        prodigal_output = ProdigalOutput(metadata={}, results=[OrfPredictionResult(orfs=[orf])])
        mmseqs_output = self._create_mock_output(
            [
                Mmseqs2SequenceSearchResult(
                    query_id="seq_0",
                    query_sequence="MVLSPADK",
                    hits=[Mmseqs2Hit(target_id="hit1", pident=85.0, evalue=1e-10)],
                )
            ]
        )

        module = "proto_language.constraint.sequence_annotation.mmseqs_similarity_constraint"
        with (
            patch(f"{module}.run_prodigal_prediction", return_value=prodigal_output) as mock_prodigal,
            patch(f"{module}.run_mmseqs2_search_proteins", return_value=mmseqs_output) as mock_mmseqs,
        ):
            constraint = Constraint(
                inputs=[segment],
                function=mmseqs_similarity_constraint,
                function_config=config,
            )
            scores = constraint.evaluate()

        assert mock_prodigal.call_args.kwargs["inputs"].input_sequences == ["ATGGTGCTGAGCCCGGCGGACAAGTAA"]
        assert mock_mmseqs.call_args.args[0].query_sequences == ["MVLSPADK"]
        assert scores == [0.0]  # the one hit (85%) is inside [80, 100]
        data = segment.proposal_sequences[0]._constraints_metadata["mmseqs_similarity_constraint"]["data"]
        assert [o["orf_id"] for o in data["prodigal_orfs"]] == ["gene_1"]

    def test_multiple_hits_per_sequence(self, dummy_db_path):
        """Test handling of multiple hits per sequence."""
        segment = Segment(sequence="MVLSPADKTNVKAAW", sequence_type="protein")

        config = MMseqsSimilarityConfig(
            min_similarity=80.0,
            max_similarity=100.0,
            mmseqs_db=dummy_db_path,
        )

        # Mock MMseqs2 with multiple hits for the single protein
        with patch(
            "proto_language.constraint.sequence_annotation.mmseqs_similarity_constraint.run_mmseqs2_search_proteins"
        ) as mock_mmseqs:
            mock_mmseqs.return_value = self._create_mock_output(
                [
                    Mmseqs2SequenceSearchResult(
                        query_id="seq_0",
                        query_sequence="MVLSPADKTNVKAAW",
                        hits=[
                            Mmseqs2Hit(target_id="hit1", pident=95.0, evalue=1e-50),
                            Mmseqs2Hit(target_id="hit2", pident=85.0, evalue=1e-30),
                            Mmseqs2Hit(target_id="hit3", pident=75.0, evalue=1e-20),  # Below threshold
                        ],
                    )
                ]
            )

            constraint = Constraint(
                inputs=[segment],
                function=mmseqs_similarity_constraint,
                function_config=config,
            )

            scores = constraint.evaluate()
            assert len(scores) == 1
            assert isinstance(scores[0], float)

            # Check metadata shows correct hit counts
            constraints = segment.proposal_sequences[0]._constraints_metadata
            data = constraints["mmseqs_similarity_constraint"]["data"]
            assert data["total_orfs_with_hits"] == 3
            # 2 hits are within range (85 and 95), 1 is below (75)
            assert data["orfs_with_acceptable_similarity"] == 2
            # A single protein is exactly one ORF, so unique_orfs_with_hits is 1
            # regardless of how many hits that ORF produced (not the hit count, 3).
            assert data["unique_orfs_with_hits"] == 1

    def test_multiple_proposals_in_segment(self, dummy_db_path):
        """Test constraint with multiple proposal sequences in a single segment."""
        # Create a segment with multiple proposals
        segment = Segment(sequence="MVLSPADKTN", sequence_type="protein")
        # Add another proposal sequence
        from proto_language.core import Sequence

        segment.proposal_sequences.append(Sequence("MKLLVVAAAA", "protein"))

        config = MMseqsSimilarityConfig(
            min_similarity=80.0,
            max_similarity=100.0,
            mmseqs_db=dummy_db_path,
        )

        # Mock MMseqs2 with results for both proteins
        with patch(
            "proto_language.constraint.sequence_annotation.mmseqs_similarity_constraint.run_mmseqs2_search_proteins"
        ) as mock_mmseqs:
            # The constraint evaluates proposals one at a time in batched mode
            # but mmseqs_similarity_constraint processes all proteins at once
            # So mock needs to handle calls for each proposal
            def mock_side_effect(inputs, config):
                # Return appropriate number of results based on input
                results = [
                    Mmseqs2SequenceSearchResult(
                        query_id=f"seq_{i}",
                        query_sequence=seq,
                        hits=[Mmseqs2Hit(target_id=f"hit_{i}", pident=90.0, evalue=1e-10)],
                    )
                    for i, seq in enumerate(inputs.query_sequences)
                ]
                return Mmseqs2SearchProteinsOutput(metadata={}, results=results, success=True)

            mock_mmseqs.side_effect = mock_side_effect

            constraint = Constraint(
                inputs=[segment],
                function=mmseqs_similarity_constraint,
                function_config=config,
            )

            scores = constraint.evaluate()
            # Should have 2 scores, one for each proposal
            assert len(scores) == 2
            assert all(isinstance(s, float) for s in scores)

    def test_score_within_acceptable_range(self, dummy_db_path):
        """Test that scores are 0 when hits are within acceptable range."""
        segment = Segment(sequence="MVLSPADKTNVKAAW", sequence_type="protein")

        config = MMseqsSimilarityConfig(
            min_similarity=80.0,
            max_similarity=100.0,
            mmseqs_db=dummy_db_path,
        )

        with patch(
            "proto_language.constraint.sequence_annotation.mmseqs_similarity_constraint.run_mmseqs2_search_proteins"
        ) as mock_mmseqs:
            mock_mmseqs.return_value = self._create_mock_output(
                [
                    Mmseqs2SequenceSearchResult(
                        query_id="seq_0",
                        query_sequence="MVLSPADKTNVKAAW",
                        hits=[
                            Mmseqs2Hit(target_id="hit1", pident=90.0, evalue=1e-10),  # Within range
                        ],
                    )
                ]
            )

            constraint = Constraint(
                inputs=[segment],
                function=mmseqs_similarity_constraint,
                function_config=config,
            )

            scores = constraint.evaluate()
            assert len(scores) == 1
            # Score should be 0.0 (MIN_ENERGY) when all hits are within range
            assert scores[0] == 0.0

    def test_score_outside_acceptable_range(self, dummy_db_path):
        """Test that scores are non-zero when hits are outside acceptable range."""
        segment = Segment(sequence="MVLSPADKTNVKAAW", sequence_type="protein")

        config = MMseqsSimilarityConfig(
            min_similarity=80.0,
            max_similarity=100.0,
            mmseqs_db=dummy_db_path,
        )

        with patch(
            "proto_language.constraint.sequence_annotation.mmseqs_similarity_constraint.run_mmseqs2_search_proteins"
        ) as mock_mmseqs:
            mock_mmseqs.return_value = self._create_mock_output(
                [
                    Mmseqs2SequenceSearchResult(
                        query_id="seq_0",
                        query_sequence="MVLSPADKTNVKAAW",
                        hits=[
                            Mmseqs2Hit(target_id="hit1", pident=50.0, evalue=1e-10),  # Below min
                        ],
                    )
                ]
            )

            constraint = Constraint(
                inputs=[segment],
                function=mmseqs_similarity_constraint,
                function_config=config,
            )

            scores = constraint.evaluate()
            assert len(scores) == 1
            # Score should be > 0 when hits are outside range
            assert scores[0] > 0.0

    def test_unique_orfs_counts_distinct_orfs_with_hits(self, dummy_db_path):
        """Regression: unique_orfs_with_hits counts distinct ORFs, not hit pairs.

        A DNA sequence yields three ORFs; two of them get database hits (one with
        two hits) and the third gets none. ``unique_orfs_with_hits`` must be 2 (two
        distinct ORFs with >= 1 hit), while ``total_orfs_with_hits`` is the 3-hit total.
        """
        segment = Segment(sequence="ATGGTGCTGAGCCCGGCGGACAAGTAA", sequence_type="dna")

        config = MMseqsSimilarityConfig(
            min_similarity=80.0,
            max_similarity=100.0,
            mmseqs_db=dummy_db_path,
            orf_predictor="orfipy",
        )

        def make_orf(orf_id: str, aa: str, start: int, end: int) -> ORF:
            return ORF(
                parent_id="seq_0",
                orf_id=orf_id,
                strand="+",
                frame=1,
                amino_acid_sequence=aa,
                nucleotide_sequence="A" * (end - start + 1),
                amino_acid_length=len(aa),
                nucleotide_length=end - start + 1,
                nucleotide_start=start,
                nucleotide_end=end,
            )

        orfipy_output = OrfipyOutput(
            metadata={},
            success=True,
            results=[
                OrfPredictionResult(
                    orfs=[
                        make_orf("gene_1", "MVLSP", 1, 15),
                        make_orf("gene_2", "MKLLV", 4, 18),
                        make_orf("gene_3", "MAAAA", 7, 21),
                    ]
                )
            ],
        )

        # ORF 0 -> two hits, ORF 1 -> no hits, ORF 2 -> one hit.
        mmseqs_output = self._create_mock_output(
            [
                Mmseqs2SequenceSearchResult(
                    query_id="seq_0",
                    query_sequence="MVLSP",
                    hits=[
                        Mmseqs2Hit(target_id="hit1", pident=95.0, evalue=1e-50),
                        Mmseqs2Hit(target_id="hit2", pident=90.0, evalue=1e-30),
                    ],
                ),
                Mmseqs2SequenceSearchResult(query_id="seq_0", query_sequence="MKLLV", hits=[]),
                Mmseqs2SequenceSearchResult(
                    query_id="seq_0",
                    query_sequence="MAAAA",
                    hits=[Mmseqs2Hit(target_id="hit3", pident=85.0, evalue=1e-20)],
                ),
            ]
        )

        module = "proto_language.constraint.sequence_annotation.mmseqs_similarity_constraint"
        with (
            patch(f"{module}.run_orfipy_prediction", return_value=orfipy_output),
            patch(f"{module}.run_mmseqs2_search_proteins", return_value=mmseqs_output),
        ):
            constraint = Constraint(
                inputs=[segment],
                function=mmseqs_similarity_constraint,
                function_config=config,
            )
            constraint.evaluate()

        data = segment.proposal_sequences[0]._constraints_metadata["mmseqs_similarity_constraint"]["data"]
        assert data["total_orfs_with_hits"] == 3  # three hit pairs across all ORFs
        assert data["unique_orfs_with_hits"] == 2  # two distinct ORFs produced hits
