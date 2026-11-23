"""De novo monomer design or motif scaffolding with the RFdiffusion3 + ProteinMPNN generators.

Without ``--motif-structure`` the ``rfdiffusion-mpnn-monomer`` generator diffuses
unconditional backbones of ``--length`` residues. With ``--motif-structure`` and ``--contig``
the ``rfdiffusion-mpnn-motif-scaffold`` generator keeps the contig's motif residues (input
coordinates and residue identities) and diffuses the rest; the segment length is the contig's
total length. Either way ProteinMPNN designs each backbone's sequence (motif positions fixed),
an ESMFold2 pLDDT constraint scores the designed sequence, and a ``RejectionSamplingOptimizer``
keeps the most confident designs.

This example calls RFdiffusion3, ProteinMPNN and ESMFold2, so it requires GPU access to
actually run; it is illustrative and is not executed in CI.

Example:
    PYTHONPATH=$PWD/proto-tools:$PWD python examples/scripts/monomer_design_rfdiffusion_mpnn.py \
        --motif-structure proto-tools/proto_tools/tools/inverse_folding/example_input_fixture.pdb \
        --contig 25,A36-55,25 --output-dir monomer_outputs
"""

import argparse
import logging
from pathlib import Path

from proto_tools import ProteinMPNNSampleConfig, RFdiffusion3Config

from proto_language import StructureBasedConstraintConfig, structure_plddt_constraint
from proto_language.core import Constraint, Construct, Program, Segment
from proto_language.generator import (
    RFdiffusionMPNNMonomerGenerator,
    RFdiffusionMPNNMonomerGeneratorConfig,
    RFdiffusionMPNNMotifScaffoldGenerator,
    RFdiffusionMPNNMotifScaffoldGeneratorConfig,
)
from proto_language.optimizer import RejectionSamplingOptimizer, RejectionSamplingOptimizerConfig

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse command-line options for the monomer design example run."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--length", type=int, default=70, help="Monomer length (ignored with --contig).")
    parser.add_argument("--motif-structure", type=Path, default=None, help="Structure holding the motif.")
    parser.add_argument("--contig", default=None, help="Motif contig with fixed lengths, e.g. '25,A36-55,25'.")
    parser.add_argument("--num-samples", type=int, default=8, help="Total designs to generate and score.")
    parser.add_argument("--num-results", type=int, default=2, help="Top designs to keep (highest pLDDT).")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=Path("monomer_outputs"))
    return parser.parse_args()


def main() -> None:
    """Build and run a de novo monomer or motif-scaffolding design program."""
    args = parse_args()
    if (args.motif_structure is None) != (args.contig is None):
        raise SystemExit("--motif-structure and --contig must be given together.")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s")

    rfdiffusion3_config = RFdiffusion3Config(device=args.device)
    proteinmpnn_config = ProteinMPNNSampleConfig(device=args.device)
    generator: RFdiffusionMPNNMonomerGenerator | RFdiffusionMPNNMotifScaffoldGenerator
    if args.motif_structure is not None:
        generator = RFdiffusionMPNNMotifScaffoldGenerator(
            RFdiffusionMPNNMotifScaffoldGeneratorConfig(
                motif_structure=str(args.motif_structure),
                contig=args.contig,
                rfdiffusion3_config=rfdiffusion3_config,
                proteinmpnn_config=proteinmpnn_config,
            )
        )
        length = generator.design_length
    else:
        generator = RFdiffusionMPNNMonomerGenerator(
            RFdiffusionMPNNMonomerGeneratorConfig(
                rfdiffusion3_config=rfdiffusion3_config, proteinmpnn_config=proteinmpnn_config
            )
        )
        length = args.length
    protein = Segment(length=length, sequence_type="protein", label="protein")
    generator.assign(protein)

    # Re-fold the designed sequence (not the RFdiffusion3 backbone) and score its confidence.
    plddt_constraint = Constraint(
        inputs=[protein],
        function=structure_plddt_constraint,
        function_config=StructureBasedConstraintConfig(structure_tool="esmfold2"),
        label="plddt",
    )

    optimizer = RejectionSamplingOptimizer(
        constructs=[Construct([protein])],
        generators=[generator],
        constraints=[plddt_constraint],
        # One batch for all samples, so the generator diffuses its backbones together.
        config=RejectionSamplingOptimizerConfig(
            num_samples=args.num_samples, num_results=args.num_results, proposal_batch_size=args.num_samples
        ),
    )
    Program(optimizers=[optimizer], num_results=args.num_results, seed=args.seed).run()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for rank, result in enumerate(protein.result_sequences):
        if result.structure is not None:
            result.structure.write_pdb(args.output_dir / f"backbone_{rank}.pdb")
        logger.info("Design %d: %s", rank, result.sequence)
    (args.output_dir / "designs.fasta").write_text(
        "".join(f">design_{rank}\n{result.sequence}\n" for rank, result in enumerate(protein.result_sequences))
    )


if __name__ == "__main__":
    main()
