"""De novo symmetric homo-oligomer design with the RFdiffusion3 + ProteinMPNN generator.

The ``rfdiffusion-mpnn-homooligomer`` generator is assigned one length-only segment per
subunit (3 for ``C3``, 4 for ``D2``). Each sample diffuses a symmetric backbone with
RFdiffusion3, designs one protomer sequence tied across the chains with ProteinMPNN, and
writes that sequence to every protomer segment. A structure-confidence constraint folds the
full assembly (``inputs`` = every protomer), and a ``RejectionSamplingOptimizer`` keeps the
lowest-energy designs.

This example calls RFdiffusion3, ProteinMPNN and a structure predictor (Boltz2), so it
requires GPU access to actually run; it is illustrative and is not executed in CI.

Example:
    PYTHONPATH=$PWD/proto-tools:$PWD python examples/scripts/homooligomer_design_rfdiffusion_mpnn.py \
        --symmetry C3 --protomer-length 80 --output-dir homooligomer_outputs
"""

import argparse
import logging
from pathlib import Path

from proto_tools import ProteinMPNNHomooligomerSampleConfig, RFdiffusion3Config

from proto_language import StructureBasedConstraintConfig, structure_ptm_constraint
from proto_language.core import Constraint, Construct, Program, Segment
from proto_language.generator import (
    RFdiffusionMPNNHomooligomerGenerator,
    RFdiffusionMPNNHomooligomerGeneratorConfig,
)
from proto_language.optimizer import RejectionSamplingOptimizer, RejectionSamplingOptimizerConfig

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse command-line options for the homo-oligomer design example run."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--symmetry", default="C3", help="Point group: 'Cn' (n subunits) or 'Dn' (2n subunits).")
    parser.add_argument("--protomer-length", type=int, default=80)
    parser.add_argument("--num-samples", type=int, default=8, help="Total assemblies to generate and score.")
    parser.add_argument("--num-results", type=int, default=2, help="Top assemblies to keep (lowest energy).")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=Path("homooligomer_outputs"))
    return parser.parse_args()


def main() -> None:
    """Build and run a de novo symmetric homo-oligomer design program."""
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s")

    generator = RFdiffusionMPNNHomooligomerGenerator(
        RFdiffusionMPNNHomooligomerGeneratorConfig(
            symmetry=args.symmetry,
            rfdiffusion3_config=RFdiffusion3Config(device=args.device),
            proteinmpnn_config=ProteinMPNNHomooligomerSampleConfig(device=args.device),
        )
    )
    # One length-only segment per subunit; assigning them all to the generator ties them.
    protomers = [
        Segment(length=args.protomer_length, sequence_type="protein", label=f"protomer_{i}")
        for i in range(generator.symmetry_order)
    ]
    generator.assign(protomers)

    # Fold the whole assembly and score its confidence.
    ptm_constraint = Constraint(
        inputs=protomers,
        function=structure_ptm_constraint,
        function_config=StructureBasedConstraintConfig(structure_tool="boltz2"),
        label="ptm",
    )

    optimizer = RejectionSamplingOptimizer(
        constructs=[Construct(protomers)],
        generators=[generator],
        constraints=[ptm_constraint],
        # One batch for all samples, so the generator diffuses its backbones together.
        config=RejectionSamplingOptimizerConfig(
            num_samples=args.num_samples, num_results=args.num_results, proposal_batch_size=args.num_samples
        ),
    )
    Program(optimizers=[optimizer], num_results=args.num_results, seed=args.seed).run()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    lead = protomers[0]
    for rank, result in enumerate(lead.result_sequences):
        if result.structure is not None:
            result.structure.write_pdb(args.output_dir / f"assembly_{rank}.pdb")
        logger.info("Assembly %d protomer: %s", rank, result.sequence)
    (args.output_dir / "protomers.fasta").write_text(
        "".join(f">protomer_{rank}\n{result.sequence}\n" for rank, result in enumerate(lead.result_sequences))
    )


if __name__ == "__main__":
    main()
