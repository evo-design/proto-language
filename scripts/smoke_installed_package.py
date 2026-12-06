"""Check that an installed proto-language works without this repository.

CI runs it against the built wheel on every pull request and against the published package after
each release. Run it with the installed interpreter, from outside the repository, so that
``proto_language`` and ``proto_tools`` resolve to the install rather than the checkout:

    cd /tmp && /path/to/venv/bin/python -I /path/to/proto-language/scripts/smoke_installed_package.py

Exits non-zero, naming the failed check, if anything is wrong.
"""

import argparse
import logging
from contextlib import nullcontext
from importlib.metadata import version
from pathlib import Path

logger = logging.getLogger("smoke")

DISTRIBUTION = "proto-language"


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"FAIL: {message}")


def _installed(module_file: str | None) -> Path:
    if module_file is None:
        raise SystemExit("FAIL: a namespace package shadows the install")
    location = Path(module_file).resolve()
    _require("site-packages" in location.parts, f"{location} is not an install")
    return location.parent


def check_install(expected_version: str | None) -> None:
    """Both layers import from the install, and proto-language reports the installed version."""
    import proto_tools

    import proto_language

    language_dir = _installed(proto_language.__file__)
    tools_dir = _installed(proto_tools.__file__)
    installed = version(DISTRIBUTION)
    _require(proto_language.__version__ == installed, f"__version__ {proto_language.__version__} != {installed}")
    if expected_version:
        _require(installed == expected_version, f"installed {installed}, expected {expected_version}")
    logger.info("install: %s %s at %s", DISTRIBUTION, installed, language_dir)
    logger.info("install: proto-bio %s at %s", version("proto-bio"), tools_dir)


def check_registries() -> None:
    """Every registered constraint, generator and optimizer documents its config."""
    from proto_language.constraint import ConstraintRegistry
    from proto_language.generator import GeneratorRegistry
    from proto_language.optimizer import OptimizerRegistry

    counts = {}
    for registry in (ConstraintRegistry, GeneratorRegistry, OptimizerRegistry):
        keys = [spec.key for spec in registry.list_all()]
        _require(bool(keys), f"{registry.__name__} is empty")
        for key in keys:
            registry.get_config_doc(key)
        counts[registry.__name__] = len(keys)
    logger.info("registries: %s", ", ".join(f"{name} {n}" for name, n in counts.items()))


def check_program() -> None:
    """A small CPU-only program runs end to end and returns results."""
    from proto_language import (
        Construct,
        MaskingStrategy,
        Program,
        RandomNucleotideGenerator,
        RandomNucleotideGeneratorConfig,
        RejectionSamplingOptimizer,
        RejectionSamplingOptimizerConfig,
        Segment,
    )
    from proto_language.constraint import ConstraintRegistry

    segment = Segment(sequence="ATCGATCGATCG", sequence_type="dna", label="smoke")
    generator = RandomNucleotideGenerator(
        RandomNucleotideGeneratorConfig(masking_strategy=MaskingStrategy(num_mutations=2))
    )
    generator.assign(segment)
    constraint = ConstraintRegistry.create(
        key="gc-content", segments=[segment], config_dict={"min_gc": 40, "max_gc": 60}
    )
    optimizer = RejectionSamplingOptimizer(
        constructs=[Construct([segment])],
        generators=[generator],
        constraints=[constraint],
        config=RejectionSamplingOptimizerConfig(num_samples=20, num_results=3),
    )
    program = Program(optimizers=[optimizer], num_results=3, compute=nullcontext(), seed=0)
    program.run()
    _require(len(segment.result_sequences) == 3, f"expected 3 results, got {len(segment.result_sequences)}")
    logger.info("program: rejection sampling with gc-content returned %d sequences", len(segment.result_sequences))


def main() -> None:
    """Run every check against the installed package."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--version", help="Fail unless this exact proto-language version is installed.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    check_install(args.version)
    check_registries()
    check_program()
    logger.info("all checks passed")


if __name__ == "__main__":
    main()
