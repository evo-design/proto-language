# Proto Language

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://proto-bio.github.io/proto-assets/covers/animated/proto-logo-dark.gif">
    <img src="https://proto-bio.github.io/proto-assets/covers/animated/proto-logo-light.gif" alt="Proto Language" width="100%">
  </picture>
</p>

<p align="center">
  <a href="https://proto.evodesign.org/docs/language/introduction">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/evo-design/proto-language/main/guides/assets/readme/read-the-docs-dark.svg">
      <img src="https://raw.githubusercontent.com/evo-design/proto-language/main/guides/assets/readme/read-the-docs-light.svg" alt="Read the docs" height="44">
    </picture>
  </a>
  <a href="#step-1-install-the-package">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/evo-design/proto-language/main/guides/assets/readme/installation-dark.svg">
      <img src="https://raw.githubusercontent.com/evo-design/proto-language/main/guides/assets/readme/installation-light.svg" alt="Installation" height="44">
    </picture>
  </a>
</p>

[![Checks](https://github.com/evo-design/proto-language/actions/workflows/checks.yml/badge.svg?branch=main&event=push)](https://github.com/evo-design/proto-language/actions/workflows/checks.yml)
[![Unit Tests](https://github.com/evo-design/proto-language/actions/workflows/unit-tests.yml/badge.svg?branch=main&event=push)](https://github.com/evo-design/proto-language/actions/workflows/unit-tests.yml)
[![PyPI](https://img.shields.io/pypi/v/proto-language)](https://pypi.org/project/proto-language/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/evo-design/proto-language/blob/main/LICENSE)
[![Docs](https://img.shields.io/badge/docs-proto.evodesign.org-blue)](https://proto.evodesign.org/docs/language/introduction)
[![bioRxiv](https://img.shields.io/badge/bioRxiv-2026.06.22.733870-b31b1b.svg)](https://www.biorxiv.org/content/10.64898/2026.06.22.733870)
[![Modal](https://img.shields.io/badge/Modal-ready--to--deploy-brightgreen?logo=modal&logoColor=white)](https://github.com/evo-design/proto-tools/blob/main/proto_tools/modal/README.md)
[![Arc Institute blog](https://img.shields.io/badge/Blog-0073E6?logo=data%3Aimage%2Fpng%3Bbase64%2CiVBORw0KGgoAAAANSUhEUgAAADAAAAAwCAQAAAD9CzEMAAADrElEQVR42u2WX4jUVRTHv%2Bf%2BfjM7iqXWmFZGmWEFWiBR%2BxBBsSY9CFKQGT1ElKhsEuRrEVFPGVu2RpsplWGUCWbURpkSYZtDEj4oKmYvGxHUruui7czvz6eHuTPzm3HsaQSD%2BcIMzJl77znf7zn33CN10UUX%2F39YqwFvMS6xZ%2BySMCCnuGqztDMOXObwQFKfftUxHdVxHsYIOiwKxiz%2BoIrvJVyndQ8kdhJRJiZmSYddYBJFxoCUCBiQCNsyDaviYYTNQhIQ4jBcbU12YyixnjJfAxHwJzObqwkjvDgnrLXyWtbiJE7wObcACRHwZDsOXMdjfMprGDN4hRHeoafGg%2FsYosRJfmCQB5rCI5BYDKyUOAxUgIONKDCMhWzkSyYA2CYxDEDKHEliPnuBw6ynn1EANrcKNMQ40zDWAhEJCUt9%2BYoA40HOATBFxEs8BJSBCeZK3MRvwCf%2BtIVMkgArsgkuMMlmCeNqxjyHLQ2RMInZHCChDLzNUeAcE4xSxPEj8DfXSOQJJY4QU%2BHNevwYq4DbJfISW72Dv7iqoSR5iXeBCinjlFjFAuYwV%2BIJIGF3na9xEoD%2BbIJ%2F4oiEI8DorSd6TYZDiPEBMEXKPnIZgUdIgeex6lqM99jPFgqN4xcAT2PkCMlJHPQcSlg90aHE%2B8A%2FwCaJgg%2FnBqZIgNUXVp2rf69VRZ%2FJWWSxRTh9I8mU6i7dLdp0pQKm2FLJ0CL1KG5unbiq81DClBDoKX1hZySu1Uqt0B0KlShUrFDP2CHa3itq%2FXieJCRloq91Y%2Bc%2Fy1XUCyxmj47rOZ1Sv5Zqp9%2F2CEVL%2FvN9cH7lrW3vMoHEML8zxFk%2Bprf%2B5z31RD%2Fr9c%2Fm4C3%2FO5BY5vN1qFZF2eOdxHwmgRGW1KslIMAo%2BY2%2F4LCLOKjunwJi4H6JHq9%2FIHFbddFG4HV%2FdLZi1vgbDfdiBE0OBmsVg5P4jpQKKae4McPgUU6InMRpfq7dwKbGW2Tcc%2FhQIk%2BekO3ewRsEFDAvUh9QIQZG2cCd3EwfA8C6agdM2dW2AecZJaJMhTGu97YdREwSsb3loRoAUsr%2BPTwPwFeS%2BIgEgBKDLPKEHcZytnKaBs6wgWXsyFi%2BZRNF32cDiZeJyGIvs3ChAm1TLGmGisrXithSrtCVOqBhmZAp0XT1aJrO6tV64DM1XYGfoRKcvchuPa5ezdN5HdMe29W54acxlaj5BZGsqXckjXkOp9bHEXGBLclOgDg5pZZWnVlymc%2BEXXTRxeWDfwGkGF0Pfq%2BibAAAAABJRU5ErkJggg%3D%3D)](https://arcinstitute.org/news/proto)

Welcome! This repository contains the open-source implementation of `proto-language`, a Python package for designing biological sequences (DNA, RNA, and proteins) through constraint-based optimization. A design is specified as a set of constraints, and the framework runs a propose–score–refine loop to search for sequences that satisfy them, drawing on a large suite of computational biology and biological AI tools to score candidates.

`proto-language` is built on top of the [proto-tools](https://github.com/evo-design/proto-tools) execution layer, so each computationally intensive tool (structure predictors, protein language models, inverse folding, sequence and structure aligners, gene annotation, and more) runs in its own automatically managed, isolated environment. 

Proto-language is open source under an MIT license. Contributions are welcome!

## Setup

### Step 1: Install the package

The package requires Python 3.12 or later and pip:

```bash
pip install proto-language
```

System tools that standalone tool environments require in order to build (git, curl, gcc, make, cmake) are automatically provisioned on first use through proto-tools' shared **foundation environment**, so no manual setup is necessary.

> [!NOTE]
> Contributors should instead use the editable installation described in [CONTRIBUTING.md](CONTRIBUTING.md#development-setup).

### Step 2: Configure storage (optional)

All persistent data (model weights, tool environments, micromamba) is stored under `PROTO_HOME`, which defaults to `~/.proto/` and is inherited from proto-tools.

To customize the storage location (recommended for laboratory and HPC environments):

```bash
# Add to your shell profile:
export PROTO_HOME=/path/to/your/proto_home
```

To override only the model-weights location, set `export PROTO_MODEL_CACHE=/path/to/shared/weights`. See [`notes/filesystem.md`](notes/filesystem.md) for all options.

### Step 3: Gated model access (optional)

Some generators and constraints load gated models (for example ESM3 and AlphaGenome) that require accepting a license and authenticating with HuggingFace. Set `HF_TOKEN` in the environment after accepting each model's terms. See [`proto-tools/README.md`](https://github.com/evo-design/proto-tools#step-3-gated-model-access-optional-) for the full procedure and the list of gated models.

### Step 4: Remote compute (optional) <a href="https://modal.com"><img src="https://raw.githubusercontent.com/evo-design/proto-tools/main/guides/assets/modal/modal-logo.png" alt="Modal" height="20" align="center"></a>

Tools can execute in remote containers on [Modal](https://modal.com) instead of on your own machine, so a program can reach more GPUs than are installed locally. Deployments ship with proto-tools, so hosting one is a single command.

Setup lives in the tool layer, in the separate [evo-design/proto-tools](https://github.com/evo-design/proto-tools) repository:

- [Modal setup guide](https://github.com/evo-design/proto-tools/blob/main/proto_tools/modal/README.md) — account setup, deploying a tool, and costs.
- [Step 4 of the proto-tools README](https://github.com/evo-design/proto-tools#step-4-remote-compute-optional-) — the same step in context.

To run an optimization remotely without deploying the full catalog, opt in at the program level:

```python
program.run(device="modal")
```

Models and tools that require modal compute will be deployed automatically upon the first run of your
program.

> [!TIP]
> Setup is complete. See the [Quickstart](#quickstart) to run a program from end to end.

## Quickstart

Working programs are provided under [`examples/`](examples/):

- **[`examples/scripts/`](examples/scripts/)** — runnable Python programs, ranging from a minimal end-to-end example ([`toy.py`](examples/scripts/toy.py)) to broader workloads.
- **[`examples/jsons/`](examples/jsons/)** — declarative JSON program definitions (the `constructs` / `optimization_stages` format). Check one with `proto-language program validate examples/jsons/toy.json`, run and export it with `proto-language program run examples/jsons/toy.json --out results/`, or load one in Python with `parse_program` from `proto_language.utils.program_json`.

## Architecture

The framework is built around seven primitives in [`proto_language/core/`](proto_language/core/) — three data containers, three pluggable interfaces, and one orchestrator:

- **`Sequence`** — a typed string (DNA, RNA, or protein) together with optional logits, a folded structure, and namespaced metadata. The atomic unit of design.
- **`Segment`** — a single design region. It holds the proposal `Sequence`s for that region and the surviving result `Sequence`s after scoring.
- **`Construct`** — an ordered list of `Segment`s that concatenate into a full biological construct (for example, a promoter plus a coding region; a multi-chain protein; or a designed gene).
- **`Constraint`** *(registered via `@constraint` from `proto_language.constraint`)* — scores a `Sequence` against a target property, returning a score and namespaced metadata, and may optionally provide gradients.
- **`Generator`** *(registered via `@generator` from `proto_language.generator`)* — proposes new `Sequence`s for a `Segment`.
- **`Optimizer`** *(registered via `@optimizer` from `proto_language.optimizer`)* — a search strategy that drives the propose–score–refine loop.
- **`Program`** — the top-level orchestrator. It owns the `Construct` and composes one or more `Optimizer` stages.

All three pluggable interfaces share a `BaseConfig` Pydantic configuration pattern and declare parameters with `ConfigField`.

### The optimization loop

`Program.run()` iterates through its optimizer stages. Each stage performs the following steps:

1. The `Optimizer` requests proposal `Sequence`s from its `Generator` for one or more `Segment`s.
2. Each `Constraint` evaluates the proposals and records its score and metadata on the proposal `Sequence`s.
3. The `Optimizer` aggregates the constraint scores and selects survivors. These become the `Segment`'s result `Sequence`s and feed into the next iteration, or the next stage.

When the program finishes, `Program.export(path=...)` writes a directory containing tables for sequences, constraints, constructs, and optimization steps, a FASTA file, `program.json` (the program definition), `run_info.json` (the code and tool versions behind the run), and an `assets/` sidecar directory.

## Development & Contributing

> [!NOTE]
> **Have a design pipeline you would like to see in Proto?** We will help you express it in the optimization language, integrate the tools it needs, and get the PRs up so it can be showcased in our repo or UI. New constraints, generators, and optimizers are welcome as pull requests too; see [CONTRIBUTING.md](CONTRIBUTING.md).
>
> [Contact us](https://forms.gle/8PiYPDiuf3YfNxxH8) and let us know how we can help!

See [CONTRIBUTING.md](CONTRIBUTING.md) for developer setup, code style, testing, and agent conventions.

## Citation

If you use Proto in your research, please cite our preprint:

> Merchant AT, Guo D, Viggiano B, Brennan-Almaraz LE, Hur E, Mai T, Yin P, King SH, Ashley E, Hie BL. **A high-level programming language for generative biology with Proto.** *bioRxiv* (2026). doi: [10.64898/2026.06.22.733870](https://doi.org/10.64898/2026.06.22.733870)

```bibtex
@article{Merchant2026.06.22.733870,
  author = {Merchant, Aditi T and Guo, Daniel and Viggiano, Ben and Brennan-Almaraz, Lucas Emmanuel and Hur, Evelyn and Mai, Tina and Yin, Peter and King, Samuel H and Ashley, Euan and Hie, Brian L},
  title = {A high-level programming language for generative biology with Proto},
  elocation-id = {2026.06.22.733870},
  year = {2026},
  doi = {10.64898/2026.06.22.733870},
  publisher = {Cold Spring Harbor Laboratory},
  URL = {https://www.biorxiv.org/content/10.64898/2026.06.22.733870},
  journal = {bioRxiv}
}
```

## Acknowledgements

Thank you to <a href="https://modal.com"><img src="https://github.com/modal-labs.png?size=40" alt="" height="16" align="center"> Modal</a>
for sponsoring the compute used to develop and test remote execution, and for making it
straightforward to host the tools a program runs.

Thank you to <a href="https://www.stanford.edu"><img src="https://www.stanford.edu/icon1.png" alt="" height="16" align="center"> Stanford University</a>
and the <a href="https://arcinstitute.org"><img src="https://github.com/arcinstitute.png?size=40" alt="" height="16" align="center"> Arc Institute</a>
for supporting this work's development.

Thank you to everyone who has contributed to `proto-language`. Contributions of every size are
welcome — see [CONTRIBUTING.md](CONTRIBUTING.md) to get started.

<!-- contributors:start -->
<p align="center">
<a href="https://github.com/dguo8412"><img src="https://github.com/dguo8412.png?size=96" width="48" height="48" alt="dguo8412" title="dguo8412"></a>
<a href="https://github.com/adititm"><img src="https://github.com/adititm.png?size=96" width="48" height="48" alt="adititm" title="adititm"></a>
<a href="https://github.com/bviggiano"><img src="https://github.com/bviggiano.png?size=96" width="48" height="48" alt="bviggiano" title="bviggiano"></a>
<a href="https://github.com/brianhie"><img src="https://github.com/brianhie.png?size=96" width="48" height="48" alt="brianhie" title="brianhie"></a>
<a href="https://github.com/peteryin21"><img src="https://github.com/peteryin21.png?size=96" width="48" height="48" alt="peteryin21" title="peteryin21"></a>
<a href="https://github.com/leba01"><img src="https://github.com/leba01.png?size=96" width="48" height="48" alt="leba01" title="leba01"></a>
<a href="https://github.com/Tina-Mai"><img src="https://github.com/Tina-Mai.png?size=96" width="48" height="48" alt="Tina-Mai" title="Tina-Mai"></a>
<a href="https://github.com/nikashchhadia"><img src="https://github.com/nikashchhadia.png?size=96" width="48" height="48" alt="nikashchhadia" title="nikashchhadia"></a>
<a href="https://github.com/roknabadi"><img src="https://github.com/roknabadi.png?size=96" width="48" height="48" alt="roknabadi" title="roknabadi"></a>
</p>
<!-- contributors:end -->
