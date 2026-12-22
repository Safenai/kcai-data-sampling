# kcai-data-sampling

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-brightgreen.svg)](https://opensource.org/license/apache-2-0)
![Python](https://img.shields.io/badge/python-3.11%20|%203.12%20|%203.13%20|%203.14-blue.svg)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://docs.astral.sh/ruff/)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://docs.astral.sh/uv/)
[![Nox](https://img.shields.io/badge/%F0%9F%A6%8A-Nox-D85E00.svg)](https://nox.thea.codes/en/stable/)

## What is KCAI Data-Sampling?

**KCAI Data-Sampling** is an open-source Python library that helps you
**create and control the data your models are trained and evaluated on**.
Whether you're testing model robustness, building contextual validation sets,
or stress-testing against adversarial inputs, it lets you generate targeted
variants of a real dataset (procedural transforms, generative completions,
adversarial samples) and keep a reproducible record of how each was
produced. It works on images and on time series: one interface, and one
package per kind of data and per method.

Think of it as a **controlled data generator** — every sample comes with its
recipe, so experiments can be reproduced, compared, and audited.

## Why use it

- **Configuration-driven data selection**: Run transformations on specific data
  selections via a configuration (no need to write ad-hoc scripts per experiment).
- **Reproducible recipes**: Every run produces a recipe in the output, making
  experiments traceable and reproducible.
- **Three composable families**: Procedural, generative, and adversarial
  transformations are all supported in a single tool, enabling complex data
  science scenarios that combine two or more transformation families.
- **Unified workflow**: Switch between robustness testing and
  controlled-context generation without changing tools.
- **Extensible plugin model**: New transformation families/packages can be
  integrated without redesigning the orchestration/config model. The system
  supports input and output plugins, allowing custom data sources and
  destinations to be added.
- **Contract-driven outputs**: Standardized outputs make it easier to compare
  results across transformation families and runs.

## Available on PyPI

Install individual packages based on your needs. Each name links to the package's page: its README and API reference.

| Package | Description | PyPI |
|---------|-------------|------|
| [**kcai-data-sampling**](https://safenai.github.io/kcai-data-sampling/packages/kcai-data-sampling.html) | Command-line interface (`version`, `list`, `process`), and one extra per member package | [![][pypi-cli-badge]](https://pypi.org/project/kcai-data-sampling/) |
| [**kcai-data-sampling-core**](https://safenai.github.io/kcai-data-sampling/packages/kcai-data-sampling-core.html) | Transformation interface, configuration models, registries and runner | [![][pypi-core-badge]](https://pypi.org/project/kcai-data-sampling-core/) |
| [**kcai-data-sampling-images**](https://safenai.github.io/kcai-data-sampling/packages/kcai-data-sampling-images.html) | Procedural family: model-free image transformations | [![][pypi-images-badge]](https://pypi.org/project/kcai-data-sampling-images/) |
| [**kcai-data-sampling-albumentation**](https://safenai.github.io/kcai-data-sampling/packages/kcai-data-sampling-albumentation.html) | Curated image-robustness catalogue (albumentations) | [![][pypi-albumentation-badge]](https://pypi.org/project/kcai-data-sampling-albumentation/) |
| [**kcai-data-sampling-lama**](https://safenai.github.io/kcai-data-sampling/packages/kcai-data-sampling-lama.html) | Generative inpainting (LaMa) transformation and tool-model plugin | [![][pypi-lama-badge]](https://pypi.org/project/kcai-data-sampling-lama/) |
| [**kcai-data-sampling-fgsm**](https://safenai.github.io/kcai-data-sampling/packages/kcai-data-sampling-fgsm.html) | Adversarial (FGSM) transformation and target-model support | [![][pypi-fgsm-badge]](https://pypi.org/project/kcai-data-sampling-fgsm/) |
| [**kcai-data-sampling-job**](https://safenai.github.io/kcai-data-sampling/packages/kcai-data-sampling-job.html) | Pipeline orchestration and IO plugins | [![][pypi-job-badge]](https://pypi.org/project/kcai-data-sampling-job/) |
| [**kcai-data-sampling-timeseries**](https://safenai.github.io/kcai-data-sampling/packages/kcai-data-sampling-timeseries.html) | No-model time-series transformations and window batches | [![][pypi-timeseries-badge]](https://pypi.org/project/kcai-data-sampling-timeseries/) |

> **Note:** `kcai-data-sampling` is the umbrella: it installs the core and the
> CLI, and each member package is an extra (`[images]`, `[timeseries]`, …,
> `[job]` to run YAML configs, `[all]` for everything). See
> [Installation](#installation).

[pypi-core-badge]: https://img.shields.io/pypi/v/kcai-data-sampling-core.svg
[pypi-images-badge]: https://img.shields.io/pypi/v/kcai-data-sampling-images.svg
[pypi-albumentation-badge]: https://img.shields.io/pypi/v/kcai-data-sampling-albumentation.svg
[pypi-lama-badge]: https://img.shields.io/pypi/v/kcai-data-sampling-lama.svg
[pypi-fgsm-badge]: https://img.shields.io/pypi/v/kcai-data-sampling-fgsm.svg
[pypi-job-badge]: https://img.shields.io/pypi/v/kcai-data-sampling-job.svg
[pypi-timeseries-badge]: https://img.shields.io/pypi/v/kcai-data-sampling-timeseries.svg
[pypi-cli-badge]: https://img.shields.io/pypi/v/kcai-data-sampling.svg

## Documentation

- [Home](https://safenai.github.io/kcai-data-sampling/) — project overview
- [Quick Start](docs/quickstart.md) — install, fetch sample data, run the procedural example, read its output.
- Examples — three notebooks: the [image walkthrough](examples/notebooks/image-walkthrough.ipynb) (procedural, LaMa, FGSM on comma10k frames), the [time-series walkthrough](examples/notebooks/timeseries-walkthrough.ipynb) (windows, transformations, forecasting and anomaly detection on ETT), and [continuity between time-series windows](examples/notebooks/timeseries-continuity.ipynb) (when windows transformed separately still agree: `window_consistent`, `clock: series`).
- [Terminology](docs/terminology.md) — vocabulary used across code and configs (transformation, families, regimes, annotation states, time-series windows, properties and requirements).
- [Usages](docs/usages.md) — user scenarios (robustness testing, controlled context, composite) and benefits.
- [Benchmark](docs/benchmark/albumentations.md) — albumentations through our package vs. direct.
- [Release Notes](RELEASE.md)
- [Developer Guide](docs/developer.md) — developer notes; see also [Packaging Tests](docs/packaging-tests.md).
- Packages — one page per package, its README and API reference, linked from the [table above](#available-on-pypi).

## Installation

```bash
pip install "kcai-data-sampling[all]"
```

Select only the extras you need:

```bash
pip install "kcai-data-sampling[images,job]"
```

For time-series windows, install `[timeseries]` alone for the algorithms or add
`[job]` for the YAML pipeline:

```bash
pip install "kcai-data-sampling[job,timeseries]"
```

`[all]` pulls torch, which on Linux defaults to a CUDA build. On a machine
without an NVIDIA GPU, ask for the CPU wheel instead:

```bash
pip install "kcai-data-sampling[all]" --extra-index-url https://download.pytorch.org/whl/cpu
```

For development (editable install with all extras and dev tools):

```bash
git clone https://github.com/Safenai/kcai-data-sampling.git
cd kcai-data-sampling
uv sync --all-extras
```

## Quick start (CLI)

The example configs and the scripts that fetch their sample data are in the
repository: run these from a clone, at its root. On images (ten comma10k
frames):

```bash
python scripts/fetch_comma10k_sample.py
kcai-data-sampling process -p examples/config/walkthrough-procedural.yaml
```

On time series (ETT, two power transformers):

```bash
python scripts/fetch_ett_sample.py
kcai-data-sampling process -p examples/config/ett-procedural.yaml
```

Available subcommands: `version`, `list`, `process`. `process` requires the
`[job]` extra to be installed. For programmatic use, see the
[quickstart](docs/quickstart.md).

## Workspace structure

```
kcai-data-sampling/
├── packages/          # member packages (core, images, albumentation, lama, fgsm, job, timeseries, cli)
├── examples/          # configs, notebooks, sample data
├── docs/              # documentation (quickstart, terminology, usages, benchmark, ...)
├── benchmark/         # benchmark harness (s1/s2/s3)
├── scripts/           # helper scripts (fetch sample data, code quality, ...)
├── tests/             # unit and e2e tests
└── noxfile.py         # lint, type_check, test, coverage sessions
```

## Running the example notebooks

`examples/notebooks/` holds three notebooks: `image-walkthrough.ipynb`,
`timeseries-walkthrough.ipynb` and `timeseries-continuity.ipynb`.

### Image walkthrough

The image walkthrough runs the procedural job, LaMa inpainting and FGSM on real
comma10k frames. Its notebook, configs and data all live in the repository
rather than in the wheel, so if you have not cloned it yet:

```bash
git clone https://github.com/Safenai/kcai-data-sampling.git
cd kcai-data-sampling
```

If you have not been through the [quickstart](docs/quickstart.md), set up an
environment first:

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
```

Then install the `all` extra — the union of everything the notebook touches —
and fetch the ten sample frames:

```bash
pip install "kcai-data-sampling[all]"
python scripts/fetch_comma10k_sample.py
```

`[all]` pulls torch, which on Linux defaults to a CUDA build. On a machine
without an NVIDIA GPU, ask for the CPU wheel instead:

```bash
pip install "kcai-data-sampling[all]" --extra-index-url https://download.pytorch.org/whl/cpu
```

Open `examples/notebooks/image-walkthrough.ipynb` in Jupyter (JupyterLab or VS Code)
and pick the interpreter of the environment you activated as the kernel. Run it
top to bottom — the setup cell re-chdirs to the repository root and reads
`examples/config/walkthrough-procedural.yaml`, so it works regardless of the
launch directory. Generated files are left under `examples/outputs/`.

### Time-series walkthrough

The time-series walkthrough runs on ETT, two power transformers logged hourly:
it cuts one-week windows, shows what each transformation does, then measures a
forecaster and an anomaly detector on the generated test sets. From a clone,
with the workspace set up (`uv sync`, see the [developer guide](docs/developer.md)):

```bash
python scripts/fetch_ett_sample.py
```
Open `examples/notebooks/timeseries-walkthrough.ipynb` in Jupyter (JupyterLab or VS Code)
and pick the interpreter of the environment you activated as the kernel.

ETT is licensed CC BY-ND 4.0: the data is downloaded by the script, never
shipped, and no modified data (CSV, parquet, payloads) is committed. The
notebook is committed with its outputs, which are plots and summary tables
only.

### Time-series continuity

The continuity notebook answers one question of the time-series package: do
two windows of the same series, transformed separately, still agree where they
meet? It defines window consistency, checks it on ETT, and shows what each
transformation declares and how `clock: series` makes them agree. Same data as
the walkthrough.

Open `examples/notebooks/timeseries-continuity.ipynb` in Jupyter (JupyterLab or VS Code)
and pick the interpreter of the environment you activated as the kernel.

To require continuity from the terminal instead, two shipped configs show a
configuration refused at load and the fix it suggests:
[try it from the terminal](packages/kcai-data-sampling-timeseries/README.md#try-it-from-the-terminal)
in the time-series package README.

## Companion tool

[dqm-ml](https://github.com/Safenai/dqm-ml-workspace) — a "health check for
your data". Use it to measure the **diversity**, **representativeness**, or
**domain gap** of a dataset before deciding what to sample or augment. Identify
which contexts or features are under-covered, then target those gaps with
kcai-data-sampling. Install with `pip install "dqm-ml[all]"`.

## Contributing and license

Contributions are welcome. Every contributor must have signed the
[Contributor License Agreement](https://github.com/Safenai/kcai-data-sampling/blob/main/CLA.md), and everyone is expected to follow
the [Code of Conduct](https://github.com/Safenai/kcai-data-sampling/blob/main/CODE_OF_CONDUCT.md). kcai-data-sampling is released
under the [Apache 2.0 license](https://github.com/Safenai/kcai-data-sampling/blob/main/LICENSE.txt).
