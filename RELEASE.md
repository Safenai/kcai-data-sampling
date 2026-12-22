# kcai-data-sampling 0.8.3

> Generate more data from the data you already have — and keep a receipt for
> every sample you make.

> This release makes time-series windows continuous, stops on errors instead of
> hiding them, and runs image jobs faster. Some defaults and sample ids change:
> read [Upgrading](#upgrading) before re-running an existing job.

## What this is

`kcai-data-sampling` is a toolkit for **data sampling**: taking a real dataset and
expanding it into a larger, sampled one.

The part that matters is the receipt. Every generated sample is written to disk
with a short record of exactly how it was produced — what it came from, which
operation was applied, with which settings, and with which random seed. Six
months later you can still answer "why does this image exist?" without guessing,
without re-running anything, and without keeping a sprawling folder of
sidecar files.

In practice that means you can grow a training or evaluation set, hand it to
someone else, and have full confidence they are looking at the same data you
are.

## Why it is built this way

**Reproducible by construction, not by discipline.** A sample's identity is a
fingerprint of its recipe — its parent, the operation, the resolved settings,
the seed. Two runs of the same job produce byte-identical output. Provenance is
not a step you remember to do; it is the only way the system can work.

**Three kinds of expansion, one interface.** Useful data generation falls into
three families, and they behave very differently:

| Family | What it does | Example |
| --- | --- | --- |
| **Procedural** | Classic edits, no model involved | crop, flip, blur, noise |
| **Generative** | A model invents the content | inpainting a removed object |
| **Adversarial** | Crafted *against* a model to stress it | an adversarial sample that fools a detector |

The first is cheap and safe to run anywhere. The second needs real compute. The
third needs a model to attack. Rather than hide that behind three different
tools, `kcai-data-sampling` gives them one shared shape, so a job can mix them and
so you always know which kind you got.

**Nothing is hardwired.** Transformations, data loaders, and models are all
plugins. Point the tool at your own code, your own model, your own file format,
and it will record the results the same way.

**The default install stays small.** The out-of-the-box environment pulls no
heavy frameworks. Model-based capabilities are opt-in extras you choose
deliberately.

## What is in this release

- **Continuous time-series windows.** With `clock: series`, overlapping windows
  agree on the steps they share, for `drift`, `add_sinusoid`, `jitter` and
  `impulse_noise`. A job can require it, and is refused before it starts if a
  transformation does not comply. A dedicated notebook walks through it.
- **`high_pass`**, the complement of `low_pass`: together, at the same cutoff,
  they give back the input.
- **Errors you can see.** A job stops on the first unreadable image, invalid
  series or failed transformation, and names the setting that skips it. You can
  still choose to skip and count failures, up to a limit.
- **Images of different sizes** in one job, each kept at its own size.
- **Faster jobs.** Images are read with several threads, and can be written with
  several threads too. Models run on the GPU when there is one.
- **Correct parameter sweeps.** Some sweeps lost their decimals, mostly in the
  Albumentations package. They now run the values you asked for.
- **A simple command line.** Describe a job in a YAML file, run one command.
  A working example ships with the repository, and there is a guided
  walkthrough notebook if you would rather read than script.
- **Eight packages, one repository**, each installable on its own or together:
  the shared core, the procedural image methods, the job runner that owns
  image and ledger IO, the CLI wrapper, the no-model time-series package, and
  three optional model-backed packages (generative inpainting, adversarial
  examples and the albumentations wrapper).
- **A provenance ledger.** One row per generated sample; the generated images
  themselves are stored separately, addressed by content. Inspect the result
  with any Parquet reader.
- **Image input and output** from a standard tabular sample description, with
  masks supported — the dataloader, the ledger writer and the payload writer all
  ship in the job runner.
- **Parameter sweeps** — ask for "crop to 10%, 20%, 30%" in one line rather
  than writing three jobs.
- **Procedural transformations** included: horizontal flip and crop-and-resize.
- **Generative inpainting** (LaMa) and **adversarial example** (FGSM)
  available as opt-in extras.
- **A documentation site** with API reference, a quick start, and a glossary of
  the vocabulary.
- **Quality gates in continuous integration** — automated tests, formatting,
  linting, and type checking run on every change across Python 3.11 to 3.14.
- **An albumentations-backed procedural package** (`kcai-data-sampling-albumentation`)
  exposing 76 robustness transforms across eight families — color/tone, blur/sharpen,
  noise, geometric, dihedral, occlusion/dropout, compression and weather — each configurable from YAML
  with seeded, replayable application and parameter sweeps. Includes per-transform
  documentation and a walkthrough config.
- **No-model time-series transformations** (`kcai-data-sampling-timeseries`) with
  ten deterministic transforms on `(batch, window, channel)` stacks. Install
  directly or through the `[timeseries]` extra; add `[job]` for the window
  loader and `.npy` writer.

## Try it

A handful of commands, about five minutes, and a small public sample dataset
downloaded for you:

```bash
git clone https://github.com/Safenai/kcai-data-sampling.git
cd kcai-data-sampling
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install "kcai-data-sampling[job,images]"
kcai-data-sampling version
python scripts/fetch_comma10k_sample.py
kcai-data-sampling process -p examples/config/walkthrough-procedural.yaml
```

`[job]` brings the `process` command and the parquet dataloader, `[images]` the
image transformations; between them they cover the procedural job above and
pull no model framework, so the download stays small.

You end up with a ledger of what was generated and a folder of images, and you
can look at both.

The full walkthrough is in [docs/quickstart.md](docs/quickstart.md); the
vocabulary — *transformation, family, regime, label effect* — is defined
plainly in [docs/terminology.md](docs/terminology.md).

- **Python 3.11 or newer** is required. Python 3.10 reached end of life in
  October 2026 and is no longer supported.
- **The API is still settling.** Treat configuration files you write now as
  something to expect to adjust.

## Upgrading

Upgrading from **0.8.2** → **0.8.3**

```bash
# Core + umbrella
pip install --upgrade kcai-data-sampling
```

```bash
# With extras as needed
pip install --upgrade "kcai-data-sampling[job,images]"
```

**Check your configuration**

- To keep skipping unreadable images or invalid series, add:

  ```yaml
  errors:
    default: silent_fail
  ```

- For time series, move the settings of `errors.images` to `errors.timeseries`.
- Fill missing values in your series, or skip those series with the setting above.
- With several dataloaders, give each its own name and put `{selection}` in
  `outputs.path`.
- If a LaMa download was interrupted with an older version, delete `big-lama.pt` from
  the cache folder (`$KCAI_WEIGHTS_DIR`, or `.cache/` by default). The new version
  only protects new downloads.

**Re-run these jobs: their results may be wrong**

- Sweeps with decimals on Albumentations parameters. In the ledger, look for
  whole numbers where you asked for decimals.
- Image jobs that use `include` or `exclude` and skipped unreadable images.

**Expect new ids or values if you re-run these jobs**

- `drift`, `add_sinusoid`, `jitter`, `impulse_noise` and `downscale`.
- Sweeps with `mode: random`.
- Image jobs with `filters` and no `id_column`.

The full list is in [CHANGELOG.md](CHANGELOG.md).
