# Changelog

## Unreleased

### Added
- **Time-series faults with a position**: `hold` repeats the last value, `dropout` writes a constant, during `length` steps from `start`.
- **`channels` on every time-series transformation**: transforms the listed channels of a window and keeps the others. Ids and values do not change without it.

## 0.8.3 (2026-12-17) — Time-series continuity, explicit errors, faster jobs

### Breaking changes
- **Errors stop the job by default**: `errors.default` is now `fail_fast`. Up to 5 % of unreadable images used to be skipped without a message. Set `errors.default: silent_fail` to skip and count failures.
- **Time-series errors have their own section**: `errors.images` no longer applies to time series. Use `errors.timeseries` (`on_invalid_series`, `on_transform_error`).
- **Series with missing values fail**: a null or NaN in a selected channel fails the series. Set `errors.timeseries.on_invalid_series: silent_fail` to skip it.
- **`max_failure_rate` counts filtered rows only**, and the job stops as soon as the limit is exceeded. A filtered job that skips failures may now stop.
- **A missing `id_column` is an error**: it used to be replaced by row numbers.
- **Image ids without `id_column`** no longer depend on `filters`. They change for jobs that use filters.
- **`mode: random` sweeps** draw each parameter independently: the drawn values change.
- **Time-series ids**: the ids of `drift`, `add_sinusoid`, `jitter` and `impulse_noise` change. The values of `jitter` and `impulse_noise` also change for a given seed.
- **`downscale` ids change**. With a `scale_range` whose bounds differ, the drawn scales change too.
- **Dataloaders that overwrite each other are refused**: names must be unique, and `outputs.path` must contain `{selection}` when there are several loaders.

### Added
- **Continuity between windows**: `clock: series` on `drift`, `add_sinusoid`, `jitter` and `impulse_noise` gives overlapping windows the same values on the steps they share.
- **Transformation properties**: a transformation declares properties such as `window_consistent`, recorded in a new `properties` column of the ledger. `operations.requires` refuses, at config load, a job whose transformations do not meet them.
- **Images of different sizes** in one job. Batches hold images of one size; no image is resized or padded.
- **Batches**: `operations.transform_batch_size` now takes effect (default 1).
- **Faster image writing**: `operations.outputs.write_threads` (default 1) and `operations.outputs.png_compression` (0 to 9, default 6).
- **`downscale` interpolation**: `downscale_interpolation` and `upscale_interpolation`.
- **Examples**: the `timeseries-continuity` notebook, and the `ett-continuity-refused.yaml` and `ett-continuity-accepted.yaml` configs.
- **`high_pass`**: keeps the frequencies above `cutoff`, the complement of `low_pass`: both at the same cutoff add up to the input. The mean is always removed. Used in `ett-procedural.yaml`.
- **Time-series terminology**: the terminology page defines series, window, how windows are cut, the key, window consistency and the clock, and the properties a job can require.

### Changed
- **`compute.device` is applied**: with `auto`, the default, LaMa runs on the GPU when there is one. Pixels may differ slightly from a CPU run.
- **`compute.threads` is applied**: it sets the number of threads that read Parquet files and decode image files (default 4).
- **Image `load_batch_size`** is 100 by default instead of 10000, to limit memory. Time series keep 10000.
- **`ou_noise` and `garch_noise`** are about 30 times faster on batches of 64 windows, with identical values.
- **`operations.errors`** overrides `errors` key by key.
- **Clearer errors**: the CLI reports a refused, missing or malformed config without a traceback.
- **Packages require `kcai-data-sampling-core` 0.8.3 or newer**, as do the extras of `kcai-data-sampling`: upgrading one package also upgrades the core it needs.
- **"Dependence" replaces "support"** (pointwise, causal, global) in the time-series documentation and docstrings.
- **READMEs** link to each other; the main README gains a quick start for images and time series.

### Fixed
- **Sweeps with decimals**: parameters that accept both integers and decimals lost their decimals, so `fancy_pca.alpha` over 0.1, 0.2, 0.3 ran 0 three times. This mostly affected the Albumentations package.
- **Repeated sweep values** run once, with a warning.
- **`include` and `exclude` columns** could hold another row's values after a skipped image.
- **Filters** accept numbers and booleans.
- **Empty runs** replace the previous ledger instead of leaving it in place.
- **LaMa weights**: an interrupted download is no longer used as the model.
- **Main README**: a link that only worked on the documentation site, and a `core` extra that does not exist.

## 0.8.2 (2026-11-27) — Time-series distribution

### Added
- **Time-series package** (`kcai-data-sampling-timeseries`): a publishable distribution with nine deterministic transformations — `low_pass`, `add_sinusoid`, `jitter`, `drift`, `level_shift`, `colored_noise`, `ou_noise`, `garch_noise`, and `impulse_noise` — configurable from YAML with seeded, replayable application and sweeps. Install it directly or through the new `kcai-data-sampling[timeseries]` extra; `[all]` includes it too.
- **Time-series loader and writer**: the `timeseries_parquet` dataloader reads `(n_rows, n_steps, n_channels)` windows from Parquet, and `payload_format: npy` writes each generated window as a `.npy` payload with a provenance ledger row.
- **ETT examples**: four walkthrough configs (`ett-procedural.yaml`, `ett-forecasting.yaml`, `ett-noises.yaml`, `ett-anomaly.yaml`) and the accompanying notebook walkthrough.

### Changed
- **Validation:** sweep `mode` is constrained to `even` or `random` at config load; an unknown `payload_format` fails when the CLI builds writers.

## 0.8.1 (2026-10-30) — Albumentations integration, docs restructure

### Added
- **Albumentations package** (`kcai-data-sampling-albumentation`): 76 robustness transforms across eight families (color/tone, blur/sharpen, noise, geometric, dihedral, occlusion/dropout, weather, compression), configurable from YAML with seeded, replayable application and parameter sweeps.
- **Albumentations test coverage**: unit tests on 6 selected transformations, shared `p` probability tests, and an e2e smoke test covering several transformations.
- **Documentation**: added `docs/usages.md`, added a benchmark comparing albumentations usage through the package vs direct usage, and restructured `mkdocs.yml` navigation.
- **Albumentations README**: added `packages/kcai-data-sampling-albumentation/README.md`.

### Changed
- **Documentation updates**: rewrote the root `README.md` and updated walkthrough configs.
- **Terminology update**: updated `docs/terminology.md` and made the repository coherent with the updated terminology.

## 0.8.0 (2026-10-05) — First release

- **Simple CLI**: Describe a job in a YAML file, run one command. A working example ships with the repository, with a guided walkthrough notebook available.
- **Six packages, one repository**: `kcai-data-sampling-core`, image-handling, job runner, umbrella CLI, and two optional model-backed packages (generative inpainting and adversarial perturbation) — each installable on its own or together.
- **Provenance ledger**: One row per generated sample; generated images are stored separately and addressed by content. Inspect results with any Parquet reader.
- **Image input/output**: Tabular sample descriptions drive image input/output, with mask support across the dataloader, ledger writer, and payload writer.
- **Parameter sweeps**: Request multiple values (e.g. "crop to 10%, 20%, 30%") in a single job.
- **Procedural transformations**: Horizontal flip and crop-and-resize included out of the box.
- **Opt-in model capabilities**: Generative inpainting (LaMa) and adversarial example (FGSM) available as extras.
- **Docs & quality gates**: Documentation site with API reference, quickstart, and glossary; automated tests, formatting, linting, and type checking across Python 3.11–3.14.
