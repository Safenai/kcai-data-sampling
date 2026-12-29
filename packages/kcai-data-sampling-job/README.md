# kcai-data-sampling-job

Orchestration for kcai data-sampling: everything that turns a *selection* into
files on disk. This package holds no algorithms — it is the layer that runs the
methods other packages provide.

A campaign reads a source table, applies each configured transformation
**independently** to the same source sample, and writes two things per output: a
**ledger** row describing what was produced, and the **payload** file holding the
sample itself. The ledger is metadata only; the pixels go to their own
content-addressed file.

## What it ships today

- `SamplingJob` — the run loop.
- The IO plugins: the `parquet` image dataloader, the `timeseries_parquet`
  series dataloader, and the `images`, `npy` and `parquet` output writers.
- The ledger writer.
- The `process` command, driven by YAML.

**This is where the IO plugins live, and where image files are handled.** It is
also the only part of the workspace that depends on Pillow, and it needs it
because it is the only part that encodes a decoded array to PNG. The
transformation packages themselves never touch image files.

## Install

```bash
pip install "kcai-data-sampling[job]"
```

This extra is also what turns on the `process` command:

```bash
kcai-data-sampling process -p config.yaml
```

Without it the command is not there — the umbrella CLI builds its command list
from what is importable, so a base install offers `version` and `list` only.

## How a run works

The job is a streaming loop. For each chunk of `load_batch_size` samples it
decodes a selection into memory, runs every configured transformation over that
chunk through the runner, encodes each output as a payload, buffers the metadata
rows, and drops the chunk.

**Batching never changes the rows nor their order.** Without a model, the values
do not change either: the same selection yields byte-identical results at any
batch size. That is why randomness is seeded per parent sample rather than per
batch. Models are the exception, see below.

### Batch size

`operations.transform_batch_size` is the number of samples handed to a
transformation at once. It defaults to 1 and cannot exceed `load_batch_size`.

- **Speed.** Time-series transformations usually run faster on a batch. Image
  transformations gain little. For a model, measure it: a batch can be slower
  than single samples on a CPU.
- **Loaded samples.** `load_batch_size` is set per loader: 100 images by default, or
  10000 windows of time series. The images of a load batch are held in memory
  together: 100 images of 1208×1928 take about 0.9 GB.
- **Memory.** The outputs of a batch are held together, so memory grows with
  `transform_batch_size` × the number of transformations (each swept value
  counts as one) × the size of a sample, plus what a model needs for the batch.
- **Reproducibility with a model.** A model may round differently from one batch
  size to another, so a few output values can change slightly while the sample
  `id` stays the same. Keep 1 for the closest reproducibility. Even then, results
  are only comparable on the same machine, device, library versions and number of
  threads. A model must be in evaluation mode: in training mode, batch
  normalization mixes the samples of a batch.

Images may have different sizes: none is resized or padded. With a batch size above
1, each batch holds images of one size, taken among the `load_batch_size` images
loaded together. Few sizes give nearly full batches; many sizes give small ones.
The ledger keeps the order of the images. A position in pixels, such as the `top` and
`left` of a crop, may leave a small image: the transformation then fails on that image.

Measured on one NVIDIA A40, a batch of 4 against 1, with LaMa (`inpaint`) and
YOLOv8n (`fgsm`). The speed is that of the whole model step, with the work done on
the CPU around the model:

| Images | Speed | GPU memory |
| --- | --- | --- |
| 256×256 | 1.8× | 1.6× (LaMa), 3× (YOLOv8n) |
| 1208×1928 | 1.1× (LaMa), 1.05× (YOLOv8n, within the noise) | 3× (LaMa), 4× (YOLOv8n) |

Whole jobs on 1208×1928 images were not measurably faster: most of their time goes
into writing the image files (see "Speed of the image files" below). Keep 1 for
large images. This setting does not spread the work over several GPUs.

### Device

`compute.device` selects where the models run: `auto` (the default) uses the GPU
when torch finds one and the CPU otherwise, `cpu` and `cuda` force the choice.
`cuda` without a GPU is refused. The value is passed to a model whose constructor
has a `device` parameter, unless the model's own `params` already set it. The
other transformations always run on the CPU.

A model gives slightly different values on a CPU and on a GPU. With `auto`, the same
configuration can therefore give different pixels on two machines: set `cpu` or
`cuda` when the results must be reproduced.

### Reading threads

`compute.threads` is the number of threads that read the Parquet files and decode the
image files, 4 by default; 1 reads with a single thread. With 4, a 1208×1928 image
takes 9 ms instead of 18 (JPEG), or 27 ms instead of 77 (PNG). It changes neither the rows nor their
order. It does not limit the threads of torch or numpy, nor those that write the
files (see `write_threads` below).

**There is no chain.** Every transformation is applied to the *same* source
sample and each output is its own row — no intermediate stage, no
transformation-of-a-transformation. Two transformations listed together produce
two rows, not one row reached in two steps.

### Errors

By default, anything that fails stops the job. The error names what failed and
the setting that skips it.

Each setting takes `fail_fast` (stop the job) or `silent_fail` (skip what
failed, count it, and go on). One left unset follows `errors.default`.

| setting | what fails |
|---|---|
| `default` | any setting below that is not set; `fail_fast` unless you change it |
| `images.on_decode_failure` | an image cannot be read: missing or damaged file, null value, wrong size |
| `images.on_unsupported_format` | a file is in no image format that Pillow reads |
| `images.on_transform_error` | a transformation fails on an image |
| `timeseries.on_invalid_series` | a series has a missing value, or cannot be cut into windows as asked |
| `timeseries.on_transform_error` | a transformation fails on a window |
| `tabular.on_missing_column` | a Parquet file lacks a needed column (image, values, id, `t0` or filter); the whole file is skipped |
| `tabular.on_file_not_found` | a loader's `path` does not exist; the loader is skipped |

`images` applies to the `parquet` loader, `timeseries` to the
`timeseries_parquet` loader, and `tabular` to both.

To go on when an image cannot be read, and stop on anything else:

```yaml
errors:
  max_failure_rate: 0.02
  images:
    on_decode_failure: silent_fail
```

- **Limit.** `max_failure_rate` (0.05 by default) is the number of failed samples
  over the total number of samples, in each loader's selection. The rows that
  `filters` remove are in neither number. The job stops as soon as it cannot end
  within the limit: with 1000 images and 0.05, at the 51st failure.
- **What counts.** A sample counts once, even when several transformations fail on
  it. The rows of a skipped file count; a skipped loader does not. For time
  series, the failed series and the failed windows are two shares, combined: 10 %
  of the series, then 10 % of the windows of the others, make 19 %.
- **`n_steps`.** When a file of series has this column, it gives their lengths,
  and so the total number of windows: a job whose values are too low may stop too
  early.
- **Transformations.** A sample keeps its outputs from the transformations that
  worked. When a batch fails, its samples are run again one by one, so the others
  are not lost.
- **All skipped.** A job where no loader finds its file stops.
- **Per stage.** `operations.errors` takes the same settings. A key written there
  wins over the same key under `errors`.

## Output

**The ledger** is one row per generated sample, recording the lineage and the
declaration: which selection and loader it came from, the source `parent_id`, the
output `id`, the algorithm, its `family`, `arity`, `reversible`, its declared
`properties`, the resolved `params`, the `seed`, and the `tool_model` / `target_model` names. Enough to
reproduce or audit a row without opening the payload.

**Source columns are opt-in and never overwrite the generated ones.** `include`
and `exclude` are pattern lists selecting source columns to carry through;
`exclude` wins over `include`, and any source column sharing a name with a
generated column is dropped from the pass-through rather than allowed to
overwrite it. With neither set, nothing is passed through — the ledger holds
only the generated columns.

**Payload files are content-addressed.** The file name is
`{selection}__{id}__{c6}.png` (or `.npy`), where `c6` is a short hash of the
decoded payload bytes. Identical pixels plus the same output id therefore name the same file, so
artifact paths are invariant to buffering and flush order. The output id already
covers the recipe — parent, algorithm, settings, seed — and the hash only guards
content collisions.

**The payload format is chosen per job.** `outputs.payload_format` names the
writer: `images` (the default) encodes each sample as a PNG, which needs an
8-bit image; `npy` saves any array with `np.save`, dtype and shape kept exactly,
which is what time-series windows need.

**Images are always written as PNG, which is lossless**: the file holds exactly the
pixels the transformation produced. JPEG output is not offered, because it would
change the pixels again, enough to erase a small perturbation such as `fgsm`. To
study JPEG artifacts, use the `image_compression` transformation of
`kcai-data-sampling-albumentation`.

### Speed of the image files

Compressing the PNG files often takes most of the time of an image job.
`outputs.png_compression` sets the level, from 0 (no compression, fastest) to 9
(smallest, slowest); the default is 6. PNG is lossless: the pixels, the file names
and the ledger are the same at every level.

Measured on one laptop core, per 1208×1928 image:

| Level | Original image | After `fgsm` |
| --- | --- | --- |
| 0 | 83 ms, 9.3 MB | 127 ms, 9.3 MB |
| 1 | 154 ms, 2.7 MB | 227 ms, 4.4 MB |
| 3 | 220 ms, 2.5 MB | 327 ms, 4.2 MB |
| 6 (default) | 563 ms, 2.2 MB | 1031 ms, 3.8 MB |
| 9 | 4319 ms, 2.1 MB | not measured |

`outputs.write_threads` sets how many CPU threads encode and write the files. The
default, 1, writes them in the main thread, so the transformations wait. With 2 or
more, the files are written in the background while the next samples are computed.
The files and the ledger are the same whatever the number.

| Threads | Level 6, after `fgsm` | Level 1, after `fgsm` |
| --- | --- | --- |
| 1 (default) | 1031 ms per image | 226 ms |
| 2 | 518 ms | 114 ms |
| 4 | 268 ms | 57 ms |

- **Memory.** Up to 2 × `write_threads` samples wait uncompressed, about 9 MB each
  for a 1208×1928 image.
- **Errors.** A file that cannot be written stops the job, and a job that fails stops
  the threads.
- **Other formats.** `npy` files use the threads too, but gain little: they are not
  compressed.

When a job is slow, above all on a GPU that waits for the files, try
`png_compression: 1` first, then raise `write_threads` up to the number of free CPU
cores.

```yaml
operations:
  outputs:
    png_compression: 1
    write_threads: 4
```

## Time series

The transformations that apply to these windows are in
[`kcai-data-sampling-timeseries`](https://safenai.github.io/kcai-data-sampling/packages/kcai-data-sampling-timeseries.html).

The `timeseries_parquet` loader reads **one row per series**: an id, a values
column (`list<float>`, or `list<list<float>>` for several channels) and any other
source columns. The sample is a **window** of `W` consecutive steps, and the
`windows` section decides how windows are cut:

| `mode` | Windows |
| --- | --- |
| `consecutive` | every window that fits, `stride` steps apart (`stride` defaults to `W`; `1` slides) |
| `independent` | `n_windows` distinct positions per series, drawn from `seed` and the series id; `non_overlap: true` keeps them disjoint |

Each window carries its series' source columns plus its **key**:

| Column | Value | Example (2nd week of `ETTh1`, `W = 168`) |
| --- | --- | --- |
| `series_id` | always written, as text: the value of `id_column`, or the row index without one | `'ETTh1'` |
| `t0_series` | only with `t0_column` (optional): the integer column holding each series' step 0, in steps from a reference shared by every series of the dataset | `0` |
| `source_channels` | only with a `channels` selection (optional): the index in the series of each channel the window holds | `[6]` |
| `start_window` | the window's first step in the series | `168` |
| `end_window` | its last step, inclusive | `335` |

Overlap, order and lag, and simultaneity across series are computed from the
key, in steps, never stored. A dataset column that a key column would
overwrite is refused at load (rename it, or set `id_column: series_id` when it
is the series id). Everything a window holds is defined in one function,
`cut_windows`, in `dataloaders/api/timeseries.py`.

`channels` (optional) keeps only the listed channels of each series, in that
order: the window is `(W, len(channels))`, so a transformation only ever sees
the selected channels. Which channels form the sample is a choice of the data
selection, not of the transformation. To transform two channels with different
parameters, declare two loaders, one per channel; or, when the window must keep
both, list each one in the `channels` of its transformation. A series that lacks a listed
channel is a failed row. A window's id is opaque,
a 12-hex hash of `(series, start, end)`: the same window has the same id in
both modes. A batch is `(B, W, C)` float64 with axes `(time, channel)` and no
value range. A series that cannot be windowed as asked (a missing value, a null
`t0` with a `t0_column`, a different channel count, independent windows that
do not fit) counts as a
failed row (see [Errors](#errors)); a series shorter than one window simply yields
none. A missing value is a null or a NaN in one of the selected channels: fill it or
drop the series beforehand, or skip such series with
`errors.timeseries.on_invalid_series: silent_fail`.

```yaml
dataloaders:
  loaders:
    - name: ett_ot
      type: timeseries_parquet
      path: examples/data/ett_sample/series.parquet
      id_column: series_id
      values_column: values
      channels: [6]          # optional: keep the oil temperature (OT) only
      windows:
        mode: consecutive
        window: 168          # one week
        stride: 84
operations:
  outputs:
    path: examples/outputs/{selection}/ledger.parquet
    samples_dir: examples/outputs/{selection}/payloads
    payload_format: npy
```

## Example

```yaml
dataloaders:
  loaders:
    - name: images
      type: parquet
      path: /path/to/samples.parquet
      id_column: id
      load_batch_size: 10
      sample_path:
        - column: path
          prefix: /path/to/images

operations:
  outputs:
    path: /path/to/outputs/{selection}/ledger.parquet
    write_samples: true
    samples_dir: /path/to/outputs/{selection}/payloads
    flush_batch_size: 128
    include: [height, width]
  transformations:
    - name: horizontal_flip
      type: horizontal_flip
    - name: crop_resize
      type: crop_resize
      fraction:
        range: [0.3, 0.5]
        step: 0.1
```

`{selection}` in an output path is replaced by the loader's `name`, so one config
can write several campaigns into separate directories. With several loaders, the
names must differ and `path` must contain `{selection}`. The `include` list names
source columns to carry into the ledger beyond the generated ones.

Without an `id_column`, a row's id is its number in the dataset, counted before the
`filters`: the same row keeps its id under another filter. Adding or removing rows
changes it, so prefer an `id_column`.

## Extending it

The job discovers its parts through entry points, so a package can add a
dataloader or an output writer without changing anything here:

- `kcai_data_sampling.dataloaders`
- `kcai_data_sampling.outputwriter`

Add your own dependencies to *your* package. This one is where IO lives, and
keeping it free of algorithm-specific requirements is what lets a project compose
a run out of any mix of the packages above.