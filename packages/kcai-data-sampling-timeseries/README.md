# kcai-data-sampling-timeseries

Model-free (**procedural**) time-series transformations for kcai data-sampling:
their output is computed from the input window alone (and, with `clock: series`, from
its position in its series). No model enters the computation, so nothing here
needs a framework and nothing here needs a GPU.

The sample is a **window**: `W` consecutive steps of a series over `C`
channels. These methods work in memory on a `(B, W, C)` floating-point stack,
where `B` is the batch and axis 1 is time. They return a batch of the same
shape and dtype — the sample space never changes, so the difference between a
source window and its output stays defined and can be computed downstream.

The vocabulary used below (window, key, series clock, window consistency,
property, requirement) is defined on the
[terminology page](https://safenai.github.io/kcai-data-sampling/terminology.html#time-series-the-sample-is-a-window).

Its only dependencies are numpy and the core contracts. It deliberately ships no
input/output plugins: cutting series into windows and writing the outputs are
handled by the job package.

## Install

The distribution is published on PyPI and can be installed on its own for
library use:

```bash
pip install kcai-data-sampling-timeseries
```

The umbrella exposes the same package as an extra. Add `[job]` when running the
YAML pipeline, because window loading and writing live there:

```bash
pip install "kcai-data-sampling[job,timeseries]"
```

The sample data, configs and notebooks stay in the
[repository](https://github.com/Safenai/kcai-data-sampling); after cloning it:

```bash
python scripts/fetch_ett_sample.py
kcai-data-sampling process -p examples/config/ett-procedural.yaml
```

Cutting series into windows (the `timeseries_parquet` loader) and writing the
`.npy` outputs belong to `kcai-data-sampling-job`: its
[time-series section](https://safenai.github.io/kcai-data-sampling/packages/kcai-data-sampling-job.html#time-series) describes
the loader configuration (`windows`, `channels`, `t0_column`), the key columns
and the time-series error settings.

## What it ships today

Every method declares one **property**, recorded on each ledger row
(`properties` column): `window_consistent` — does transforming a window give
the same values as transforming the whole series and cutting the window out?
In mathematical terms, the transformation commutes with windowing. Only then do
adjacent or overlapping windows, transformed separately, stay continuous with
each other.

- `low_pass` — keep the frequencies at or below `cutoff`, zero the others (ideal
  FFT filter along time). Deterministic, not reversible. Global dependence: the
  output at one step depends on the whole window. Not window-consistent.
- `high_pass` — the complement of `low_pass`: keep the frequencies above
  `cutoff`, zero the others, so `low_pass` and `high_pass` at the same cutoff
  add up to the input. Frequency 0 is always removed: every output window is
  centred on 0, the fluctuations around the level rather than the level.
  Deterministic, not reversible. Global dependence. Not window-consistent.
- `add_sinusoid` — add `amplitude * sin(2π * frequency * t + phase)` to every
  channel, `t` counted from the window's first step. Deterministic, not
  reversible. Pointwise dependence. Not window-consistent: the phase restarts at
  each window. With `clock: series`, `t` counts on the series
  clock instead (see below), and it is window-consistent.
- `jitter` — add independent Gaussian noise of standard deviation `sigma`
  (signal units) to every step and channel. Stochastic: requires a `seed`;
  each window draws from its own generator, seeded by the seed, its parent id
  and the parameters, so its output never depends on the batch. Not
  reversible. Pointwise dependence. Not window-consistent: two overlapping
  windows draw different noise on the steps they share. With `clock: series`,
  the noise is drawn by position on the series clock, per series (see below),
  and it is window-consistent.
- `drift` — add a linear ramp `slope * t` to every channel, `t` counted from
  the window's first step, so the first step is unchanged; `slope` is per step,
  in signal units, any sign. Deterministic, not reversible. Pointwise dependence.
  Not window-consistent: the ramp restarts at each window. With
  `clock: series`, `t` counts on the series clock instead (see below), and it
  is window-consistent.
- `level_shift` — add `offset` to every step and every channel: the whole
  window moves (a sensor or calibration bias). No position parameter: it acts
  on the whole window. Deterministic, not
  reversible. Pointwise dependence. Window-consistent.
- Two **faults with a position**, `start` and `length` in steps. A negative
  `start` counts from the end of the window; without `length`, the fault goes on
  up to the end. A fault that does not fit in the window is refused, not cut:
  its position and length are its label. Deterministic, not reversible. Not
  window-consistent: the position counts from each window's first step.
  - `hold` — repeat the value of the step before `start` (a stuck sensor, or a
    source that sends its last value again). The first step of the window has no
    earlier value, so it cannot be frozen. Causal dependence.
  - `dropout` — write `value` (default 0) in place of the signal (a loss of
    signal, as a source writes it). The steps stay: the window keeps its shape.
    Pointwise dependence.
- Four **time-series noises**, correlated in time unlike `jitter`. Each is
  stochastic (requires a `seed`, one generator per window), not reversible,
  and takes a `mode`: `additive` (`x + n`, default, noise in signal units) or
  `multiplicative` (`x * (1 + n)`, noise as a relative change that scales with
  the signal). Each draws its noise per window, so none is
  window-consistent, except `impulse_noise` with `clock: series`.
  - `colored_noise` — noise whose power spectrum falls as `1/f^exponent`
    (`exponent` 0 white, 1 pink, 2 brown), rescaled to standard deviation
    `sigma` over each window. Global dependence.
  - `ou_noise` — Ornstein-Uhlenbeck: a mean-reverting random walk of
    stationary deviation `sigma`, pulled back at rate `theta` per step
    (correlated over about `1 / theta` steps). Causal dependence.
  - `garch_noise` — GARCH(1,1): volatility that clusters in time,
    unconditional deviation `sigma`, shock weight `alpha`, persistence `beta`,
    `alpha + beta < 1`. Causal dependence.
  - `impulse_noise` — isolated spikes ("salt and pepper"): each step is hit
    with probability `rate` by `±amplitude`. Pointwise dependence. With
    `clock: series`, the spikes are drawn by position on the series clock,
    per series (see below), and it is window-consistent.
- `TimeSeriesBatch` — a `Batch` specialization for windows: axes
  `(time, channel)`, no value range (a signal is unbounded, so outputs are
  neither clipped nor refused on range), and arrow-native source columns.

Twelve methods, as examples of the slot rather than a catalogue.

By default, a method transforms **every channel** of the window, with the same
parameters. Which channels a window holds is decided upstream, by the data
selection: the `timeseries_parquet` loader's `channels` keeps the listed ones.

Parameters are in the units of the signal. When the channels of a window have
different units, `channels` gives the ones to transform, as indices in the
series; the others come out unchanged, so the window keeps all its channels:

```yaml
    - name: position_noise
      type: jitter
      sigma: 15.0  # metres
      channels: [0, 1]  # x and y; speed and course are not touched
      seed: 0
```

A channel that the window does not hold is refused. `channels` is recorded in
the ledger's `params` only when it is given, so the ids and the draws of the
configurations without it do not change.

## Frequencies are in cycles per step

`cutoff` and `frequency` are given in **cycles per step**, in `(0, 0.5]`, where
`0.5` is the Nyquist frequency. They are compared against the discrete bins
returned by `numpy.fft.rfftfreq(window_length)`, not against a continuous
analog filter. A transformation receives the window array only, not the
series' sampling rate, so it cannot read a frequency in hertz. For a series
sampled at `fs` Hz, `f` Hz is `f / fs` cycles per step: 5 Hz at 100 Hz is
`0.05`.

`low_pass` keeps every bin when `cutoff = 0.5`: its comparison is
`rfftfreq(W) > cutoff`, so no bin is zeroed. `high_pass` refuses
`cutoff = 0.5`: no bin is above it, so the output would be zero. `add_sinusoid` at exactly `0.5`
with `phase: 0` is zero at every step: pick a frequency below Nyquist, or a
non-zero phase.

`low_pass` and `high_pass` have **global dependence**: every output step depends on the whole
window, so shifting where the window is cut changes the result even when the
underlying series is unchanged.

## Example

```yaml
operations:
  transformations:
    - name: low_pass
      type: low_pass
      cutoff:
        range: [0.05, 0.2]
        samples: 3
        mode: even
    - name: interference
      type: add_sinusoid
      frequency: 0.25
      amplitude: 0.1
    - name: sensor_noise
      type: jitter
      sigma: 0.05
      seed: 0
```

Listed transformations are applied **independently** to the same source window,
not chained. This is the `operations` part of a configuration; a complete one,
with its loader, is `examples/config/ett-procedural.yaml`.

## The series clock (`clock: series`)

By default (`clock: window`), `drift` and `add_sinusoid` count `t` from each
window's first step: a fault that starts with every sample. With
`clock: series`, `t` is the step on the **series clock**,
`t0_series + start_window + position in the window`, counted from the
reference the `t0_column` gives (`t0_series` is 0 for every series when the
loader has no `t0_column`: each series then starts at 0). Two windows that
share steps then get the same values there, and series that record at the
same time get the same drift or phase at the same moment.

`jitter` and `impulse_noise` take the same parameter. By default each window
draws its own noise. With `clock: series`, the noise of a step is read at its
position on the series clock from a counter-based generator (numpy's
`Philox`), keyed by the `seed`, the window's `series_id`, the channel and the
parameters: two windows of one series get the same noise on the steps they
share, while two series, or two channels, get independent noise, even at the
same moment. The channel is its index in the series (the loader's
`source_channels` column), so its noise is the same whichever other channels
are selected.

```yaml
    - name: slow_drift
      type: drift
      slope: 0.0001
      clock: series
```

On the series clock, the ramp grows over the whole recording, not over one
window: pick the slope for the length of the series (17,000 hourly steps at
`0.0001` add 1.7). The series clock needs each window's position (and, for the
noises, its `series_id`), which the `timeseries_parquet` loader provides;
`apply` on bare windows refuses `clock: series`.

## Requiring window consistency

When windows transformed separately must stay continuous with each other (to
stitch them back into a series, or to feed consecutive windows to a
forecaster), require it in the configuration:

```yaml
operations:
  requires:
    properties:
      window_consistent: true
  transformations:
    - name: recalibration
      type: level_shift
      offset: 0.5
```

The configuration is refused at load if a transformation is not
window-consistent: `level_shift` always is, `drift`, `add_sinusoid`,
`jitter` and `impulse_noise` are with `clock: series`, and the others are not
(see the list above). The
refusal names each such transformation:

```text
The job configuration is refused:
operations: transformations that do not meet operations.requires:
  - ramp (drift): window_consistent is False, required True; to meet it, set clock: 'series'
  - smoothing (low_pass): window_consistent is False, required True
```

When changing one parameter would meet the requirement, the line says which:
here, `drift` on the series clock. No parameter makes `low_pass`
window-consistent today, so its line has no suggestion.

See the core package, [Required properties](https://safenai.github.io/kcai-data-sampling/packages/kcai-data-sampling-core.html#required-properties),
for how requirements are checked.

### Try it from the terminal

Two shipped configs, on the ETT sample (`python scripts/fetch_ett_sample.py`
first), run from the repository root. The first requires window consistency
from transformations that cannot all give it:

```bash
kcai-data-sampling process -p examples/config/ett-continuity-refused.yaml
```

Nothing runs; the command exits with code 1 and says why:

```text
The job configuration is refused:
operations: transformations that do not meet operations.requires:
  - degradation (drift): window_consistent is False, required True; to meet it, set clock: 'series'
  - probe_noise (jitter): window_consistent is False, required True; to meet it, set clock: 'series'
  - smoothing (low_pass): window_consistent is False, required True
```

`recalibration` (`level_shift`) meets the requirement, so it is not listed.
The second config applies the fix: `clock: series` on `drift` and `jitter`,
and no `low_pass`:

```bash
kcai-data-sampling process -p examples/config/ett-continuity-accepted.yaml
```

It runs and writes one window per transformation and source window
(`Wrote ledger with 4314 rows`: 3 transformations × 1,438 one-week windows),
under `examples/outputs/ett-continuity-accepted/`. Every row of the ledger
records `{"window_consistent": true}` in its `properties` column, and windows
one day apart agree on their 144 shared hours: the continuity notebook
(`examples/notebooks/timeseries-continuity.ipynb`) shows how to check it.

The requirement itself is checked too. Each of these changes to
`ett-continuity-accepted.yaml` is refused, with exit code 1:

| Change | Message |
|---|---|
| `window_consistant: true` (a typo) | `unknown property 'window_consistant'; registered properties: ['window_consistent']` |
| `window_consistent: "true"` (a string) | `property 'window_consistent': invalid required value 'true'` … `Input should be a valid boolean` |
| a transformation of a package that does not declare the property, e.g. `{name: mirror, type: horizontal_flip}` | `mirror (horizontal_flip): does not declare 'window_consistent'` |

Without `requires`, nothing is checked: `ett-continuity-refused.yaml` without
its `requires` block runs, and the ledger records `{"window_consistent":
false}` for `drift`, `jitter` and `low_pass`.

## Demo on real data (ETT)

[ETT](https://github.com/zhouhaoyi/ETDataset) (*Electricity Transformer
Temperature*) is the reference forecasting benchmark: hourly load and oil
temperature of power transformers. The demo treats the oil temperature as a
transformer operator would, with two use cases:

- **forecasting**: degraded histories (`jitter`, `low_pass`) measure how fast
  a forecaster's error grows (`examples/config/ett-forecasting.yaml`);
- **anomaly detection**: harmless variability (`jitter`, `low_pass`, and the
  `colored_noise`, `ou_noise` and `garch_noise` noises swept from mild to
  strong) and injected faults (`drift` for cooling degradation, `level_shift`
  for a calibration offset, `add_sinusoid` for cooling cycling,
  `impulse_noise` for acquisition glitches) measure a
  detector's false alarms, how much variability it tolerates and the smallest
  fault it catches (`examples/config/ett-anomaly.yaml`). The label of each generated window is
  read from the ledger.

```bash
python scripts/fetch_ett_sample.py
kcai-data-sampling process -p examples/config/ett-anomaly.yaml
kcai-data-sampling process -p examples/config/ett-forecasting.yaml
```

The repository ships six configs on ETT, all on the oil temperature cut into
one-week windows:

| Config | What it generates | Outputs |
| --- | --- | --- |
| `ett-procedural.yaml` | `low_pass` at three cutoffs, `high_pass`, a 6-hour `add_sinusoid`, `jitter`, `hold`, `dropout`; a window every half week | 3,296 |
| `ett-noises.yaml` | the four time-series noises, `colored_noise`, `ou_noise`, `garch_noise`, `impulse_noise` | 5,752 |
| `ett-forecasting.yaml` | degraded histories: `jitter` and `low_pass`, swept | 11,504 |
| `ett-anomaly.yaml` | harmless variability and faults, swept | 60,396 |
| `ett-continuity-refused.yaml` | nothing: refused at load, see [Try it from the terminal](#try-it-from-the-terminal) | — |
| `ett-continuity-accepted.yaml` | the same, fixed: `clock: series` on `drift` and `jitter` | 4,314 |

`examples/notebooks/timeseries-walkthrough.ipynb` is the same demo as a
tutorial. It cuts the windows with the loader, shows what `low_pass`,
`add_sinusoid` and `jitter` do exactly (spectra,
seed guarantees), sweeps the parameters itself, evaluates simple stand-in
models from `examples/notebooks/helpers/ett_models.py`, then runs the three
ETT configs, checks that the pipeline writes the same windows and replays a
ledger row bit for bit (it needs scikit-learn and matplotlib, which are not
workspace dependencies).

`examples/notebooks/timeseries-continuity.ipynb` is about continuity between
windows: why windows transformed separately can disagree, how to check that
they agree, what each transformation declares, and how `clock: series` makes
them agree.

ETT is licensed CC BY-ND 4.0: the data is downloaded by the script, never
shipped, and the generated windows (payloads, ledgers) are never committed.
The notebook shows plots and summary tables of them, not the data itself.

## Notes

- **The regime is not declared.** Whether an output is an augmentation or a
  corruption is judged downstream, against a task: the same low-pass keeps
  "is the machine running?" answerable and destroys a high-frequency fault.
- **The window is the sample.** Each window is transformed on its own. With
  overlapping windows, a step shared by two windows can get two different
  outputs, one per window, unless the transformation is window-consistent
  (see [Requiring window consistency](#requiring-window-consistency)).
- **Floating point only.** Integer input is refused rather than silently
  truncated on the way back.
