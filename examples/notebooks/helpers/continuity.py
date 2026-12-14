"""Plotting functions of the time-series continuity notebook, presentation only.

The notebook keeps everything a user may want to reuse (reading the data,
cutting windows, the continuity checks, job configs, the ledger); only the
figures are drawn here.
"""

import matplotlib.pyplot as plt
import numpy as np

#: Floor of the log-scale spectra, so that zeroed frequencies stay on the plot.
FLOOR = 1e-3


def _key(window):
    """``(series_id, start_window, end_window)`` of a one-window batch."""
    row = window.columns.to_pylist()[0]
    return row["series_id"], row["start_window"], row["end_window"]


def _spectrum(signal, steps_per_day=24):
    """Single-sided amplitude spectrum, against frequency in cycles per day."""
    amplitude = np.abs(np.fft.rfft(signal)) / len(signal)
    amplitude[1:] *= 2
    if len(signal) % 2 == 0:
        amplitude[-1] /= 2
    return np.fft.rfftfreq(len(signal), 1 / steps_per_day), amplitude


def plot_windows(series, series_id, windows, names, shared, join, margin=24):
    """The recorded series, and one bar per window under it.

    Args:
        series: The recorded values of the series.
        series_id: Its name, for the labels.
        windows: One-window batches of that series.
        names: One label per window.
        shared: ``(first, last)`` steps shared by two of the windows, shaded.
        join: The step where two adjacent windows join, dashed.
        margin: Steps shown before the first and after the last window.
    """
    keys = [_key(w) for w in windows]
    steps = np.arange(min(k[1] for k in keys) - margin, max(k[2] for k in keys) + 1 + margin)
    fig, (ax, ax_w) = plt.subplots(2, 1, figsize=(13, 4.2), sharex=True, gridspec_kw={"height_ratios": [3, 1.3]})
    ax.plot(steps, series[steps], lw=0.8, color="black")
    ax.set_ylabel("oil temperature (°C)")
    ax.set_title(f"{series_id}, recorded, and {len(windows)} of its windows", loc="left", fontsize=10)
    for row, ((_, start, end), name) in enumerate(zip(keys, names, strict=True)):
        ax_w.broken_barh([(start, end - start + 1)], (row - 0.35, 0.7), color=f"C{row}")
        ax_w.text(start + 2, row, f"{name}: hours {start} to {end}", va="center", fontsize=9, color="white")
    for axis in (ax, ax_w):
        axis.axvspan(shared[0], shared[1] + 1, color="gray", alpha=0.12, lw=0)
        axis.axvline(join, color="gray", ls="--", lw=0.8)
    ax_w.set_yticks(range(len(names)), names)
    ax_w.set_ylim(len(names) - 0.4, -0.6)
    ax_w.set_xlabel(f"hour of {series_id}   (grey: shared hours; dashed: where two adjacent windows join)")
    fig.tight_layout()
    plt.show()


def plot_transformed_windows(series, series_id, outputs, mark=None, title="", margin=24):
    """The recorded series, and transformed windows drawn at their place in it.

    Args:
        series: The recorded values of the series.
        series_id: Its name, for the labels.
        outputs: ``{label: (window, transformed values)}``.
        mark: A step to mark with a dashed line, or ``None``.
        title: The figure title.
        margin: Steps shown before the first and after the last window.
    """
    keys = [_key(w) for w, _ in outputs.values()]
    steps = np.arange(min(k[1] for k in keys) - margin, max(k[2] for k in keys) + 1 + margin)
    fig, ax = plt.subplots(figsize=(13, 3.2))
    ax.plot(steps, series[steps], lw=0.8, color="black", label="recorded")
    for label, (window, values) in outputs.items():
        _, start, end = _key(window)
        ax.plot(np.arange(start, end + 1), values, lw=1.0, label=label)
    if mark is not None:
        ax.axvline(mark, color="gray", ls="--", lw=0.8)
    ax.set_xlabel(f"hour of {series_id}")
    ax.set_ylabel("oil temperature (°C)")
    ax.set_title(title, loc="left", fontsize=10)
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    plt.show()


def plot_stitched(signals, cutoff, join):
    """Stitched signals over time (left), and their amplitude spectra (right).

    Args:
        signals: ``{label: 1-D signal}``, all of the same length.
        cutoff: A cutoff to mark on the spectrum, in cycles per step.
        join: The step where the stitched windows join.
    """
    fig, (ax_t, ax_f) = plt.subplots(1, 2, figsize=(13, 3.2), gridspec_kw={"width_ratios": [3, 2]})
    for label, signal in signals.items():
        ax_t.plot(signal, lw=0.9, label=label)
        frequency, amplitude = _spectrum(signal)
        ax_f.semilogy(frequency, np.maximum(amplitude, FLOOR), lw=0.9, label=label)
    length = len(next(iter(signals.values())))
    ax_t.axvline(join, color="gray", ls="--", lw=0.8)
    ax_t.set_xlabel("hour of the stitched windows")
    ax_t.set_ylabel("oil temperature (°C)")
    ax_t.set_xticks(range(0, length + 1, 24))
    ax_f.axvline(cutoff * 24, color="gray", ls="--", lw=0.8)
    ax_f.set_ylim(FLOOR / 2, None)
    ax_f.set_xlabel("frequency (cycles per day)")
    ax_f.set_ylabel("amplitude (°C)")
    ax_f.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    plt.show()


def plot_added_by_clock(make, windows, series_id, legend_loc="upper right"):
    """What a transformation adds to each window, at its place, on each clock.

    Args:
        make: Builds the transformation from a clock (``"window"`` or
            ``"series"``).
        windows: One-window batches of one series.
        series_id: The series, for the labels.
        legend_loc: Where the legend goes in the upper panel.
    """
    fig, axes = plt.subplots(2, 1, figsize=(13, 5), sharex=True)
    for ax, clock in zip(axes, ("window", "series"), strict=True):
        transformation = make(clock)
        for window in windows:
            _, start, end = _key(window)
            added = transformation.transform(window)[0].x[:, 0] - window.data[0, :, 0]
            ax.plot(np.arange(start, end + 1), added, lw=1.0, label=f"window starting at hour {start}")
        ax.set_title(f"clock: {clock}", loc="left", fontsize=10)
        ax.set_ylabel("added (°C)")
    axes[0].legend(loc=legend_loc, fontsize=8, ncol=3)
    axes[1].set_xlabel(f"hour of {series_id}")
    fig.tight_layout()
    plt.show()
