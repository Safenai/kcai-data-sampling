"""Plotting functions of the time-series walkthrough notebook, presentation only.

The notebook keeps everything a user may want to reuse (reading the data,
cutting windows, transforming them, the models and their scores); only the
figures are drawn here.
"""

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle

#: Floor of the log-scale spectra, so that zeroed frequencies stay on the plot.
FLOOR = 1e-3
#: One week, in steps (hours).
WEEK = 168


def _spectrum(week):
    """Single-sided amplitude spectrum, against frequency in cycles per day."""
    amplitude = np.abs(np.fft.rfft(week)) / len(week)
    amplitude[1:] *= 2
    if len(week) % 2 == 0:
        amplitude[-1] /= 2
    return np.fft.rfftfreq(len(week), 1 / 24), amplitude


def _image_panel(ax):
    """Image classification: a picture and its annotation (a drawing, for the comparison)."""
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")
    ax.add_patch(Rectangle((0.6, 0.6), 5.2, 4.6, facecolor="none", edgecolor="black", lw=1.5))
    ax.add_patch(Circle((4.4, 3.9), 0.55, color="C1"))
    ax.add_patch(Polygon([(0.6, 0.6), (2.4, 3.3), (3.5, 2.0), (4.4, 2.8), (5.8, 0.6)], closed=True, color="C0"))
    ax.add_patch(FancyBboxPatch((6.5, 2.4), 3.1, 1.0, boxstyle="round,pad=0.12", facecolor="white", edgecolor="black", lw=1.2))
    ax.text(8.05, 2.9, 'label: "mountain"', ha="center", va="center", fontsize=13)
    ax.plot([5.85, 6.4], [2.9, 2.9], color="black", lw=1.2)
    ax.set_title("One image, one annotation", loc="left")


def plot_series(series, start, ends):
    """Every series over time, with its evaluation part shaded.

    Args:
        series: ``{series_id: (T,) oil temperature}``.
        start: The timestamp of the first step, shared by the series.
        ends: ``{series_id: first evaluation step}``.
    """
    fig, axes = plt.subplots(len(series), 1, figsize=(12.2, 6.2), sharex=True, sharey=True)
    for ax, (sid, ot) in zip(axes, series.items()):
        t = pd.date_range(start, periods=len(ot), freq="h")
        ax.plot(t, ot, lw=0.5)
        ax.axvspan(t[ends[sid]], t[-1], color="gray", alpha=0.15, lw=0)
        ax.text(t[ends[sid]], 0.95, "  evaluation", transform=ax.get_xaxis_transform(), va="top", fontsize=13)
        ax.set_title(f"{sid}: oil temperature (°C)", loc="left")
    fig.tight_layout()
    plt.show()


def plot_sample(series, start, week, original, generated, generated_label):
    """An image sample next to a time-series one: the window in its series, then a generated version.

    Args:
        series: The ``(T,)`` oil temperature of the window's series.
        start: The timestamp of the series' first step.
        week: The window's first step.
        original: The ``(168,)`` recorded window.
        generated: The ``(168,)`` generated window.
        generated_label: The legend of the generated window.
    """
    t = pd.date_range(start, periods=len(series), freq="h")
    fig, axes = plt.subplots(1, 3, figsize=(18.1, 3.3))
    _image_panel(axes[0])
    ax = axes[1]
    a, b = week - 96, week + WEEK + 96
    ax.plot(t[a:b], series[a:b], color="gray", lw=1, alpha=0.6)
    ax.plot(t[week : week + WEEK], series[week : week + WEEK], label="history: 1 week")
    ax.plot(t[week + WEEK : week + WEEK + 24], series[week + WEEK : week + WEEK + 24], lw=2.5, label="next 24 h = label")
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=4))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.set_ylim(series[a:b].min() - 3, series[a:b].max() + 16)
    ax.legend(loc="upper left", ncol=2, fontsize=12)
    ax.set_title("A window cut out of the series", loc="left")
    ax = axes[2]
    ax.plot(original, label="recorded")
    ax.plot(generated, label=generated_label)
    ax.set_ylim(0, 75)
    ax.set_xticks(range(0, WEEK + 1, 24))
    ax.legend(loc="upper left", fontsize=12)
    ax.set_title("The same week, with a generated fault", loc="left")
    fig.tight_layout(w_pad=2.5)
    plt.show()


def plot_generated(original, generated):
    """The recorded week against four generated versions of it, one panel each.

    Args:
        original: The ``(168,)`` recorded week.
        generated: ``{title: (168,) generated week}``, four entries.
    """
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 6.5), sharex=True, sharey=True)
    for ax, (title, values) in zip(axes.flat, generated.items()):
        ax.plot(original, label="recorded")
        ax.plot(values, label="generated")
        ax.set_title(title, loc="left")
        ax.set_xticks(range(0, WEEK + 1, 24))
    for ax in axes[1]:
        ax.set_xlabel("hour of the week")
    for ax in axes[:, 0]:
        ax.set_ylabel("°C")
    axes[0, 0].legend(loc="upper right", ncol=2)
    fig.tight_layout()
    plt.show()


def show_transform(before, transformed, label, channel, mark=None):
    """The week before and after: the signal (left) and its amplitude spectrum, log scale (right).

    Args:
        before: The ``(168,)`` week before the transformation.
        transformed: The same week after it.
        label: The legend of the transformed week.
        channel: ``{"name", "unit", "channels"}`` of the data selection, for the labels.
        mark: A frequency to mark on the spectrum, in cycles per step, or ``None``.
    """
    fig, (ax_t, ax_f) = plt.subplots(1, 2, figsize=(13, 3), gridspec_kw={"width_ratios": [3, 2]})
    for week, lab in [(before, "before"), (transformed, f"after: {label}")]:
        ax_t.plot(week, lw=0.9, label=lab)
        f, amplitude = _spectrum(week)
        ax_f.semilogy(f, np.maximum(amplitude, FLOOR), lw=0.9, label=lab)
    if mark is not None:
        ax_f.axvline(mark * 24, color="gray", ls="--", lw=0.8)
    ax_t.set_ylabel(f"{channel['name']} ({channel['unit']})")
    ax_t.set_xlabel("hour of the week")
    ax_t.set_xticks(range(0, WEEK + 1, 24))
    ax_t.legend(loc="upper right", fontsize=8)
    ax_f.set_ylim(FLOOR / 2, None)
    ax_f.set_ylabel(f"amplitude ({channel['unit']})")
    ax_f.set_xlabel("frequency (cycles per day)")
    fig.suptitle(f"{channel['name']} selection (channels: {channel['channels']})", fontsize=10)
    fig.tight_layout()
    plt.show()


def plot_forecast_errors(table, models, panels):
    """Forecast error against the size of a degradation, one panel per degradation.

    Args:
        table: Mean absolute error, indexed by ``(algorithm, value)``, one column per model.
        models: The model names, in legend order.
        panels: ``[(algorithm, title, x label, invert the x axis)]``.
    """
    fig, axes = plt.subplots(1, len(panels), figsize=(12.4, 5.2), sharey=True)
    for ax, (algorithm, title, xlabel, invert) in zip(axes, panels):
        curve = table.loc[algorithm]
        for model in models:
            ax.plot(curve.index, curve[model], marker="o", label=model)
        ax.set_title(title, loc="left")
        ax.set_xlabel(xlabel)
        if invert:
            ax.invert_xaxis()
    axes[0].set_ylabel("forecast error, next 24 h (°C)")
    axes[0].set_ylim(0, 3.4)
    axes[0].legend(loc="lower right")
    fig.tight_layout()
    plt.show()


def plot_noise_alarms(noise_alarms, roles, false_alarms):
    """Alert rate against the size of the added noise, one curve per noise.

    Args:
        noise_alarms: ``added_std`` (°C) and ``alert`` (%), indexed by ``(algorithm, value)``.
        roles: ``{algorithm: legend}``, the noises to draw.
        false_alarms: The alert rate on the recorded weeks (%), dashed.
    """
    fig, ax = plt.subplots(figsize=(12.4, 5.9))
    for algorithm, label in roles.items():
        curve = noise_alarms.loc[algorithm]
        ax.plot(curve.added_std, curve.alert, marker="o", label=label)
    ax.axhline(false_alarms, color="gray", lw=1.2, ls="--")
    ax.text(noise_alarms.added_std.max(), false_alarms - 1.5, f"false alarms on recorded weeks: {false_alarms:.1f} %",
            ha="right", va="top", color="gray", fontsize=13)
    ax.set_xlabel("noise added to the week, standard deviation (°C)")
    ax.set_ylabel("windows raising an alert (%)")
    ax.set_ylim(0, None)
    ax.legend(loc="upper left")
    fig.tight_layout()
    plt.show()


def plot_fault_rates(rates, xlabel, false_alarms, natural=None, label_high=False):
    """Alert rate against the size of a fault.

    Args:
        rates: Alert rate (%), indexed by the swept value.
        xlabel: The x label.
        false_alarms: The alert rate on the recorded weeks (%), dashed.
        natural: The upper end of the natural values, shaded, or ``None``.
        label_high: Put the dashed line's label above the point labels, when the
            curve stays close to the dashed line.
    """
    fig, ax = plt.subplots(figsize=(12.4, 5.9))
    if natural:
        ax.axvspan(0, natural, color="gray", alpha=0.15, lw=0)
        ax.text(natural / 2, 97, "natural\nweekly slopes", ha="center", va="top", fontsize=13)
    ax.plot(rates.index, rates.values, marker="o")
    ax.axhline(false_alarms, color="gray", lw=1.2, ls="--")
    label = f"{'dashed line: ' if label_high else ''}false alarms on recorded weeks: {false_alarms:.1f} %"
    ax.text(rates.index.max(), false_alarms + (14 if label_high else 2.5), label,
            ha="right", va="bottom", color="gray", fontsize=13)
    for x, y in rates.items():
        ax.annotate(f"{y:.0f} %", (x, y), textcoords="offset points", xytext=(0, 10), ha="center", fontsize=13)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("windows raising an alert (%)")
    ax.set_ylim(0, 112)
    ax.set_xticks(rates.index)
    fig.tight_layout()
    plt.show()
