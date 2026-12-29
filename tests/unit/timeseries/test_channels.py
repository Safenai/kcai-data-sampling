"""The ``channels`` of a time-series transformation: some channels change, the others are kept.

The base class hands the algorithm the listed channels only, so the behaviour
is the same for every algorithm of the package. Without ``channels``, nothing
changes: neither the values, nor the recorded parameters, which key the ids
and the draws.
"""

from typing import Any

from kcai_data_sampling_core.utils.registry import get_transformations_registry
from kcai_data_sampling_timeseries.api.selection import TimeSeriesBatch
from kcai_data_sampling_timeseries.api.transformations.jitter import Jitter
from kcai_data_sampling_timeseries.api.transformations.level_shift import LevelShift
import numpy as np
import pyarrow as pa
from pydantic import ValidationError
import pytest

#: Every algorithm of the package, with parameters that change its input.
CASES: dict[str, dict[str, Any]] = {
    "low_pass": {"cutoff": 0.1},
    "high_pass": {"cutoff": 0.1},
    "add_sinusoid": {"frequency": 0.1, "amplitude": 1.0},
    "jitter": {"sigma": 1.0},
    "drift": {"slope": 0.5},
    "level_shift": {"offset": 2.0},
    "hold": {"start": 8, "length": 16},
    "dropout": {"start": 8, "length": 16},
    "colored_noise": {"sigma": 1.0},
    "ou_noise": {"sigma": 1.0, "theta": 0.1},
    "garch_noise": {"sigma": 1.0},
    "impulse_noise": {"rate": 0.5, "amplitude": 1.0},
}


def _batch(channels: list[int] | None = None, start: int = 0, width: int = 32) -> TimeSeriesBatch:
    """Two windows of two series of four channels, as the loader would emit them.

    Args:
        channels: The channels kept by the loader, or ``None`` for all four.
        start: First step of the windows in their series.
        width: Number of steps of the windows.
    """
    series = np.random.default_rng(0).normal(size=(2, 64, 4))[:, start : start + width]
    columns = {"series_id": ["a", "b"], "start_window": [start, start], "t0_series": [0, 0]}
    if channels is not None:
        columns["source_channels"] = [channels, channels]
        series = series[:, :, channels]
    return TimeSeriesBatch(name="unit", dataset="unit", ids=["wa", "wb"], columns=pa.table(columns), data=series)


def test_every_algorithm_of_the_package_is_checked() -> None:
    """A new algorithm must join the cases below."""
    registry = get_transformations_registry()
    assert {n for n, c in registry.items() if c.__module__.startswith("kcai_data_sampling_timeseries.")} == set(CASES)


@pytest.mark.parametrize("name", sorted(CASES))
def test_only_the_listed_channels_change(name: str) -> None:
    """The listed channels change; the others come out identical, and the input is not written on."""
    batch = _batch()
    before = batch.data.copy()
    transformation = get_transformations_registry()[name]({**CASES[name], "channels": [1, 3], "seed": 0})
    out = transformation.apply_batch(batch)
    assert np.array_equal(out[..., [0, 2]], before[..., [0, 2]])
    assert not np.isclose(out[..., [1, 3]], before[..., [1, 3]]).all(axis=1).any()
    assert np.array_equal(batch.data, before)


@pytest.mark.parametrize("name", ["low_pass", "high_pass", "add_sinusoid", "drift", "level_shift", "hold", "dropout"])
def test_a_listed_channel_is_transformed_as_before(name: str) -> None:
    """For a deterministic algorithm, a channel gets the values it gets when all are transformed."""
    cls = get_transformations_registry()[name]
    some, every = (cls(p).apply_batch(_batch()) for p in ({**CASES[name], "channels": [2]}, CASES[name]))
    assert np.allclose(some[..., 2], every[..., 2])


def test_without_channels_nothing_new_is_recorded() -> None:
    """The parameters key the ids and the draws: an absent ``channels`` must not enter them."""
    assert LevelShift({"offset": 1.0}).params == {"offset": 1.0}
    assert LevelShift({"offset": 1.0, "channels": None}).params == {"offset": 1.0}
    assert LevelShift({"offset": 1.0, "channels": [2, 0]}).params == {"offset": 1.0, "channels": [0, 2]}


def test_channels_are_indices_in_the_series() -> None:
    """When the loader kept channels 1 and 3, channel 3 is the second one of the window."""
    batch = _batch(channels=[1, 3])
    out = LevelShift({"offset": 1.0, "channels": [3]}).apply_batch(batch)
    assert np.allclose(out - batch.data, [0.0, 1.0])


def test_a_channel_that_the_window_does_not_hold_is_refused() -> None:
    """A channel left out by the loader cannot be transformed."""
    with pytest.raises(ValueError, match=r"channels \[0\] are not in the window, which holds \[1, 3\]"):
        LevelShift({"offset": 1.0, "channels": [0]}).apply_batch(_batch(channels=[1, 3]))


@pytest.mark.parametrize("channels", [[], [-1], [1, 1]])
def test_wrong_channels_are_refused(channels: list[int]) -> None:
    """Empty, negative and repeated channels are config errors."""
    with pytest.raises(ValidationError, match="channels"):
        LevelShift({"offset": 1.0, "channels": channels})


def test_the_noise_of_a_channel_does_not_depend_on_the_others() -> None:
    """On the series clock, a channel draws the same noise whichever other channels are listed."""
    params = {"sigma": 1.0, "clock": "series", "seed": 0}
    alone = Jitter({**params, "channels": [2]}).apply_batch(_batch())
    together = Jitter({**params, "channels": [1, 2]}).apply_batch(_batch())
    every = Jitter(params).apply_batch(_batch())
    assert np.array_equal(alone[..., 2], together[..., 2])
    assert np.array_equal(alone[..., 2], every[..., 2])


def test_window_consistency_holds_with_channels() -> None:
    """On the series clock, a window agrees with the whole series on the listed channels too."""
    jitter = Jitter({"sigma": 1.0, "clock": "series", "seed": 0, "channels": [0, 3]})
    whole = jitter.apply_batch(_batch(width=64))
    window = jitter.apply_batch(_batch(start=10, width=20))
    assert np.array_equal(window, whole[:, 10:30])
