"""The series clock: where each window starts, and the ``clock`` parameter.

A window's first step on the series clock is ``t0_series + start_window``
(``t0_series`` is 0 when the loader has none). ``drift`` and ``add_sinusoid``
count their time on it with ``clock: series``; the default ``clock: window``
keeps each window on its own clock, as before.
"""

from kcai_data_sampling_timeseries.api.selection import TimeSeriesBatch
from kcai_data_sampling_timeseries.api.transformation import series_ids, series_origins
from kcai_data_sampling_timeseries.api.transformations.add_sinusoid import AddSinusoid
from kcai_data_sampling_timeseries.api.transformations.drift import Drift
from kcai_data_sampling_timeseries.transformations.drift import drift
import numpy as np
import pyarrow as pa
import pytest


def _batch(columns: dict) -> TimeSeriesBatch:
    """Three windows of 8 steps, one channel, with the given key columns."""
    return TimeSeriesBatch(
        name="clock",
        dataset="unit",
        ids=["a", "b", "c"],
        columns=pa.table(columns),
        data=np.zeros((3, 8, 1)),
    )


def test_origins_add_the_series_start_to_the_window_start() -> None:
    """``t0_series + start_window``, per window."""
    batch = _batch({"t0_series": [0, 0, 100], "start_window": [0, 4, 4]})
    assert series_origins(batch).tolist() == [0, 4, 104]


def test_origins_without_t0_series_count_from_each_series_start() -> None:
    """No ``t0_column`` in the loader: every series starts at 0 on the clock."""
    assert series_origins(_batch({"start_window": [0, 4, 8]})).tolist() == [0, 4, 8]


def test_origins_need_the_window_start() -> None:
    """Windows without their key columns cannot be placed on the clock."""
    with pytest.raises(ValueError, match="needs each window's start_window"):
        series_origins(_batch({"tag": ["x", "y", "z"]}))


def test_series_ids_read_the_series_id_column() -> None:
    """Each window's series, as text."""
    assert series_ids(_batch({"series_id": ["ETTh1", "ETTh1", "ETTh2"]})) == ["ETTh1", "ETTh1", "ETTh2"]


def test_series_ids_need_the_series_id_column() -> None:
    """Windows without ``series_id`` cannot tell their series."""
    with pytest.raises(ValueError, match="needs each window's series_id"):
        series_ids(_batch({"start_window": [0, 4, 8]}))


def test_the_window_clock_is_the_previous_behaviour() -> None:
    """``clock: window`` (the default) ignores the columns: each window starts at 0."""
    batch = _batch({"start_window": [0, 4, 8]})
    out = Drift({"slope": 1.0}).apply_batch(batch)
    assert np.array_equal(out[:, :, 0], np.tile(np.arange(8.0), (3, 1)))


def test_the_series_clock_reads_each_window_position() -> None:
    """``clock: series``: the ramp continues across windows of one series."""
    batch = _batch({"t0_series": [0, 0, 0], "start_window": [0, 4, 8]})
    out = Drift({"slope": 1.0, "clock": "series"}).apply_batch(batch)
    assert out[1, 0, 0] == 4.0
    assert out[2, -1, 0] == 15.0


@pytest.mark.parametrize(
    ("cls", "params"),
    [(Drift, {"slope": 1.0}), (AddSinusoid, {"frequency": 0.1, "amplitude": 1.0})],
)
def test_bare_windows_are_refused_on_the_series_clock(cls: type, params: dict) -> None:
    """``apply`` sees no columns: with ``clock: series`` it refuses rather than guess."""
    with pytest.raises(ValueError, match="clock: series needs each window's position"):
        cls({**params, "clock": "series"}).apply(np.zeros((1, 8, 1)))


def test_one_origin_per_window_is_required() -> None:
    """The math refuses positions that do not match the batch."""
    with pytest.raises(ValueError, match="one origin per window"):
        drift(np.zeros((3, 8, 1)), slope=1.0, origins=np.array([0, 4]))
