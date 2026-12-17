"""The ``timeseries_parquet`` loader: series rows in, window batches out.

A small table of three univariate series (20, 7 and 3 steps) is cut into
windows by both selections. Checked: which windows exist and their key
(``series_id``, ``t0_series``, ``source_channels``, ``start_window``, ``end_window``), what
``cut_windows`` puts in a window when called on one series, and how the
key columns are written (``series_id`` always, as text; a dataset column they
would overwrite is refused; a null ``t0`` is a failure), that ids are opaque and stable, that
the draw of independent windows is seeded and never depends on the batch
size, that overlap is refused when asked, how a bad series counts, and that
every batch declares the window space and carries the source columns.
"""

from itertools import pairwise
from pathlib import Path

from kcai_data_sampling_core.models.config import JobConfig
from kcai_data_sampling_core.utils.registry import PluginLoadedRegistry
from kcai_data_sampling_job.dataloaders.api.timeseries import (
    ConsecutiveTimeSeriesSamples,
    IndependentTimeSeriesSamples,
    IndependentWindowsConfig,
    TimeSeriesLoaderConfig,
    TimeSeriesParquetDataLoader,
    ConsecutiveWindowsConfig,
    as_series,
    as_series_arrow,
    cut_windows,
    independent_starts,
    window_id,
)
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pydantic
import pytest

from tests.utils.configs import build_config

LENGTHS = {"a": 20, "b": 7, "c": 3}

#: Skip and count the series that cannot be windowed, instead of stopping.
SKIP = {"on_invalid_series": "silent_fail"}


def _write_series(path: Path, rows: dict[str, list] | None = None, id_name: str = "series_id") -> Path:
    """Write one series per row: ``values[t] = 100 * series_index + t``.

    The values encode their own position, so a window's content tells which
    series and which steps it was cut from. ``id_name`` names the column of
    the series names.
    """
    if rows is None:
        rows = {sid: [100.0 * i + t for t in range(n)] for i, (sid, n) in enumerate(LENGTHS.items())}
    table = pa.table({id_name: list(rows), "values": list(rows.values()), "site": ["x"] * len(rows)})
    pq.write_table(table, path)
    return path


def _loader_config(path: Path, windows: dict, **extra) -> TimeSeriesLoaderConfig:
    """A resolved loader config over ``path``."""
    entry = {
        "name": "sensors",
        "type": "timeseries_parquet",
        "path": str(path),
        "id_column": "series_id",
        "values_column": "values",
        "windows": windows,
        **extra,
    }
    return TimeSeriesLoaderConfig.model_validate(entry)


def _batches(path: Path, windows: dict, errors: dict | None = None, **extra) -> list:
    """Every batch of the loader's single selection."""
    loader = TimeSeriesParquetDataLoader("sensors", _loader_config(path, windows, **extra), errors=errors)
    (selection,) = loader.get_selections()
    selection.bootstrap(None)
    return list(selection)


def _ids(batches: list) -> list[str]:
    return [i for b in batches for i in b.ids]


def _keys(batches: list) -> list[tuple[str, int]]:
    """``(series_id, start_window)`` of every window, in order."""
    return [
        (sid, start)
        for b in batches
        for sid, start in zip(b.columns["series_id"].to_pylist(), b.columns["start_window"].to_pylist(), strict=True)
    ]


def _ett_like_series() -> np.ndarray:
    """400 steps of 7 channels, ``values[t, c] = 10 * t + c``: a window's content tells its steps and channels."""
    return 10.0 * np.arange(400)[:, None] + np.arange(7)[None, :]


def test_cut_windows_is_what_a_window_holds() -> None:
    """The docstring's example: the 2nd 168-step week of ``ETTh1``, channel 6 only."""
    source = pa.table({"series_id": ["ETTh1"], "start": ["2016-07-01 00:00:00"], "freq": ["1h"]})
    data, columns, ids = cut_windows(
        _ett_like_series(), "ETTh1", source, ConsecutiveWindowsConfig(window=168), channels=[6]
    )
    assert data.shape == (2, 168, 1)
    assert np.array_equal(data[1, :, 0], 10.0 * np.arange(168, 336) + 6)
    assert columns.column_names == ["series_id", "start", "freq", "source_channels", "start_window", "end_window"]
    assert columns.to_pylist()[1] == {
        "series_id": "ETTh1",
        "start": "2016-07-01 00:00:00",
        "freq": "1h",
        "source_channels": [6],
        "start_window": 168,
        "end_window": 335,
    }
    assert ids == [window_id("ETTh1", 0, 167), "2ff6750be4c0"]


def test_cut_windows_adds_series_id_and_t0_series() -> None:
    """Without a ``series_id`` source column it is appended; ``t0`` becomes ``t0_series``."""
    data, columns, _ = cut_windows(
        _ett_like_series(), "M07", pa.table({"site": ["A"]}), ConsecutiveWindowsConfig(window=100, stride=150), t0=24
    )
    assert data.shape == (3, 100, 7)
    assert columns.column_names == ["site", "series_id", "t0_series", "start_window", "end_window"]
    assert columns["t0_series"].to_pylist() == [24, 24, 24]
    assert columns["start_window"].to_pylist() == [0, 150, 300]


def test_cut_windows_of_a_short_series_is_empty() -> None:
    """Shorter than one window: no window, and not an error."""
    data, columns, ids = cut_windows(
        _ett_like_series()[:50], "s", pa.table({"site": ["A"]}), ConsecutiveWindowsConfig(window=168)
    )
    assert data.shape == (0, 168, 7)
    assert columns.num_rows == 0
    assert "start_window" in columns.column_names
    assert ids == []


def test_cut_windows_refuses_a_missing_channel() -> None:
    """A selected channel the series does not have is an error."""
    with pytest.raises(ValueError, match="has 7 channels, no channel \\[9\\]"):
        cut_windows(
            _ett_like_series(), "s", pa.table({"site": ["A"]}), ConsecutiveWindowsConfig(window=10), channels=[9]
        )


def test_loader_is_registered() -> None:
    """The ``timeseries_parquet`` type resolves to the plugin and its schema."""
    registry = PluginLoadedRegistry.get_dataloaders_registry()
    assert registry["timeseries_parquet"] is TimeSeriesParquetDataLoader
    assert registry["timeseries_parquet"].Config is TimeSeriesLoaderConfig


def test_job_config_resolves_the_entry(tmp_path: Path) -> None:
    """A job config validates the entry against the loader's own schema."""
    loader = {
        "name": "sensors",
        "type": "timeseries_parquet",
        "path": str(tmp_path / "s.parquet"),
        "values_column": "values",
        "windows": {"mode": "independent", "window": 4, "n_windows": 2},
    }
    config = build_config(
        loaders=[loader],
        output_path=str(tmp_path / "{selection}.parquet"),
        samples_dir=str(tmp_path / "{selection}"),
    )
    entry = JobConfig.model_validate(config).dataloaders.loaders[0]
    assert isinstance(entry, TimeSeriesLoaderConfig)
    assert isinstance(entry.windows, IndependentWindowsConfig)


def test_consecutive_windows(tmp_path: Path) -> None:
    """W = 4, stride 3: starts 0, 3, …, 15 on ``a``, 0 and 3 on ``b``, none on ``c``.

    A window's values are the steps it covers.
    """
    batches = _batches(_write_series(tmp_path / "s.parquet"), {"mode": "consecutive", "window": 4, "stride": 3})
    assert _keys(batches) == [("a", s) for s in range(0, 17, 3)] + [("b", 0), ("b", 3)]
    data = np.concatenate([b.data for b in batches])
    assert data.shape == (8, 4, 1)
    assert np.array_equal(data[1, :, 0], [3.0, 4.0, 5.0, 6.0])
    assert np.array_equal(data[6, :, 0], [100.0, 101.0, 102.0, 103.0])


def test_stride_defaults_to_the_window(tmp_path: Path) -> None:
    """Without ``stride``, windows tile the series: 5 on ``a``, 1 on ``b``."""
    batches = _batches(_write_series(tmp_path / "s.parquet"), {"mode": "consecutive", "window": 4})
    assert _keys(batches) == [("a", 0), ("a", 4), ("a", 8), ("a", 12), ("a", 16), ("b", 0)]


def test_window_ids_are_opaque_and_stable(tmp_path: Path) -> None:
    """Each id is the hash of ``(series, start, end)``: unique, the same in both modes.

    An independent window drawn at a start the consecutive selection also cuts
    gets the same id, since it is the same window.
    """
    path = _write_series(tmp_path / "s.parquet")
    consecutive = _batches(path, {"mode": "consecutive", "window": 4, "stride": 1})
    ids = _ids(consecutive)
    assert len(set(ids)) == len(ids)
    assert ids[0] == window_id("a", 0, 3)
    assert all(len(i) == 12 and "@" not in i for i in ids)
    by_key = dict(zip(_keys(consecutive), ids, strict=True))
    independent = _batches(path, {"mode": "independent", "window": 4, "n_windows": 2, "seed": 0}, errors=SKIP)
    assert _ids(independent) == [by_key[k] for k in _keys(independent)]


def test_batches_declare_the_window_space_and_carry_columns(tmp_path: Path) -> None:
    """Each batch is ``(B, W, C)`` float64, time/channel, no range, plus columns."""
    batches = _batches(_write_series(tmp_path / "s.parquet"), {"mode": "consecutive", "window": 4}, load_batch_size=4)
    assert [len(b) for b in batches] == [4, 2]
    first = batches[0]
    assert first.data.dtype == np.float64
    assert first.sample_axes == ("time", "channel")
    assert first.value_range is None
    assert first.columns.column_names == ["series_id", "site", "start_window", "end_window"]
    assert first.columns.column("start_window").to_pylist() == [0, 4, 8, 12]
    assert first.columns.column("end_window").to_pylist() == [3, 7, 11, 15]


def _write_offsets(path: Path, offsets: list[int | None]) -> Path:
    """Write the series of :func:`_write_series` with an ``offset`` column (each series' ``t0``)."""
    _write_series(path)
    table = pq.read_table(path).append_column("offset", pa.array(offsets, pa.int32()))
    pq.write_table(table, path)
    return path


def test_t0_column_is_carried_as_t0_series(tmp_path: Path) -> None:
    """Each series' step 0, in steps from a shared reference, reaches its windows."""
    path = _write_offsets(tmp_path / "s.parquet", [0, 30, 50])
    batches = _batches(path, {"mode": "consecutive", "window": 4}, t0_column="offset")
    assert batches[0].columns.column_names == ["series_id", "site", "t0_series", "start_window", "end_window"]
    assert [t for b in batches for t in b.columns["t0_series"].to_pylist()] == [0] * 5 + [30]


def test_series_with_a_null_t0_is_a_failure(tmp_path: Path) -> None:
    """A null ``t0`` cannot be placed on the clock: the series is skipped and counted."""
    path = _write_offsets(tmp_path / "s.parquet", [0, None, 50])
    loader = TimeSeriesParquetDataLoader(
        "sensors", _loader_config(path, {"mode": "consecutive", "window": 4}, t0_column="offset"), errors=SKIP
    )
    (selection,) = loader.get_selections()
    selection.bootstrap(None)
    assert {k[0] for k in _keys(list(selection))} == {"a"}
    assert selection.failures == 1


def test_fail_fast_raises_on_a_null_t0(tmp_path: Path) -> None:
    """Under ``fail_fast`` a null ``t0`` aborts the read."""
    path = _write_offsets(tmp_path / "s.parquet", [0, None, 50])
    with pytest.raises(ValueError, match="series 'b' has a null offset"):
        _batches(
            path, {"mode": "consecutive", "window": 4}, t0_column="offset", errors={"on_invalid_series": "fail_fast"}
        )


@pytest.mark.parametrize(
    ("t0_column", "match"), [("missing", "column 'missing' not found in"), ("site", "integer step count")]
)
def test_bad_t0_column_is_refused(tmp_path: Path, t0_column: str, match: str) -> None:
    """A ``t0_column`` that is absent or not an integer is refused."""
    with pytest.raises(ValueError, match=match):
        _batches(_write_series(tmp_path / "s.parquet"), {"mode": "consecutive", "window": 4}, t0_column=t0_column)


def test_batch_size_never_changes_the_windows(tmp_path: Path) -> None:
    """Any ``load_batch_size`` yields the same windows in the same order."""
    path = _write_series(tmp_path / "s.parquet")
    windows = {"mode": "independent", "window": 3, "n_windows": 2, "seed": 0}
    reference = _batches(path, windows, load_batch_size=1000, errors=SKIP)
    for size in (1, 2, 5):
        batches = _batches(path, windows, load_batch_size=size, errors=SKIP)
        assert _ids(batches) == _ids(reference)
        assert np.array_equal(np.concatenate([b.data for b in batches]), np.concatenate([b.data for b in reference]))


def test_independent_windows_are_seeded(tmp_path: Path) -> None:
    """N windows per series, same seed → same draw."""
    path = _write_series(tmp_path / "s.parquet")
    windows = {"mode": "independent", "window": 3, "n_windows": 2, "seed": 0}
    keys = _keys(_batches(path, windows, errors=SKIP))
    assert keys == _keys(_batches(path, windows, errors=SKIP))
    assert [k[0] for k in keys] == ["a", "a", "b", "b", "c"][: len(keys)]
    assert keys != _keys(_batches(path, {**windows, "seed": 1}, errors=SKIP))


def test_non_overlapping_draw_keeps_windows_apart() -> None:
    """With ``non_overlap``, sorted starts are at least W apart, for any seed."""
    for seed in range(50):
        config = IndependentWindowsConfig(window=5, n_windows=4, non_overlap=True, seed=seed)
        starts = independent_starts(23, config, "s")
        assert all(b - a >= 5 for a, b in pairwise(starts))
        assert starts[-1] + 5 <= 23


def test_draw_that_cannot_fit_is_refused() -> None:
    """Three disjoint windows of 4 steps do not fit in 11 steps."""
    config = IndependentWindowsConfig(window=4, n_windows=3, non_overlap=True)
    with pytest.raises(ValueError, match="do not fit"):
        independent_starts(11, config, "s")


def test_series_that_cannot_be_windowed_counts_as_a_failure(tmp_path: Path) -> None:
    """``c`` (3 steps) cannot hold 2 distinct 3-step windows: skipped, counted."""
    path = _write_series(tmp_path / "s.parquet")
    loader = TimeSeriesParquetDataLoader(
        "sensors", _loader_config(path, {"mode": "independent", "window": 3, "n_windows": 2}), errors=SKIP
    )
    (selection,) = loader.get_selections()
    selection.bootstrap(None)
    assert {k[0] for k in _keys(list(selection))} == {"a", "b"}
    assert selection.failures == 1
    assert selection.nb_samples == 3


def test_fail_fast_raises_on_a_bad_series(tmp_path: Path) -> None:
    """Under ``fail_fast`` the same series aborts the read."""
    path = _write_series(tmp_path / "s.parquet")
    with pytest.raises(ValueError, match="do not fit"):
        _batches(path, {"mode": "independent", "window": 3, "n_windows": 2}, errors={"on_invalid_series": "fail_fast"})


def test_multichannel_series(tmp_path: Path) -> None:
    """``list<list<float>>`` rows give ``(W, C)`` windows."""
    rows = {"m": [[float(t), -float(t)] for t in range(6)]}
    batches = _batches(_write_series(tmp_path / "s.parquet", rows), {"mode": "consecutive", "window": 3})
    assert batches[0].data.shape == (2, 3, 2)
    assert np.array_equal(batches[0].data[1, :, 1], [-3.0, -4.0, -5.0])


def test_channels_select_the_sample(tmp_path: Path) -> None:
    """``channels: [2, 0]`` keeps those channels, in that order: the window is ``(W, 2)``."""
    rows = {"m": [[float(t), -float(t), 10.0 * t] for t in range(6)]}
    batches = _batches(
        _write_series(tmp_path / "s.parquet", rows), {"mode": "consecutive", "window": 3}, channels=[2, 0]
    )
    assert batches[0].data.shape == (2, 3, 2)
    assert np.array_equal(batches[0].data[1, :, 0], [30.0, 40.0, 50.0])
    assert np.array_equal(batches[0].data[1, :, 1], [3.0, 4.0, 5.0])
    assert batches[0].columns["source_channels"].to_pylist() == [[2, 0], [2, 0]]


def test_series_without_a_selected_channel_is_a_failure(tmp_path: Path) -> None:
    """A series that lacks a selected channel is skipped and counted; the others are cut."""
    rows = {"three": [[0.0, 1.0, 2.0]] * 4, "two": [[0.0, 1.0]] * 4}
    path = _write_series(tmp_path / "s.parquet", rows)
    loader = TimeSeriesParquetDataLoader(
        "sensors", _loader_config(path, {"mode": "consecutive", "window": 2}, channels=[2]), errors=SKIP
    )
    (selection,) = loader.get_selections()
    selection.bootstrap(None)
    assert _keys(list(selection)) == [("three", 0), ("three", 2)]
    assert selection.failures == 1


def test_selected_channels_make_channel_counts_comparable(tmp_path: Path) -> None:
    """Series of 2 and 3 channels stack once both keep channels 0 and 1."""
    rows = {"two": [[0.0, 1.0]] * 4, "three": [[0.0, 1.0, 2.0]] * 4}
    batches = _batches(
        _write_series(tmp_path / "s.parquet", rows), {"mode": "consecutive", "window": 2}, channels=[0, 1]
    )
    assert np.concatenate([b.data for b in batches]).shape == (4, 2, 2)


def test_channel_count_must_not_change(tmp_path: Path) -> None:
    """A series with another channel count than the first is a failure."""
    rows = {"one": [[0.0, 1.0]] * 4, "two": [[0.0, 1.0, 2.0]] * 4}
    path = _write_series(tmp_path / "s.parquet", rows)
    loader = TimeSeriesParquetDataLoader(
        "sensors", _loader_config(path, {"mode": "consecutive", "window": 2}), errors=SKIP
    )
    (selection,) = loader.get_selections()
    selection.bootstrap(None)
    assert _keys(list(selection)) == [("one", 0), ("one", 2)]
    assert selection.failures == 1


def test_null_series_is_a_failure(tmp_path: Path) -> None:
    """A null values row is skipped and counted."""
    table = pa.table({"series_id": ["a", "b"], "values": [[1.0, 2.0], None]})
    path = tmp_path / "s.parquet"
    pq.write_table(table, path)
    loader = TimeSeriesParquetDataLoader(
        "sensors", _loader_config(path, {"mode": "consecutive", "window": 2}), errors=SKIP
    )
    (selection,) = loader.get_selections()
    selection.bootstrap(None)
    assert _keys(list(selection)) == [("a", 0)]
    assert selection.failures == 1


@pytest.mark.parametrize("hole", [None, float("nan")], ids=["null", "NaN"])
def test_a_missing_value_fails_its_series(tmp_path: Path, hole: float | None) -> None:
    """One hole fails the whole series, and leaves the others alone."""
    rows = {"full": [0.0, 1.0, 2.0, 3.0], "holed": [0.0, 1.0, hole, 3.0]}
    path = _write_series(tmp_path / "s.parquet", rows)
    windows = {"mode": "consecutive", "window": 2}
    with pytest.raises(ValueError, match=r"'holed' has missing values \(null or NaN\): 1, the first at step 2"):
        _batches(path, windows)
    assert [series for series, _ in _keys(_batches(path, windows, errors=SKIP))] == ["full", "full"]


def test_a_missing_value_in_another_channel_does_not_matter(tmp_path: Path) -> None:
    """Only the selected channels must be complete."""
    rows = {"a": [[0.0, None], [1.0, 5.0]]}
    path = _write_series(tmp_path / "s.parquet", rows)
    (batch,) = _batches(path, {"mode": "consecutive", "window": 2}, channels=[0])
    assert batch.data[0, :, 0].tolist() == [0.0, 1.0]


def test_filters_select_series(tmp_path: Path) -> None:
    """A ``filters`` entry keeps only the matching series."""
    path = _write_series(tmp_path / "s.parquet")
    batches = _batches(path, {"mode": "consecutive", "window": 4}, filters=[{"column": "series_id", "values": ["b"]}])
    assert _keys(batches) == [("b", 0)]


def test_ids_fall_back_to_the_row_index(tmp_path: Path) -> None:
    """Without ``id_column`` the series id, hashed into the window id and written as ``series_id``, is its row index."""
    path = _write_series(tmp_path / "s.parquet", id_name="name")
    config = _loader_config(path, {"mode": "consecutive", "window": 7}).model_copy(update={"id_column": None})
    (selection,) = TimeSeriesParquetDataLoader("sensors", config).get_selections()
    selection.bootstrap(None)
    batches = list(selection)
    assert _ids(batches) == [window_id("0", 0, 6), window_id("0", 7, 13), window_id("1", 0, 6)]
    assert _keys(batches) == [("0", 0), ("0", 7), ("1", 0)]


def test_series_id_is_written_from_another_id_column(tmp_path: Path) -> None:
    """``id_column: name``: ``series_id`` holds the names, and ``name`` stays as it is."""
    path = _write_series(tmp_path / "s.parquet", id_name="name")
    batches = _batches(path, {"mode": "consecutive", "window": 7}, id_column="name")
    assert batches[0].columns.column_names == ["name", "site", "series_id", "start_window", "end_window"]
    assert _keys(batches) == [("a", 0), ("a", 7), ("b", 0)]
    assert batches[0].columns["name"].to_pylist() == ["a", "a", "b"]
    assert _ids(batches)[0] == window_id("a", 0, 6)


def test_series_id_is_text_whatever_the_id_type(tmp_path: Path) -> None:
    """An integer ``id_column`` is written as text, the value the window id is built from."""
    table = pa.table({"series_id": [7, 8], "values": [[0.0, 1.0], [2.0, 3.0]]})
    path = tmp_path / "s.parquet"
    pq.write_table(table, path)
    batches = _batches(path, {"mode": "consecutive", "window": 2})
    assert batches[0].columns.schema.field("series_id").type == pa.string()
    assert _keys(batches) == [("7", 0), ("8", 0)]
    assert _ids(batches) == [window_id("7", 0, 1), window_id("8", 0, 1)]


@pytest.mark.parametrize(
    ("column", "extra", "match"),
    [
        ("series_id", {"id_column": "name"}, "column 'series_id'.*or set id_column: series_id"),
        ("series_id", {"id_column": None}, "column 'series_id'.*or set id_column: series_id"),
        ("start_window", {"id_column": "name"}, "column 'start_window'.*rename it$"),
        ("t0_series", {"id_column": "name"}, "column 't0_series'"),
        ("source_channels", {"id_column": "name"}, "column 'source_channels'.*rename it$"),
    ],
)
def test_a_dataset_column_named_like_a_key_column_is_refused(
    tmp_path: Path, column: str, extra: dict, match: str
) -> None:
    """The loader would overwrite it: the dataset is refused at bootstrap."""
    path = _write_series(tmp_path / "s.parquet", id_name="name")
    table = pq.read_table(path).append_column(column, pa.array([1, 2, 3], pa.int64()))
    pq.write_table(table, path)
    with pytest.raises(ValueError, match=match):
        _batches(path, {"mode": "consecutive", "window": 4}, **extra)


def test_t0_column_may_already_be_named_t0_series(tmp_path: Path) -> None:
    """``t0_column: t0_series`` is not a conflict: the loader writes the same values back."""
    path = _write_series(tmp_path / "s.parquet")
    table = pq.read_table(path).append_column("t0_series", pa.array([0, 30, 50], pa.int64()))
    pq.write_table(table, path)
    batches = _batches(path, {"mode": "consecutive", "window": 4}, t0_column="t0_series")
    assert [t for b in batches for t in b.columns["t0_series"].to_pylist()] == [0] * 5 + [30]


def test_filtered_rows_keep_their_original_row_index(tmp_path: Path) -> None:
    """A filtered-out leading row still advances the fallback id counter."""
    path = _write_series(tmp_path / "s.parquet", id_name="name")
    batches = _batches(
        path,
        {"mode": "consecutive", "window": 7},
        id_column=None,
        filters=[{"column": "name", "values": ["b"]}],
    )
    assert _ids(batches) == [window_id("1", 0, 6)]
    assert np.array_equal(batches[0].data[0][:, 0], np.arange(100.0, 107.0))


def test_filtered_empty_batch_still_advances_the_row_index(tmp_path: Path) -> None:
    """A batch whose rows all filter out still advances the fallback counter."""
    rows = {sid: [100.0 * i + t for t in range(3)] for i, sid in enumerate(("a", "b", "c"))}
    path = _write_series(tmp_path / "s.parquet", rows, id_name="name")
    batches = _batches(
        path,
        {"mode": "consecutive", "window": 3},
        id_column=None,
        load_batch_size=1,
        filters=[{"column": "name", "values": ["b", "c"]}],
    )
    assert _ids(batches) == [window_id("1", 0, 2), window_id("2", 0, 2)]
    assert np.array_equal(batches[0].data[0][:, 0], rows["b"])
    assert np.array_equal(batches[1].data[0][:, 0], rows["c"])


def test_selection_class_follows_the_mode(tmp_path: Path) -> None:
    """``consecutive`` and ``independent`` build their own selection class."""
    path = tmp_path / "s.parquet"
    consecutive = TimeSeriesParquetDataLoader("s", _loader_config(path, {"mode": "consecutive", "window": 2}))
    independent = TimeSeriesParquetDataLoader(
        "s", _loader_config(path, {"mode": "independent", "window": 2, "n_windows": 1})
    )
    assert isinstance(consecutive.get_selections()[0], ConsecutiveTimeSeriesSamples)
    assert isinstance(independent.get_selections()[0], IndependentTimeSeriesSamples)


def test_batch_count_estimate(tmp_path: Path) -> None:
    """The progress estimate counts the windows of each mode."""
    path = _write_series(tmp_path / "s.parquet")
    for windows, expected in (
        ({"mode": "consecutive", "window": 4, "stride": 3}, 3),
        ({"mode": "independent", "window": 2, "n_windows": 2}, 2),
    ):
        loader = TimeSeriesParquetDataLoader("s", _loader_config(path, windows, load_batch_size=3))
        (selection,) = loader.get_selections()
        selection.bootstrap(None)
        assert selection.get_nb_batches() == expected


def test_arrow_series_match_the_python_path() -> None:
    """Every supported Arrow layout flattens to the same float64 series."""
    columns = [
        pa.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),
        pa.array([[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0]]]),
        pa.array(
            [[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]],
            type=pa.list_(pa.list_(pa.float64(), 2)),
        ),
        pa.array([[1, 2], [3, 4]], type=pa.list_(pa.float32())),
        pa.array([[1, 2], [3, 4]], type=pa.list_(pa.int64())),
        pa.array([[1.0, 2.0], [3.0, 4.0]], type=pa.list_(pa.float64(), 2)),
    ]
    for column in columns:
        for index in range(len(column)):
            assert np.array_equal(as_series_arrow(column, index), as_series(column[index].as_py()))


def test_as_series_rejects_a_null_row() -> None:
    """A null series row has no shape and is refused."""
    with pytest.raises(ValueError, match="null series row"):
        as_series(None)


def test_arrow_series_rejects_ragged_channels() -> None:
    """A variable-inner list with uneven channel counts is a failure."""
    column = pa.array([[[1.0, 2.0], [3.0]], [[4.0, 5.0]]])
    with pytest.raises(ValueError, match="constant channel count"):
        as_series_arrow(column, 0)


def test_filter_renames_an_existing_index_column(tmp_path: Path) -> None:
    """A source column named like the internal index does not break filtering."""
    path = _write_series(tmp_path / "s.parquet")
    table = pq.read_table(path).append_column("_timeseries_row_index", pa.array(["x", "y", "z"]))
    pq.write_table(table, path)
    windows = {"mode": "consecutive", "window": 4}
    batches = _batches(path, windows, filters=[{"column": "series_id", "values": ["a"]}])
    assert _keys(batches) == [("a", start) for start in range(0, 17, 4)]


def test_n_steps_is_used_for_the_batch_count_estimate(tmp_path: Path) -> None:
    """Bootstrap reads the explicit row count instead of rereading ``values``."""
    path = _write_series(tmp_path / "s.parquet")
    table = pq.read_table(path).append_column("n_steps", pa.array([4, 4, 4], pa.int64()))
    pq.write_table(table, path)
    windows = {"mode": "consecutive", "window": 4, "stride": 3}
    loader = TimeSeriesParquetDataLoader("s", _loader_config(path, windows, load_batch_size=3))
    (selection,) = loader.get_selections()
    selection.bootstrap(None)
    assert selection.get_nb_batches() == 1
    expected = [
        window_id(sid, start, start + 3) for sid, length in LENGTHS.items() for start in range(0, length - 3, 3)
    ]
    assert _ids(_batches(path, windows, load_batch_size=3)) == expected


def test_bootstrap_streams_lengths_across_files_and_filters(tmp_path: Path) -> None:
    """A filtered multi-file dataset counts only the series the filter keeps."""
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    _write_series(dataset / "one.parquet", {"a": [0.0] * 8, "b": [1.0] * 8})
    _write_series(dataset / "two.parquet", {"c": [2.0] * 8, "d": [3.0] * 8})
    windows = {"mode": "consecutive", "window": 4}
    config = _loader_config(
        dataset, windows, load_batch_size=2, filters=[{"column": "series_id", "values": ["b", "d"]}]
    )
    loader = TimeSeriesParquetDataLoader("s", config)
    (selection,) = loader.get_selections()
    selection.bootstrap(None)
    assert selection.nb_samples == 2
    assert selection.get_nb_batches() == 2
    batches = list(selection)
    assert [len(b.data) for b in batches] == [2, 2]
    assert _keys(batches) == [("b", 0), ("b", 4), ("d", 0), ("d", 4)]


def test_long_series_batches_stay_bounded(tmp_path: Path) -> None:
    """``load_batch_size`` alone governs output batches, even for one long series."""
    length = 1000
    path = _write_series(tmp_path / "s.parquet", {"long": [float(i) for i in range(length)]})
    windows = {"mode": "consecutive", "window": 4, "stride": 1}
    batches = _batches(path, windows, load_batch_size=7)
    assert len(batches) == (length - 3 + 6) // 7
    assert [len(b.data) for b in batches] == [7] * (len(batches) - 1) + [length - 3 - 7 * (len(batches) - 1)]
    assert all(len(b.columns) == len(b.data) and len(b.data.shape) == 3 for b in batches)
    assert _keys(batches)[:2] == [("long", 0), ("long", 1)]


def test_iteration_before_bootstrap_yields_nothing(tmp_path: Path) -> None:
    """A selection that was never bootstrapped has no dataset to read."""
    loader = TimeSeriesParquetDataLoader(
        "s", _loader_config(tmp_path / "s.parquet", {"mode": "consecutive", "window": 2})
    )
    (selection,) = loader.get_selections()
    assert list(selection) == []
    assert "consecutive" in repr(selection)


@pytest.mark.parametrize(
    "windows",
    [
        {"mode": "consecutive", "window": 0},
        {"mode": "consecutive", "window": 4, "stride": 0},
        {"mode": "independent", "window": 4},
        {"mode": "sliding", "window": 4},
        {"mode": "consecutive", "window": 4, "n_windows": 2},
    ],
)
def test_invalid_windows_are_refused(tmp_path: Path, windows: dict) -> None:
    """Bad lengths, a missing count, an unknown mode or a foreign key are refused."""
    with pytest.raises(pydantic.ValidationError):
        _loader_config(tmp_path / "s.parquet", windows)


@pytest.mark.parametrize(
    "extra",
    [
        {"sample_path": [{"column": "values"}]},
        {"transform": [{"column": "site", "to_type": "str"}]},
        {"channels": []},
        {"channels": [-1]},
        {"channels": [0, 0]},
    ],
)
def test_unsupported_keys_are_refused(tmp_path: Path, extra: dict) -> None:
    """Image-only keys and bad channel lists are refused."""
    with pytest.raises(pydantic.ValidationError):
        _loader_config(tmp_path / "s.parquet", {"mode": "consecutive", "window": 2}, **extra)


def test_values_that_are_not_a_series_are_refused() -> None:
    """A 3-D values row is not a series."""
    from kcai_data_sampling_job.dataloaders.api.timeseries import as_series

    with pytest.raises(ValueError, match="dimensions"):
        as_series([[[1.0]]])
