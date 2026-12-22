"""Every ``errors`` setting does what it says: stop the job, or skip and count.

Each test breaks one thing in a small job and runs it under both actions. Also
checked: what is stopped by default, how the settings combine, that a batch
loses only its bad sample, how the failure rate counts, and when it stops the
job.
"""

from pathlib import Path

from kcai_data_sampling_core.models.global_ import ErrorsConfig
from kcai_data_sampling_images.api.transformations.horizontal_flip import HorizontalFlip
from kcai_data_sampling_job.cli import run
from kcai_data_sampling_job.utils.images import UnsupportedImageFormatError
from kcai_data_sampling_timeseries.api.transformations.jitter import Jitter
import numpy as np
from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

ROWS = 4


def _table(folder: Path, name: str = "images", **columns: list) -> Path:
    """Write ``ROWS`` small images, the image of row i filled with i, and their table.

    The images go next to ``folder`` when it is a dataset of several files.
    """
    images = folder.parent if folder.name == "folder" else folder
    paths = []
    for i in range(ROWS):
        Image.fromarray(np.full((8, 8, 3), i, np.uint8)).save(images / f"{i}.png")
        paths.append(str(images / f"{i}.png"))
    table = {"id": list("abcd"), "path": paths, "label": [f"label {i}" for i in "abcd"], **columns}
    pq.write_table(pa.table({k: v for k, v in table.items() if v is not None}), folder / f"{name}.parquet")
    return folder / f"{name}.parquet"


def _loader(path: Path, name: str = "images", **extra) -> dict:
    return {
        "name": name,
        "type": "parquet",
        "path": str(path),
        "id_column": "id",
        "sample_path": [{"column": "path"}],
        **extra,
    }


def _series_loader(folder: Path, **extra) -> dict:
    """A loader over 2 series of 8 and 2 steps, cut in windows of 4."""
    path = folder / "series.parquet"
    pq.write_table(
        pa.table({"series_id": ["long", "short"], "values": [[float(t) for t in range(8)], [0.0, 1.0]]}), path
    )
    windows = {"mode": "independent", "window": 4, "n_windows": 2, "non_overlap": True}
    entry = {"name": "series", "type": "timeseries_parquet", "path": str(path), "id_column": "series_id"}
    return {**entry, "values_column": "values", "windows": windows, **extra}


def _config(
    tmp_path: Path, loaders: list[dict], errors: dict | None, algorithm: str = "horizontal_flip", **ops
) -> dict:
    parameters = {"sigma": 0.1, "seed": 0} if algorithm == "jitter" else {}
    config = {
        "compute": {"progress_bar": False},
        "dataloaders": {"loaders": loaders},
        "operations": {
            "transformations": [{"name": "t", "type": algorithm, **parameters}],
            "outputs": {
                "path": str(tmp_path / "out" / "{selection}.parquet"),
                "samples_dir": str(tmp_path / "out" / "{selection}"),
                "payload_format": "npy" if algorithm == "jitter" else "images",
                "include": ["label"],
            },
            **ops,
        },
    }
    return config if errors is None else {**config, "errors": errors}


def _ledger(tmp_path: Path, name: str = "images") -> list[dict]:
    return pq.read_table(tmp_path / "out" / f"{name}.parquet").to_pylist()


def _skip(section: str, key: str, rate: float = 1) -> dict:
    return {"max_failure_rate": rate, section: {key: "silent_fail"}}


def _fail_on(monkeypatch, transformation: type, bad) -> list[int]:
    """Make ``apply`` fail on a batch that holds a bad sample; returns the batch sizes seen."""
    original, sizes = transformation.apply, []

    def apply(self, samples, *args, **kwargs):
        sizes.append(len(samples))
        if any(bad(x) for x in samples):
            raise RuntimeError("bad sample")
        return original(self, samples, *args, **kwargs)

    monkeypatch.setattr(transformation, "apply", apply)
    return sizes


def _bad_image(tmp_path: Path, kind: str) -> str:
    path = tmp_path / {"missing": "no.png", "damaged": "damaged.png", "empty": "empty.jpg", "text": "notes.txt"}[kind]
    if kind != "missing":
        path.write_bytes(b"" if kind == "empty" else b"not an image")
    return str(path)


# --- images ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("kind", "key"),
    [
        ("missing", "on_decode_failure"),
        ("damaged", "on_decode_failure"),
        ("empty", "on_decode_failure"),
        ("text", "on_unsupported_format"),
    ],
)
def test_an_unreadable_image_follows_its_own_setting(tmp_path: Path, kind: str, key: str) -> None:
    """It stops the job by default and names the setting that skips it; no other setting does."""
    paths = [str(tmp_path / f"{i}.png") for i in range(ROWS)]
    paths[1] = _bad_image(tmp_path, kind)
    loader = _loader(_table(tmp_path, path=paths))
    other = {"on_decode_failure": "on_unsupported_format", "on_unsupported_format": "on_decode_failure"}[key]
    for errors in (None, _skip("images", other)):
        with pytest.raises(ValueError, match=Path(paths[1]).name) as stopped:
            run(_config(tmp_path, [loader], errors))
        assert f"errors.images.{key}: silent_fail" in stopped.value.__notes__[-1]
        assert isinstance(stopped.value, UnsupportedImageFormatError) is (kind == "text")

    assert run(_config(tmp_path, [loader], _skip("images", key))) == {"images": ROWS - 1}


def test_the_rows_after_a_skipped_image_keep_their_own_columns(tmp_path: Path) -> None:
    """The ledger's source columns still belong to the row's own sample."""
    paths = [str(tmp_path / f"{i}.png") for i in range(ROWS)]
    paths[1] = _bad_image(tmp_path, "missing")
    run(_config(tmp_path, [_loader(_table(tmp_path, path=paths))], _skip("images", "on_decode_failure")))
    assert [(r["parent_id"], r["label"]) for r in _ledger(tmp_path)] == [(i, f"label {i}") for i in "acd"]


# --- transformations ------------------------------------------------------


@pytest.mark.parametrize("batch", [1, 3, ROWS])
def test_a_transformation_error_loses_only_its_sample(tmp_path: Path, monkeypatch, caplog, batch: int) -> None:
    """Same rows for any ``transform_batch_size``, and the log names the sample."""
    sizes = _fail_on(monkeypatch, HorizontalFlip, lambda x: x[0, 0, 0] == 2)
    loader = _loader(_table(tmp_path))
    errors = _skip("images", "on_transform_error", rate=0.25)
    run(_config(tmp_path, [loader], errors, transform_batch_size=batch))
    assert [r["parent_id"] for r in _ledger(tmp_path)] == list("abd")
    assert "horizontal_flip failed on sample c, skipped: bad sample" in caplog.text
    assert sizes == {1: [1, 1, 1, 1], 3: [3, 1, 1, 1, 1], 4: [4, 1, 1, 1, 1]}[batch]


def test_a_transformation_error_stops_the_job_by_default(tmp_path: Path, monkeypatch) -> None:
    """The error says which transformation, which sample and which setting."""
    _fail_on(monkeypatch, HorizontalFlip, lambda x: x[0, 0, 0] == 2)
    with pytest.raises(RuntimeError, match="bad sample") as stopped:
        run(_config(tmp_path, [_loader(_table(tmp_path))], None))
    assert stopped.value.__notes__ == [
        "horizontal_flip failed on sample c.",
        "To skip such samples, set errors.images.on_transform_error: silent_fail.",
    ]


def test_a_sample_counts_once_in_the_failure_rate(tmp_path: Path, monkeypatch) -> None:
    """Two transformations failing on 1 sample of 4 are 25 % of failures, not 50 %."""
    _fail_on(monkeypatch, HorizontalFlip, lambda x: x[0, 0, 0] == 2)
    for rate, stops in ((0.25, False), (0.24, True)):
        config = _config(tmp_path, [_loader(_table(tmp_path))], _skip("images", "on_transform_error", rate))
        config["operations"]["transformations"] *= 2
        config["operations"]["transformations"][1] = {"name": "again", "type": "horizontal_flip"}
        if stops:
            with pytest.raises(RuntimeError, match="1/4 samples in a transformation"):
                run(config)
        else:
            run(config)


def test_failures_at_load_and_in_a_transformation_add_up(tmp_path: Path, monkeypatch) -> None:
    """1 unreadable image and 1 failed transformation are 2 of 4 samples."""
    _fail_on(monkeypatch, HorizontalFlip, lambda x: x[0, 0, 0] == 2)
    paths = [str(tmp_path / f"{i}.png") for i in range(ROWS)]
    paths[1] = _bad_image(tmp_path, "missing")
    loader = _loader(_table(tmp_path, path=paths))
    run(_config(tmp_path, [loader], {"default": "silent_fail", "max_failure_rate": 0.5}))
    with pytest.raises(RuntimeError, match="1/4 rows failed at load and 1/3 samples"):
        run(_config(tmp_path, [loader], {"default": "silent_fail", "max_failure_rate": 0.49}))


# --- when the job stops ---------------------------------------------------


def test_the_job_stops_once_it_cannot_end_within_the_limit(tmp_path: Path, monkeypatch) -> None:
    """20 images and a limit of 10 %: the 3rd failure stops the job, the 2nd does not."""
    sizes = _fail_on(monkeypatch, HorizontalFlip, lambda x: True)
    table = pa.concat_tables([pq.read_table(_table(tmp_path))] * 5)
    pq.write_table(table, tmp_path / "images.parquet")
    with pytest.raises(RuntimeError, match="3/20 samples in a transformation"):
        run(_config(tmp_path, [_loader(tmp_path / "images.parquet")], _skip("images", "on_transform_error", 0.1)))
    assert len(sizes) == 3


def test_unreadable_images_stop_the_job_at_the_batch_they_are_in(tmp_path: Path, monkeypatch) -> None:
    """The batches before are processed, that one is not."""
    sizes = _fail_on(monkeypatch, HorizontalFlip, lambda x: False)
    good, bad = str(tmp_path / "0.png"), _bad_image(tmp_path, "missing")
    loader = _loader(_table(tmp_path, path=[good, bad, bad, good]), load_batch_size=1)
    with pytest.raises(RuntimeError, match="2/4 rows failed"):
        run(_config(tmp_path, [loader], _skip("images", "on_decode_failure", 0.25)))
    assert len(sizes) == 1


def test_skipped_files_above_the_limit_stop_the_job_before_it_starts(tmp_path: Path, monkeypatch) -> None:
    """Their rows are known from the start: no image is transformed."""
    sizes = _fail_on(monkeypatch, HorizontalFlip, lambda x: False)
    folder = tmp_path / "folder"
    folder.mkdir()
    _table(folder, "1")
    _table(folder, "2", id=None)
    with pytest.raises(RuntimeError, match="4/8 rows failed"):
        run(_config(tmp_path, [_loader(folder)], _skip("tabular", "on_missing_column", 0.4)))
    assert sizes == []


@pytest.mark.parametrize("failing", [{0}, {3}, {0, 1}, {0, 3}, {2, 3}])
def test_the_place_of_the_failures_does_not_matter(tmp_path: Path, monkeypatch, failing: set[int]) -> None:
    """At the limit exactly the job ends; just below it, it stops, first sample or last."""
    _fail_on(monkeypatch, HorizontalFlip, lambda x: int(x[0, 0, 0]) in failing)
    loader, rate = _loader(_table(tmp_path)), len(failing) / ROWS
    run(_config(tmp_path, [loader], _skip("images", "on_transform_error", rate)))
    assert len(_ledger(tmp_path)) == ROWS - len(failing)
    with pytest.raises(RuntimeError, match="above the max_failure_rate"):
        run(_config(tmp_path, [loader], _skip("images", "on_transform_error", rate - 0.01)))


# --- the total: the filtered selection ------------------------------------


def test_the_rows_a_filter_removes_do_not_count(tmp_path: Path) -> None:
    """2 rows kept and 1 of them unreadable are 50 %; the unreadable row removed is nothing."""
    good, bad = str(tmp_path / "0.png"), _bad_image(tmp_path, "missing")
    loader = _loader(_table(tmp_path, path=[good, bad, bad, good]), filters=[{"column": "id", "values": ["a", "b"]}])
    with pytest.raises(RuntimeError, match="1/2 rows failed"):
        run(_config(tmp_path, [loader], _skip("images", "on_decode_failure", 0.49)))
    assert run(_config(tmp_path, [loader], _skip("images", "on_decode_failure", 0.5))) == {"images": 1}


def test_a_skipped_file_counts_the_rows_its_filter_keeps(tmp_path: Path) -> None:
    """1 row of 4 in the skipped file and 1 of 4 in the other: 1/2."""
    folder = tmp_path / "folder"
    folder.mkdir()
    _table(folder, "1", path=None)
    _table(folder, "2")
    loader = _loader(folder, id_column=None, filters=[{"column": "id", "values": ["c"]}])
    with pytest.raises(RuntimeError, match="1/2 rows failed"):
        run(_config(tmp_path, [loader], _skip("tabular", "on_missing_column", 0.49)))
    run(_config(tmp_path, [loader], _skip("tabular", "on_missing_column", 0.5)))
    assert [r["parent_id"] for r in _ledger(tmp_path)] == ["6"]


@pytest.mark.parametrize("n_steps", [False, True])
def test_the_series_a_filter_removes_do_not_count(tmp_path: Path, monkeypatch, n_steps: bool) -> None:
    """The windows are those of the 2 series kept: the 2nd failure of 4 is above 25 %."""
    sizes = _fail_on(monkeypatch, Jitter, lambda x: True)
    loader = _series_loader(
        tmp_path,
        windows={"mode": "consecutive", "window": 4},
        filters=[{"column": "series_id", "values": ["a", "b"]}],
    )
    table = {"series_id": list("abcdef"), "values": [[0.0] * 8] * 6}
    pq.write_table(pa.table({**table, "n_steps": [8] * 6} if n_steps else table), tmp_path / "series.parquet")
    with pytest.raises(RuntimeError, match="2/4 samples in a transformation"):
        run(_config(tmp_path, [loader], _skip("timeseries", "on_transform_error", 0.25), "jitter"))
    assert len(sizes) == 2


# --- time series ----------------------------------------------------------


def test_an_invalid_series_follows_the_timeseries_section(tmp_path: Path, caplog) -> None:
    """``images`` does not apply to a series, and the job says so."""
    loader = _series_loader(tmp_path)
    with pytest.raises(ValueError, match="series 'short'") as stopped:
        run(_config(tmp_path, [loader], _skip("images", "on_decode_failure"), "jitter"))
    assert "errors.timeseries.on_invalid_series" in stopped.value.__notes__[-1]
    assert "errors.images has no effect: no loader reads images. This job uses errors.timeseries." in caplog.text
    caplog.clear()
    assert run(_config(tmp_path, [loader], _skip("timeseries", "on_invalid_series"), "jitter")) == {"series": 2}
    assert "has no effect" not in caplog.text


def test_a_failed_window_follows_the_timeseries_section(tmp_path: Path, monkeypatch) -> None:
    """``timeseries.on_transform_error`` skips it, ``images.on_transform_error`` does not."""
    _fail_on(monkeypatch, Jitter, lambda x: x[0, 0] == 0)
    loader = _series_loader(tmp_path, windows={"mode": "consecutive", "window": 4})
    with pytest.raises(RuntimeError, match="bad sample"):
        run(_config(tmp_path, [loader], _skip("images", "on_transform_error"), "jitter"))
    assert run(_config(tmp_path, [loader], _skip("timeseries", "on_transform_error", 0.5), "jitter")) == {"series": 1}


# --- Parquet files --------------------------------------------------------


def test_a_missing_file_skips_its_loader(tmp_path: Path, caplog) -> None:
    """The other loaders run; a job left with none of its files stops."""
    absent = _loader(tmp_path / "absent.parquet", "absent")
    loaders = [absent, _loader(_table(tmp_path))]
    with pytest.raises(FileNotFoundError) as stopped:
        run(_config(tmp_path, loaders, None))
    assert "errors.tabular.on_file_not_found" in stopped.value.__notes__[-1]
    errors = _skip("tabular", "on_file_not_found", 0)
    assert run(_config(tmp_path, loaders, errors)) == {"images": ROWS}
    assert "selection 'absent' skipped, file not found" in caplog.text
    with pytest.raises(FileNotFoundError, match="nothing was processed"):
        run(_config(tmp_path, [absent], errors))


@pytest.mark.parametrize("column", ["id", "path", "label"])
def test_a_file_without_a_needed_column_is_skipped(tmp_path: Path, column: str) -> None:
    """Its rows count as failed. The other files of the folder are read, ids included."""
    folder = tmp_path / "folder"
    folder.mkdir()
    _table(folder, "1", **{column: None})
    _table(folder, "2", id=list("efgh"))
    loader = _loader(folder, filters=[{"column": "label", "values": [f"label {i}" for i in "abcd"]}])
    with pytest.raises(ValueError, match=f"column '{column}' not found in .*1.parquet"):
        run(_config(tmp_path, [loader], None))
    run(_config(tmp_path, [loader], _skip("tabular", "on_missing_column", 0.5)))
    assert [r["parent_id"] for r in _ledger(tmp_path)] == list("efgh")
    with pytest.raises(RuntimeError, match="4/8 rows failed"):
        run(_config(tmp_path, [loader], _skip("tabular", "on_missing_column", 0.4)))


def test_a_skipped_file_does_not_change_the_row_numbers(tmp_path: Path) -> None:
    """Without an ``id_column``, the id is the row's position in the whole folder."""
    folder = tmp_path / "folder"
    folder.mkdir()
    _table(folder, "1", path=None)
    _table(folder, "2")
    run(_config(tmp_path, [_loader(folder, id_column=None)], _skip("tabular", "on_missing_column")))
    assert [r["parent_id"] for r in _ledger(tmp_path)] == ["4", "5", "6", "7"]


def test_a_series_file_without_a_needed_column_is_skipped(tmp_path: Path) -> None:
    """The time-series loader applies the same rule."""
    folder = tmp_path / "folder"
    folder.mkdir()
    pq.write_table(pa.table({"series_id": ["a"], "other": [1]}), folder / "1.parquet")
    pq.write_table(pa.table({"series_id": ["b"], "values": [[0.0] * 8]}), folder / "2.parquet")
    loader = _series_loader(tmp_path, path=str(folder))
    with pytest.raises(ValueError, match=r"column 'values' not found in .*1.parquet"):
        run(_config(tmp_path, [loader], None, "jitter"))
    assert run(_config(tmp_path, [loader], _skip("tabular", "on_missing_column", 0.5), "jitter")) == {"series": 2}
    with pytest.raises(RuntimeError, match="1/2 rows failed"):
        run(_config(tmp_path, [loader], _skip("tabular", "on_missing_column", 0.4), "jitter"))


def test_an_id_made_by_a_cast_is_not_a_missing_column(tmp_path: Path) -> None:
    """A cast may create the id column."""
    loader = _loader(
        _table(tmp_path, number=[7, 8, 9, 10]),
        id_column="number_str",
        transform=[{"column": "number", "to_type": "str"}],
    )
    run(_config(tmp_path, [loader], None))
    assert [r["parent_id"] for r in _ledger(tmp_path)] == ["7", "8", "9", "10"]


# --- how the settings combine ---------------------------------------------


def test_a_key_left_unset_follows_the_default() -> None:
    """Own value first, then ``errors.default``, which is ``fail_fast``."""
    assert set(ErrorsConfig().actions("images").values()) == {"fail_fast"}
    assert set(ErrorsConfig().actions("timeseries").values()) == {"fail_fast"}
    errors = ErrorsConfig.model_validate({"default": "silent_fail", "images": {"on_decode_failure": "fail_fast"}})
    assert errors.actions("images") == {
        "on_decode_failure": "fail_fast",
        "on_transform_error": "silent_fail",
        "on_unsupported_format": "silent_fail",
        "on_missing_column": "silent_fail",
        "on_file_not_found": "silent_fail",
    }


def test_the_operations_errors_reach_the_loaders(tmp_path: Path) -> None:
    """A key under ``operations.errors`` wins; the job's other keys still apply."""
    paths = [str(tmp_path / f"{i}.png") for i in range(ROWS)]
    paths[1] = _bad_image(tmp_path, "missing")
    config = _config(
        tmp_path,
        [_loader(_table(tmp_path, path=paths))],
        {"max_failure_rate": 0.5},
    )
    config["operations"]["errors"] = {"images": {"on_decode_failure": "silent_fail"}}
    assert run(config) == {"images": ROWS - 1}
