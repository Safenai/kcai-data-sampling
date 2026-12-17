"""``operations.outputs.write_threads``: the files are written in the background.

Whatever the number of threads, a run gives the same files and the same ledger.
The number of waiting samples is bounded, and a failed write stops the job.
"""

import gc
from pathlib import Path
import threading
import time
from types import SimpleNamespace
import weakref

from kcai_data_sampling_core.models.config import JobConfig
from kcai_data_sampling_job.cli import run
from kcai_data_sampling_job.job import SamplingJob
from kcai_data_sampling_job.outputwriter.api.images import ImagesOutputWriter
from kcai_data_sampling_job.outputwriter.api.npy import NpyOutputWriter
import numpy as np
from pydantic import ValidationError
import pytest

from tests.utils.configs import build_config, build_loader


def _config(data: Path, root: Path, **outputs) -> dict:
    """An image job writing under ``root`` with these ``operations.outputs`` keys."""
    config = build_config(loaders=[build_loader(parquet_path=data)], output_root=root)
    config["operations"]["outputs"].update(outputs)
    return config


def _files(root: Path) -> dict[str, bytes]:
    """Every file of a run, ledger included, by relative path."""
    return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def _output(i: int) -> SimpleNamespace:
    """An output whose pixels all equal ``i``."""
    return SimpleNamespace(id=f"{i:012x}", x=np.full((4, 4, 4), i, np.uint8))


def _write_threads() -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.name.startswith("kcai-write")]


@pytest.mark.parametrize("payload_format", ["images", "npy"])
@pytest.mark.parametrize("threads", [2, 4])
def test_threads_change_neither_the_files_nor_the_ledger(raw_bytes_data, tmp_path, payload_format, threads) -> None:
    """The output is byte-identical to the one of the main thread."""
    run(_config(raw_bytes_data, tmp_path / "one", payload_format=payload_format))
    run(_config(raw_bytes_data, tmp_path / "many", payload_format=payload_format, write_threads=threads))

    expected = _files(tmp_path / "one")
    assert len(expected) == 17  # 16 samples and the ledger
    assert _files(tmp_path / "many") == expected
    assert not _write_threads()


def test_the_default_writes_in_the_main_thread(tmp_path) -> None:
    """Without the setting, no thread is started."""
    seen = []

    class Writer(NpyOutputWriter):
        def encode(self, x: np.ndarray) -> bytes:
            seen.append(threading.current_thread())
            return super().encode(x)

    writer = Writer("npy", {"samples_dir": str(tmp_path)})
    writer.add_payload("s", _output(1))
    writer.flush()
    assert seen == [threading.main_thread()]


def test_the_waiting_samples_are_bounded(tmp_path) -> None:
    """The job pauses once ``2 x write_threads`` samples wait."""
    gate = threading.Event()

    class Writer(NpyOutputWriter):
        def encode(self, x: np.ndarray) -> bytes:
            gate.wait(10)
            return super().encode(x)

    writer = Writer("npy", {"samples_dir": str(tmp_path), "write_threads": 2})
    added = []

    def add_all() -> None:
        for i in range(8):
            writer.add_payload("s", _output(i))
            added.append(i)

    producer = threading.Thread(target=add_all)
    producer.start()
    deadline = time.monotonic() + 10
    while len(added) < 4 and time.monotonic() < deadline:
        time.sleep(0.01)
    producer.join(0.2)  # time to go past the bound, if it were not respected
    assert len(added) == 4

    gate.set()
    producer.join(10)
    writer.flush()
    assert len(list(tmp_path.iterdir())) == 8


@pytest.mark.parametrize("threads", [1, 2])
def test_a_failed_write_stops_the_job(raw_bytes_data, tmp_path, monkeypatch, threads) -> None:
    """The original error comes out of the run, and no thread is left."""

    def broken(self, x: np.ndarray) -> bytes:
        raise OSError("disk full")

    monkeypatch.setattr(ImagesOutputWriter, "encode", broken)
    with pytest.raises(OSError, match="disk full"):
        run(_config(raw_bytes_data, tmp_path, write_threads=threads))
    assert not _write_threads()


def test_a_transformation_may_reuse_its_array(tmp_path) -> None:
    """A waiting sample keeps its values when the next one overwrites the array."""
    gate = threading.Event()

    class Writer(NpyOutputWriter):
        def encode(self, x: np.ndarray) -> bytes:
            gate.wait(10)
            return super().encode(x)

    writer = Writer("npy", {"samples_dir": str(tmp_path), "write_threads": 2})
    shared = np.zeros((4, 4, 4), np.uint8)
    names = []
    for i in range(4):
        shared[...] = i
        names.append(writer.add_payload("s", SimpleNamespace(id=f"{i:012x}", x=shared)))
    gate.set()
    writer.flush()
    assert [np.unique(np.load(tmp_path / name)).tolist() for name in names] == [[0], [1], [2], [3]]


def test_a_waiting_sample_does_not_keep_its_batch(tmp_path) -> None:
    """Only the sample waits in memory, not the batch it is a view of."""
    gate = threading.Event()

    class Writer(NpyOutputWriter):
        def encode(self, x: np.ndarray) -> bytes:
            gate.wait(10)
            return super().encode(x)

    writer = Writer("npy", {"samples_dir": str(tmp_path), "write_threads": 2})
    batch = np.zeros((100, 4, 4, 4), np.uint8)
    alive = weakref.ref(batch)
    writer.add_payload("s", SimpleNamespace(id="0" * 12, x=batch[0]))
    del batch
    gc.collect()
    assert alive() is None
    gate.set()
    writer.flush()


def test_a_job_that_fails_elsewhere_stops_the_threads(raw_bytes_data, tmp_path, monkeypatch, caplog) -> None:
    """The job's own error comes out, a failed write is logged, no thread is left."""
    started = threading.Event()

    def broken_write(self, x: np.ndarray) -> bytes:
        started.set()
        raise OSError("disk full")

    def broken_row(*args) -> dict:
        assert started.wait(10)
        raise RuntimeError("job failed")

    monkeypatch.setattr(ImagesOutputWriter, "encode", broken_write)
    monkeypatch.setattr(SamplingJob, "_row", staticmethod(broken_row))
    with pytest.raises(RuntimeError, match="job failed"):
        run(_config(raw_bytes_data, tmp_path, write_threads=2))
    assert not _write_threads()
    assert "disk full" in caplog.text


def test_identical_outputs_are_written_once(tmp_path) -> None:
    """Two threads never write the same file at the same time."""
    gate = threading.Event()
    calls = []

    class Writer(NpyOutputWriter):
        def encode(self, x: np.ndarray) -> bytes:
            calls.append(1)
            gate.wait(10)
            return super().encode(x)

    writer = Writer("npy", {"samples_dir": str(tmp_path), "write_threads": 2})
    names = {writer.add_payload("s", _output(7)) for _ in range(3)}
    gate.set()
    writer.flush()
    assert len(names) == len(calls) == 1
    assert np.array_equal(np.load(next(tmp_path.iterdir())), _output(7).x)


def test_the_writer_works_again_after_a_flush(tmp_path) -> None:
    """The job flushes once per selection, with the same writer."""
    writer = NpyOutputWriter("npy", {"samples_dir": str(tmp_path / "{selection}"), "write_threads": 2})
    for selection in ("a", "b"):
        writer.add_payload(selection, _output(1))
        writer.flush()
        assert len(list((tmp_path / selection).iterdir())) == 1


def test_trace_only_starts_no_thread(raw_bytes_data, tmp_path) -> None:
    """``write_samples: false`` writes the ledger alone."""
    run(_config(raw_bytes_data, tmp_path, write_samples=False, write_threads=4))
    assert [Path(p).suffix for p in _files(tmp_path)] == [".parquet"]


def test_zero_threads_is_refused() -> None:
    """At least one thread writes."""
    with pytest.raises(ValidationError, match="write_threads"):
        JobConfig.model_validate(_config(Path("unused.parquet"), Path("unused"), write_threads=0))
