"""``compute.threads``: the number of threads that read the Parquet files.

pyarrow keeps one pool for the whole process: the job gives it the configured
size while it runs, and puts the previous size back.
"""

from pathlib import Path

from kcai_data_sampling_job import cli
from kcai_data_sampling_job.job import SamplingJob
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from tests.utils.configs import build_config, build_loader

PREVIOUS = 3


@pytest.fixture(autouse=True)
def _pool_of_three():
    """Start from a pool size that no test asks for."""
    original = pa.cpu_count()
    pa.set_cpu_count(PREVIOUS)
    yield
    pa.set_cpu_count(original)


@pytest.fixture
def reads(monkeypatch) -> list[tuple[bool, int]]:
    """``(use_threads, pool size)`` of every Parquet read."""
    seen: list[tuple[bool, int]] = []
    original = pq.ParquetFile.iter_batches

    def spy(self, *args, **kwargs):
        seen.append((kwargs["use_threads"], pa.cpu_count()))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(pq.ParquetFile, "iter_batches", spy)
    return seen


def _image_config(data: Path, root: Path, threads: int | None) -> dict:
    config = build_config(loaders=[build_loader(parquet_path=data)], output_root=root)
    if threads is not None:
        config["compute"]["threads"] = threads
    return config


@pytest.mark.parametrize(("threads", "expected"), [(1, (False, 1)), (2, (True, 2)), (None, (True, 4))])
def test_reads_use_the_configured_number(raw_bytes_data, tmp_path, reads, threads, expected) -> None:
    """The number reaches pyarrow, 4 by default, and the pool is put back."""
    cli.run(_image_config(raw_bytes_data, tmp_path, threads))
    assert set(reads) == {expected}
    assert pa.cpu_count() == PREVIOUS


def test_time_series_reads_use_it_too(tmp_path, reads) -> None:
    """The time-series loader reads with the same setting."""
    data = tmp_path / "series.parquet"
    pq.write_table(pa.table({"id": ["a"], "values": [[float(i) for i in range(8)]]}), data)
    cli.run(
        {
            "dataloaders": {
                "loaders": [
                    {
                        "name": "series",
                        "type": "timeseries_parquet",
                        "path": str(data),
                        "id_column": "id",
                        "values_column": "values",
                        "windows": {"mode": "consecutive", "window": 4},
                    }
                ]
            },
            "operations": {
                "outputs": {
                    "path": str(tmp_path / "ledger.parquet"),
                    "samples_dir": str(tmp_path / "payloads"),
                    "payload_format": "npy",
                },
                "transformations": [{"name": "jitter", "type": "jitter", "sigma": 0.1, "seed": 1}],
            },
            "compute": {"threads": 1, "progress_bar": False},
        }
    )
    assert set(reads) == {(False, 1)}


def test_the_number_does_not_change_the_output(raw_bytes_data, tmp_path) -> None:
    """Same files and same ledger with 1 and 4 threads."""
    found = []
    for threads in (1, 4):
        root = tmp_path / str(threads)
        cli.run(_image_config(raw_bytes_data, root, threads))
        found.append({str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()})
    assert found[0]
    assert found[0] == found[1]


def test_a_failed_job_puts_the_pool_back(raw_bytes_data, tmp_path, monkeypatch) -> None:
    """The size is the process's, so an error must not leave it changed."""

    def broken(self) -> dict[str, int]:
        raise RuntimeError("stop")

    monkeypatch.setattr(SamplingJob, "run", broken)
    with pytest.raises(RuntimeError, match="stop"):
        cli.run(_image_config(raw_bytes_data, tmp_path, 1))
    assert pa.cpu_count() == PREVIOUS
