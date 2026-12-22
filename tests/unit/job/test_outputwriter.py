"""The two output writers' lifecycle and buffering.

The parquet writer must persist exactly what it was given, once, at ``flush``
(its single-file write is what makes the ledger batch-invariant); the images
writer buffers encoded payloads in memory, flushes at ``flush_batch_size``,
and in trace-only mode returns the content-hash artifact name without touching
the disk.
"""

import hashlib
import re

from kcai_data_sampling_core.models.config import JobConfig
from kcai_data_sampling_core.utils.registry import PluginLoadedRegistry
from kcai_data_sampling_images.api.transformations.horizontal_flip import HorizontalFlip
from kcai_data_sampling_job.cli import _build_writers
from kcai_data_sampling_job.outputwriter.api.images import ImagesOutputWriter
from kcai_data_sampling_job.outputwriter.api.parquet import ParquetOutputWriter
import numpy as np
from PIL import Image
from pydantic import ValidationError
import pyarrow.parquet as pq
import pytest

from tests.utils.configs import build_config, build_loader

ARTIFACT_RE = re.compile(r"^(?P<selection>.+)__(?P<id>[0-9a-f]{12})__(?P<c6>[0-9a-f]{6})\.png$")


def _outputs(synthetic_batch):
    """One Output per synthetic row, via a real transformation."""
    return HorizontalFlip({}).transform(synthetic_batch, synthetic_batch.value_range)


def _job_config(**outputs) -> JobConfig:
    """A validated image job with these ``operations.outputs`` keys."""
    config = build_config(loaders=[build_loader(parquet_path="unused.parquet")], output_root="unused")
    config["operations"]["outputs"].update(outputs)
    return JobConfig.model_validate(config)


def test_parquet_writer_writes_once_on_flush(tmp_path) -> None:
    """Ledger rows land in one parquet file at flush, whatever add_rows calls.

    The writer buffers across ``add_rows`` and writes a single table at
    ``flush`` — the mechanism behind the ledger being byte-identical for any
    flush batch size (batch invariance).
    """
    writer = ParquetOutputWriter(
        name="ledger",
        config={"path_pattern": str(tmp_path / "ledger" / "{selection}.parquet")},
    )
    writer.add_rows("synthetic", [{"parent_id": "a", "id": "111111111111"}, {"parent_id": "b", "id": "222222222222"}])
    writer.add_rows("synthetic", [{"parent_id": "c", "id": "333333333333"}])
    writer.flush()

    table = pq.read_table(tmp_path / "ledger" / "synthetic.parquet")
    assert table.column_names == ["parent_id", "id"]
    assert table.num_rows == 3
    assert table.column("parent_id").to_pylist() == ["a", "b", "c"]


def test_parquet_writer_second_selection_writes_a_fresh_file(tmp_path) -> None:
    """After a flush, a new selection gets its own file (fresh buffer state).

    Each selection's path is fixed at the first added batch and the buffer is
    cleared on flush, so consecutive selections never leak rows into each
    other's ledger.
    """
    writer = ParquetOutputWriter(
        name="ledger",
        config={"path_pattern": str(tmp_path / "ledger" / "{selection}.parquet")},
    )
    writer.add_rows("a", [{"id": "000000000001"}])
    writer.flush()
    writer.add_rows("b", [{"id": "000000000002"}])
    writer.flush()

    assert pq.read_table(tmp_path / "ledger" / "a.parquet").num_rows == 1
    assert pq.read_table(tmp_path / "ledger" / "b.parquet").num_rows == 1


def test_parquet_writer_requires_a_path_pattern() -> None:
    """A ledger writer without a ``path_pattern`` is misconfigured at build."""
    with pytest.raises(ValueError, match="requires a 'path_pattern'"):
        ParquetOutputWriter(name="ledger", config={})


def test_images_writer_flushes_at_the_threshold_buffer_size(tmp_path, synthetic_batch) -> None:
    """Payloads buffer in memory and flush exactly at flush_batch_size.

    With a threshold of 2, the first encode stays buffered (nothing on disk),
    the second triggers a flush (two files appear), and the final flush writes
    the rest — the writer never holds more than the bound, and flushing
    an empty buffer is a no-op.
    """
    writer = ImagesOutputWriter(
        name="images",
        config={"samples_dir": str(tmp_path / "{selection}"), "write_samples": True, "flush_batch_size": 2},
    )
    outputs = _outputs(synthetic_batch)

    writer.add_payload("synthetic", outputs[0])
    assert len(list((tmp_path / "synthetic").glob("*.png"))) == 0
    writer.add_payload("synthetic", outputs[1])
    assert len(list((tmp_path / "synthetic").glob("*.png"))) == 2
    writer.add_payload("synthetic", outputs[2])
    assert len(list((tmp_path / "synthetic").glob("*.png"))) == 2
    writer.flush()
    writer.flush()
    assert len(list((tmp_path / "synthetic").glob("*.png"))) == 3


def test_images_writer_pngs_decode_back_to_the_expected_pixels(tmp_path, synthetic_batch) -> None:
    """A written payload PNG round-trips to the transformed (H, W, 4) row.

    The stored bytes are the flipped row: opening the file gives the same
    widths, height, channels and value range the transformation produced.
    """
    writer = ImagesOutputWriter(
        name="images",
        config={"samples_dir": str(tmp_path / "{selection}"), "write_samples": True, "flush_batch_size": 100},
    )
    outputs = _outputs(synthetic_batch)
    names = [writer.add_payload("synthetic", o) for o in outputs]
    writer.flush()

    for name, output in zip(names, outputs, strict=True):
        restored = np.asarray(Image.open(tmp_path / "synthetic" / name))
        assert restored.shape == output.x.shape
        assert restored.dtype == np.uint8
        assert restored.min() >= 0
        assert restored.max() <= 255
        assert np.array_equal(restored, output.x)


def test_images_writer_artifact_name_is_content_addressed(tmp_path, synthetic_batch) -> None:
    """Artifact names are ``selection__id__c6.png`` with c6 hashing the pixels.

    The six-hex suffix verifiably hashes the decoded payload array, so a file
    can be re-derived from the row: identical pixels plus the same
    output id always name the same file.
    """
    writer = ImagesOutputWriter(
        name="images",
        config={"samples_dir": str(tmp_path / "{selection}"), "write_samples": True, "flush_batch_size": 100},
    )
    outputs = _outputs(synthetic_batch)
    names = [writer.add_payload("synthetic", o) for o in outputs]
    writer.flush()

    for name, output in zip(names, outputs, strict=True):
        match = ARTIFACT_RE.fullmatch(name)
        assert match is not None
        assert match.group("selection") == "synthetic"
        assert match.group("id") == output.id
        assert match.group("c6") == hashlib.sha1(output.x.tobytes()).hexdigest()[:6]
        assert (tmp_path / "synthetic" / name).exists


def test_images_writer_trace_only_writes_no_files(tmp_path, synthetic_batch) -> None:
    """Trace-only mode returns artifact hashes without touching the disk.

    ``write_samples: false`` means a pure recipe trace: every output still gets
    its content-addressed name, but nothing is buffered or written, so no
    payload directory appears at all.
    """
    writer = ImagesOutputWriter(
        name="images",
        config={"samples_dir": str(tmp_path / "{selection}"), "write_samples": False},
    )
    outputs = _outputs(synthetic_batch)
    names = [writer.add_payload("synthetic", o) for o in outputs]

    assert len(names) == len(outputs)
    assert all(ARTIFACT_RE.fullmatch(n) is not None for n in names)
    assert not (tmp_path / "synthetic").exists()


@pytest.mark.parametrize("level", [0, 1, 9])
def test_png_compression_changes_the_files_but_not_the_pixels(tmp_path, synthetic_batch, level) -> None:
    """Every level keeps the names and the pixels; the default is level 6."""
    files = {}
    for name, config in {"default": {}, "six": {"png_compression": 6}, "level": {"png_compression": level}}.items():
        writer = ImagesOutputWriter(name="images", config={"samples_dir": str(tmp_path / name), **config})
        for output in _outputs(synthetic_batch):
            writer.add_payload("synthetic", output)
        writer.flush()
        files[name] = {p.name: p for p in (tmp_path / name).iterdir()}

    assert {n: p.read_bytes() for n, p in files["default"].items()} == {
        n: p.read_bytes() for n, p in files["six"].items()
    }
    assert files["level"].keys() == files["default"].keys()
    for name, path in files["level"].items():
        assert path.read_bytes() != files["default"][name].read_bytes()
        assert np.array_equal(np.asarray(Image.open(path)), np.asarray(Image.open(files["default"][name])))


def test_png_compression_reaches_the_writer() -> None:
    """The CLI hands ``outputs.png_compression`` to the images writer."""
    writer, _ = _build_writers(_job_config(png_compression=1), PluginLoadedRegistry.get_outputwriter_registry())
    assert writer is not None
    assert writer.png_compression == 1


@pytest.mark.parametrize("level", [-1, 10])
def test_png_compression_out_of_range_is_refused(level) -> None:
    """Only the levels 0 to 9 exist."""
    with pytest.raises(ValidationError, match="png_compression"):
        _job_config(png_compression=level)


def test_png_compression_is_refused_for_another_format() -> None:
    """A level the ``npy`` writer would ignore is an error, not a silent no-op."""
    with pytest.raises(ValidationError, match="only applies to payload_format 'images'"):
        _job_config(payload_format="npy", png_compression=1)
    assert _job_config(payload_format="npy").operations.outputs.png_compression == 6
