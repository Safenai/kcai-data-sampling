"""Images of different sizes in one job: grouped by size, never resized.

A transformation gets a stack, so a batch only holds images of one size. The
outputs, their ids and the order of the ledger do not depend on the grouping.
"""

from pathlib import Path

from kcai_data_sampling_images.api.transformations.horizontal_flip import HorizontalFlip
from kcai_data_sampling_job.cli import run
import numpy as np
from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from tests.utils.configs import build_config, build_loader

#: (height, width) of each image: two sizes that alternate, and one alone.
SIZES = [(6, 8), (8, 6), (6, 8), (8, 6), (5, 5), (6, 8)]


def _config(tmp_path: Path, transform_batch_size: int, sizes: list[tuple[int, int]] = SIZES, **options) -> dict:
    """A flip and a crop of ``sizes`` images, image i filled with noise of seed i."""
    paths = []
    for i, size in enumerate(sizes):
        pixels = np.random.default_rng(i).integers(0, 256, (*size, 3), np.uint8)
        paths.append(str(tmp_path / f"{i}.png"))
        Image.fromarray(pixels).save(paths[-1])
    data = tmp_path / "images.parquet"
    pq.write_table(pa.table({"id": [str(i) for i in range(len(sizes))], "img": paths}), data)
    return build_config(
        loaders=[build_loader(parquet_path=data, load_batch_size=None, decode=None)],
        output_root=tmp_path / f"out{transform_batch_size}",
        transform_batch_size=transform_batch_size,
        **options,
    )


@pytest.mark.parametrize(
    ("sizes", "batches"),
    [(SIZES, [3, 2, 1]), ([(6, 8)] * 6, [4, 2])],
    ids=["mixed", "one size"],
)
def test_a_batch_holds_images_of_one_size(tmp_path: Path, monkeypatch, sizes: list, batches: list[int]) -> None:
    """Images of one size go together, even when they do not follow each other."""
    seen = []
    original = HorizontalFlip.apply

    def spy(self, xs: np.ndarray, rngs=None) -> np.ndarray:
        seen.append(len(xs))
        return original(self, xs, rngs)

    monkeypatch.setattr(HorizontalFlip, "apply", spy)
    run(_config(tmp_path, 4, sizes, transformations=[{"type": "horizontal_flip"}]))
    assert seen == batches


def test_the_batch_size_changes_nothing_in_the_output(tmp_path: Path) -> None:
    """Same files and same ledger, in the order of the images; each output keeps its image's size."""
    found = []
    for size in (1, 2, 4):
        assert run(_config(tmp_path, size)) == {"synthetic": 2 * len(SIZES)}
        root = tmp_path / f"out{size}"
        found.append({str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()})
    assert found[0] == found[1] == found[2]

    rows = pq.read_table(tmp_path / "out4" / "ledger" / "synthetic.parquet").to_pylist()
    assert [r["parent_id"] for r in rows] == [str(i) for i in range(len(SIZES)) for _ in range(2)]
    for row in rows:
        height, width = SIZES[int(row["parent_id"])]
        with Image.open(tmp_path / "out4" / "synthetic" / row["artifact"]) as image:
            assert image.size == (width, height)


def test_an_image_too_small_for_the_crop_is_skipped_alone(tmp_path: Path) -> None:
    """A region that leaves one image fails that one, not its batch."""
    crop = {"type": "crop_resize", "fraction": 0.5, "left": 4}
    config = _config(tmp_path, 4, transformations=[crop])
    config["errors"] = {"images": {"on_transform_error": "silent_fail"}, "max_failure_rate": 0.5}
    assert run(config) == {"synthetic": 3}
    rows = pq.read_table(tmp_path / "out4" / "ledger" / "synthetic.parquet").to_pylist()
    assert [r["parent_id"] for r in rows] == ["0", "2", "5"]
