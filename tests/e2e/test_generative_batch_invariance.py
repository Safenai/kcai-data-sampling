"""Opt-in batch invariance: what the generative job keeps across batch sizes.

Over the real ``-lama`` pipeline, ``load_batch_size`` and ``flush_batch_size``
never change a byte of the ledger or of the payloads. ``transform_batch_size``
never changes the ledger, but a network may round differently on a batch than on
a single sample, so the payloads are compared to within a few grey levels.
"""

import itertools
from pathlib import Path

from kcai_data_sampling_job.cli import run
import numpy as np
from PIL import Image
import pytest

from tests.fixtures.data import REGION
from tests.utils.configs import build_config, build_loader

pytest.importorskip("kcai_data_sampling_lama.api.transformations.inpaint")

pytestmark = pytest.mark.lama

LOAD_SIZES = (4, 8)
FLUSH_SIZES = (1, 100)
BASELINE = (8, 1, 100)

#: Largest pixel gap accepted between two ``transform_batch_size``: rounding
#: moves a pixel by one level, a sample mixed with another by far more.
MAX_ROUNDING_GAP = 2


def _generative_config(
    root: Path,
    raw_bytes_data,
    *,
    load: int,
    transform: int,
    flush: int,
) -> dict:
    """A full generative job config over the raw sidecar with the given knobs.

    Args:
        root: Output root for this run.
        raw_bytes_data: The raw-bytes parquet fixture path.
        load: ``load_batch_size`` (loader chunk size).
        transform: ``transform_batch_size`` (samples per ``apply`` call).
        flush: ``flush_batch_size`` (writer buffer bound).

    Returns:
        The config dict.
    """
    return build_config(
        loaders=[build_loader(parquet_path=raw_bytes_data, load_batch_size=load)],
        output_root=root,
        transformations=[{"type": "inpaint", "tool_model": "lama", **REGION}],
        models={"lama": {"type": "lama_inpaint"}},
        transform_batch_size=transform,
        flush_batch_size=flush,
    )


def _run(root: Path, raw_bytes_data, *, load: int, transform: int, flush: int) -> tuple[bytes, dict[str, Path]]:
    """Run one job and return its ledger bytes and its payload files by name."""
    config = _generative_config(root, raw_bytes_data, load=load, transform=transform, flush=flush)
    assert run(config) == {"synthetic": 8}
    ledger = (root / "ledger" / "synthetic.parquet").read_bytes()
    return ledger, {p.name: p for p in (root / "synthetic").glob("*.png")}


def test_load_and_flush_sizes_do_not_change_ledger_or_payloads(raw_bytes_data, tmp_path) -> None:
    """One sample per call: the output is byte-identical at any load and flush size."""
    load, transform, flush = BASELINE
    ledger, payloads = _run(tmp_path / "_baseline", raw_bytes_data, load=load, transform=transform, flush=flush)
    expected = {name: path.read_bytes() for name, path in payloads.items()}

    for load, flush in itertools.product(LOAD_SIZES, FLUSH_SIZES):
        root = tmp_path / f"l{load}-f{flush}"
        other_ledger, others = _run(root, raw_bytes_data, load=load, transform=transform, flush=flush)
        assert other_ledger == ledger
        assert {name: path.read_bytes() for name, path in others.items()} == expected


@pytest.mark.parametrize("transform", [3, 8])
def test_transform_batch_size_keeps_the_ledger_and_the_images(raw_bytes_data, tmp_path, transform: int) -> None:
    """Several samples per call: same ledger, same images up to rounding."""
    load, single, flush = BASELINE
    ledger, payloads = _run(tmp_path / "single", raw_bytes_data, load=load, transform=single, flush=flush)
    other_ledger, others = _run(tmp_path / "batch", raw_bytes_data, load=load, transform=transform, flush=flush)

    assert other_ledger == ledger
    assert others.keys() == payloads.keys()
    for name, path in payloads.items():
        gap = np.abs(np.asarray(Image.open(path), dtype=int) - np.asarray(Image.open(others[name]), dtype=int))
        assert gap.max() <= MAX_ROUNDING_GAP
