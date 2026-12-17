"""Unit tests for ``Downscale`` (compression family): the interpolation pair."""

import numpy as np
import pyarrow as pa
import pytest

pytest.importorskip("kcai_data_sampling_albumentation")

pytestmark = pytest.mark.albumentation

import cv2  # noqa: E402
from kcai_data_sampling_albumentation.api.transformations import Downscale  # noqa: E402
from kcai_data_sampling_albumentation.configs import DownscaleTransformationConfig  # noqa: E402
from kcai_data_sampling_core.api.selection import Batch  # noqa: E402

VALUE_RANGE = (0, 255)


def _frames(rows: int = 3, size: int = 16, channels: int = 3, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, size=(rows, size, size, channels), dtype=np.uint8)


def _batch(frames: np.ndarray) -> Batch:
    row_ids = [f"r{i}" for i in range(len(frames))]
    return Batch(name="albumentation", dataset="unit", ids=row_ids, columns=pa.table({"tag": row_ids}), data=frames)


def _run(transform: Downscale, batch: Batch) -> np.ndarray:
    return np.stack([output.x for output in transform.transform(batch, value_range=VALUE_RANGE)])


def _direct(frames: np.ndarray, scale: float, down: int, up: int) -> np.ndarray:
    height, width = frames.shape[1], frames.shape[2]
    rows = []
    for frame in frames:
        small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=down)
        rows.append(cv2.resize(small, (width, height), interpolation=up))
    return np.stack(rows)


def test_downscale_defaults_to_nearest_both_ways() -> None:
    transform = Downscale({"seed": 3})

    assert transform.params["downscale_interpolation"] == "nearest"
    assert transform.params["upscale_interpolation"] == "nearest"
    assert transform._transform.interpolation_pair == {"downscale": cv2.INTER_NEAREST, "upscale": cv2.INTER_NEAREST}


@pytest.mark.parametrize(
    ("down", "up", "down_code", "up_code"),
    [
        ("nearest", "nearest", cv2.INTER_NEAREST, cv2.INTER_NEAREST),
        ("area", "nearest", cv2.INTER_AREA, cv2.INTER_NEAREST),
        ("bilinear", "bicubic", cv2.INTER_LINEAR, cv2.INTER_CUBIC),
        ("area", "nearest_exact", cv2.INTER_AREA, cv2.INTER_NEAREST_EXACT),
    ],
)
def test_downscale_interpolation_pair_matches_cv2(down: str, up: str, down_code: int, up_code: int) -> None:
    frames = _frames()
    transform = Downscale(
        {
            "seed": 3,
            "scale_range": [0.5, 0.5],
            "downscale_interpolation": down,
            "upscale_interpolation": up,
        }
    )

    assert transform._transform.interpolation_pair == {"downscale": down_code, "upscale": up_code}
    np.testing.assert_array_equal(_run(transform, _batch(frames)), _direct(frames, 0.5, down_code, up_code))


def test_downscale_area_differs_from_nearest() -> None:
    frames = _frames()
    area = Downscale({"seed": 3, "scale_range": [0.5, 0.5], "downscale_interpolation": "area"})
    nearest = Downscale({"seed": 3, "scale_range": [0.5, 0.5]})

    assert not np.array_equal(_run(area, _batch(frames)), _run(nearest, _batch(frames)))


def test_downscale_unknown_interpolation_rejected() -> None:
    with pytest.raises(ValueError, match=r"downscale_interpolation"):
        DownscaleTransformationConfig.model_validate({"type": "downscale", "seed": 3, "downscale_interpolation": "box"})
