"""Semantics of the two faults with a position: ``hold`` and ``dropout``.

Only the steps ``start .. start + length`` change; the window space (shape,
dtype) never does. A fault that does not fit in the window is refused, since
its position and length are its label.
"""

from collections.abc import Callable
from typing import Any

from kcai_data_sampling_core.models.sweep import expand_sweeps
from kcai_data_sampling_timeseries.api.selection import TimeSeriesBatch
from kcai_data_sampling_timeseries.api.transformations.dropout import Dropout
from kcai_data_sampling_timeseries.api.transformations.hold import Hold
from kcai_data_sampling_timeseries.configs import HoldTransformationConfig
from kcai_data_sampling_timeseries.transformations.dropout import dropout
from kcai_data_sampling_timeseries.transformations.hold import hold
import numpy as np
from pydantic import ValidationError
import pytest

BOTH = pytest.mark.parametrize("fault", [hold, dropout])
BOTH_CLASSES = pytest.mark.parametrize("cls", [Hold, Dropout])


def _out_of(cls: type, batch: TimeSeriesBatch, **params: Any) -> np.ndarray:
    """Transform one batch with ``cls`` and return the stacked outputs."""
    return np.stack([o.x for o in cls(params).transform(batch, batch.value_range)])


def test_hold_repeats_the_step_before_the_fault(synthetic_series_batch: TimeSeriesBatch) -> None:
    """The frozen steps hold the value of step ``start - 1``; the others do not change."""
    xs = synthetic_series_batch.data
    out = _out_of(Hold, synthetic_series_batch, start=50, length=20)
    assert np.array_equal(out[:, 50:70], np.repeat(xs[:, 49:50], 20, axis=1))
    assert np.array_equal(out[:, :50], xs[:, :50])
    assert np.array_equal(out[:, 70:], xs[:, 70:])


def test_dropout_writes_the_value(synthetic_series_batch: TimeSeriesBatch) -> None:
    """The lost steps hold ``value``; the others do not change."""
    xs = synthetic_series_batch.data
    out = _out_of(Dropout, synthetic_series_batch, start=0, length=20, value=-1.0)
    assert (out[:, :20] == -1.0).all()
    assert np.array_equal(out[:, 20:], xs[:, 20:])


def test_dropout_writes_zero_by_default(synthetic_series_batch: TimeSeriesBatch) -> None:
    """Without ``value``, a lost step is 0."""
    assert (_out_of(Dropout, synthetic_series_batch, start=-5)[:, -5:] == 0).all()


@BOTH
def test_a_negative_start_counts_from_the_end(fault: Callable[..., np.ndarray]) -> None:
    """``start=-4`` is ``start=W - 4``; without a length the fault goes to the end."""
    xs = np.random.default_rng(0).normal(size=(2, 16, 3))
    assert np.array_equal(fault(xs, start=-4), fault(xs, start=12, length=4))


@BOTH
def test_the_input_is_not_changed(fault: Callable[..., np.ndarray]) -> None:
    """The fault is written on a copy."""
    xs = np.random.default_rng(0).normal(size=(2, 16, 3))
    before = xs.copy()
    fault(xs, start=4, length=4)
    assert np.array_equal(xs, before)


@BOTH
def test_shape_and_dtype_are_kept(fault: Callable[..., np.ndarray]) -> None:
    """A float32 window stack comes back float32, same shape."""
    xs = np.ones((2, 16, 3), dtype=np.float32)
    out = fault(xs, start=4)
    assert out.shape == xs.shape
    assert out.dtype == np.float32


@BOTH
@pytest.mark.parametrize(("start", "length"), [(16, 1), (-17, 1), (12, 5), (-4, 5), (16, None), (4, 0)])
def test_a_fault_that_leaves_the_window_is_refused(
    fault: Callable[..., np.ndarray], start: int, length: int | None
) -> None:
    """The recorded position and length are the label: the fault is not cut to fit."""
    with pytest.raises(ValueError, match="do not fit in a window of 16 steps"):
        fault(np.zeros((1, 16, 1)), start=start, length=length)


def test_hold_refuses_the_first_step() -> None:
    """There is no earlier value to repeat at step 0."""
    with pytest.raises(ValueError, match="no earlier value"):
        hold(np.zeros((1, 16, 1)), start=0, length=2)


@BOTH
def test_integer_windows_are_refused(fault: Callable[..., np.ndarray]) -> None:
    """Integer input is refused rather than truncated."""
    with pytest.raises(ValueError, match="floating-point"):
        fault(np.zeros((1, 8, 1), dtype=np.int32), start=4)


@pytest.mark.parametrize(
    ("cls", "params"),
    [(Hold, {"start": 3, "length": 2}), (Dropout, {"start": 3, "length": 2, "value": 0.0})],
)
def test_declaration(cls: type, params: dict[str, Any]) -> None:
    """Deterministic, procedural, not reversible, not window-consistent."""
    assert cls({"start": 3, "length": 2}).describe() == {
        "algorithm": cls.algorithm,
        "family": "procedural",
        "arity": "unary",
        "reversible": False,
        "properties": {"window_consistent": False},
        "params": params,
        "seed": None,
        "tool_model": None,
        "target_model": None,
    }


@BOTH_CLASSES
def test_missing_start_is_refused(cls: type) -> None:
    """``start`` has no default: omitting it is a config error."""
    with pytest.raises(ValidationError, match="start"):
        cls({"length": 2})


@BOTH_CLASSES
def test_an_empty_length_is_refused(cls: type) -> None:
    """A fault has at least one step."""
    with pytest.raises(ValidationError, match="length"):
        cls({"start": 2, "length": 0})


def test_a_swept_length_gives_whole_steps() -> None:
    """A sweep of ``length`` gives integers."""
    sweep = {"range": [6, 24], "samples": 4, "mode": "even"}
    config = HoldTransformationConfig.model_validate({"name": "stuck", "start": -24, "length": sweep})
    lengths = [variant.length for variant in expand_sweeps(config)]
    assert lengths == [6, 12, 18, 24]
    assert all(isinstance(length, int) for length in lengths)
