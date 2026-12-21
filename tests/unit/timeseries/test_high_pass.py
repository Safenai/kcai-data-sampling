"""Semantics of the ``high_pass`` transformation.

The synthetic windows are a constant offset, a low and a high sinusoid, each
sinusoid on an exact FFT bin: a cutoff between the two must return the high
part alone, a cutoff below both must return everything but the offset, and
``high_pass`` must be the exact complement of ``low_pass`` at the same cutoff.
The window space (shape, dtype) never changes. The class comes from
``kcai_data_sampling_timeseries.api.transformations``.
"""

from kcai_data_sampling_timeseries.api.selection import TimeSeriesBatch
from kcai_data_sampling_timeseries.api.transformations.high_pass import HighPass
from kcai_data_sampling_timeseries.transformations.high_pass import high_pass
from kcai_data_sampling_timeseries.transformations.low_pass import low_pass
import numpy as np
from pydantic import ValidationError
import pytest
from tests.fixtures.series import HIGH_FREQUENCY, LOW_FREQUENCY, make_windows


def _out_of(batch: TimeSeriesBatch, cutoff: float) -> np.ndarray:
    """Transform one batch with ``HighPass`` and return the stacked outputs."""
    outputs = HighPass({"cutoff": cutoff}).transform(batch, batch.value_range)
    return np.stack([o.x for o in outputs])


def test_cutoff_between_the_components_keeps_the_high_one(
    synthetic_series_batch: TimeSeriesBatch, test_seed: int
) -> None:
    """A cutoff between 0.05 and 0.3 returns the high sinusoid alone."""
    windows, low_part = make_windows(test_seed)
    cutoff = (LOW_FREQUENCY + HIGH_FREQUENCY) / 2
    assert np.allclose(_out_of(synthetic_series_batch, cutoff), windows - low_part)


def test_cutoff_below_both_components_removes_only_the_mean(synthetic_series_batch: TimeSeriesBatch) -> None:
    """Below the low sinusoid, only the constant offset (frequency 0) is removed."""
    filtered = _out_of(synthetic_series_batch, LOW_FREQUENCY / 2)
    means = synthetic_series_batch.data.mean(axis=1, keepdims=True)
    assert np.allclose(filtered, synthetic_series_batch.data - means)


@pytest.mark.parametrize("cutoff", [0.01, LOW_FREQUENCY, 0.2, HIGH_FREQUENCY, 0.49])
@pytest.mark.parametrize("width", [200, 63])
def test_high_pass_is_the_complement_of_low_pass(cutoff: float, width: int) -> None:
    """At the same cutoff, the two filters add up to the input, even on a bin and for odd widths."""
    xs = np.random.default_rng(0).normal(size=(3, width, 2))
    assert np.allclose(low_pass(xs, cutoff) + high_pass(xs, cutoff), xs)


def test_every_output_window_is_centred_on_zero() -> None:
    """Frequency 0 is always removed: each window and channel has a zero mean."""
    xs = 40.0 + np.random.default_rng(0).normal(size=(4, 168, 2))
    assert np.allclose(high_pass(xs, 0.1).mean(axis=1), 0.0)


def test_shape_and_dtype_are_kept() -> None:
    """A float32 window stack comes back float32, same shape."""
    xs = np.random.default_rng(0).normal(size=(3, 64, 2)).astype(np.float32)
    out = high_pass(xs, 0.1)
    assert out.shape == xs.shape
    assert out.dtype == np.float32


def test_integer_windows_are_refused() -> None:
    """Integer input would be truncated on the way back: it is refused."""
    with pytest.raises(ValueError, match="floating-point"):
        high_pass(np.zeros((1, 8, 1), dtype=np.int16), 0.1)


def test_non_window_shape_is_refused() -> None:
    """Anything but ``(B, W, C)`` is refused before the FFT."""
    with pytest.raises(ValueError, match=r"\(B, W, C\)"):
        high_pass(np.zeros((8, 1)), 0.1)


def test_declaration() -> None:
    """Deterministic, procedural, unary, not reversible, params complete."""
    assert HighPass({"cutoff": 0.1}).describe() == {
        "algorithm": "high_pass",
        "family": "procedural",
        "arity": "unary",
        "reversible": False,
        "properties": {"window_consistent": False},
        "params": {"cutoff": 0.1},
        "seed": None,
        "tool_model": None,
        "target_model": None,
    }


@pytest.mark.parametrize("cutoff", [0, -0.1, 0.5, 0.6])
def test_cutoff_outside_zero_nyquist_is_refused(cutoff: float) -> None:
    """``cutoff`` must stay in ``(0, 0.5)``: at Nyquist every frequency would be removed."""
    with pytest.raises(ValidationError, match="cutoff"):
        HighPass({"cutoff": cutoff})


def test_sweep_reaching_nyquist_is_refused() -> None:
    """A sweep interval reaching Nyquist is refused at config load."""
    with pytest.raises(ValidationError, match="cutoff"):
        HighPass.Config.model_validate({"cutoff": {"range": [0.1, 0.5], "samples": 3}})


def test_high_pass_is_independent_of_the_batch_split(synthetic_series_batch: TimeSeriesBatch) -> None:
    """Window by window gives the same values as the whole batch."""
    whole = _out_of(synthetic_series_batch, 0.1)
    for i in range(len(synthetic_series_batch)):
        assert np.array_equal(_out_of(synthetic_series_batch.row(i), 0.1)[0], whole[i])
