"""``jitter`` and ``impulse_noise`` with ``clock: series``: noise drawn by position.

The numbers of a step are read at a position of a counter-based generator,
keyed by the seed, the series, the channel and the parameters. Checked: that a
step's draw does not depend on the window that contains it (also before the
clock's origin), that a channel's noise does not depend on the other channels
selected, that series, channels, seeds and parameters each get their own noise, that the
noise keeps its distribution (``N(0, sigma²)``; spikes at ``rate``, signs
balanced), that the default ``clock: window`` is unchanged, and that a draw on
the series clock needs each window's key. The overlap check on every
window-consistent configuration is in ``test_properties.py``.
"""

from kcai_data_sampling_core.models.requirements import RequirementsConfig
from kcai_data_sampling_timeseries.api.selection import TimeSeriesBatch
from kcai_data_sampling_timeseries.api.transformations import ImpulseNoise, Jitter
from kcai_data_sampling_timeseries.transformations import impulse_noise, jitter
from kcai_data_sampling_timeseries.transformations._positional import positional_uniforms
import numpy as np
import pyarrow as pa
import pytest

KEY = 2**100 + 12345


def _batch(
    data: np.ndarray, series: list[str], starts: list[int], t0: int = 0, channels: list[int] | None = None
) -> TimeSeriesBatch:
    """Windows with the key columns the loader writes; the ids are unique per window."""
    columns = {"series_id": series, "t0_series": [t0] * len(series), "start_window": starts}
    if channels is not None:
        columns["source_channels"] = [channels] * len(series)
    return TimeSeriesBatch(
        name="clock",
        dataset="unit",
        ids=[f"{s}@{start}" for s, start in zip(series, starts, strict=True)],
        columns=pa.table(columns),
        data=data,
    )


# --- the positional draw


@pytest.mark.parametrize("origin", [0, 10, -5, 2**70])
def test_a_step_draw_does_not_depend_on_the_window(origin: int) -> None:
    """A window starting at ``origin + 7`` reads the same numbers as the longer one, from step 7."""
    keys = [[KEY, KEY + 1, KEY + 2]]
    whole = positional_uniforms(keys, np.array([origin]), width=40, channels=3, draws=2)
    part = positional_uniforms(keys, np.array([origin + 7]), width=20, channels=3, draws=2)
    assert np.array_equal(part[0], whole[0, 7:27])


def test_uniforms_are_in_the_unit_interval_and_differ_by_key() -> None:
    """``[0, 1)``, roughly uniform, and another key reads another stream."""
    u = positional_uniforms([[KEY], [KEY + 1]], np.array([0, 0]), width=5000, channels=1, draws=1)
    assert u.min() >= 0.0
    assert u.max() < 1.0
    assert abs(u[0].mean() - 0.5) < 0.02
    assert not np.array_equal(u[0], u[1])


@pytest.mark.parametrize(
    "origins",
    [[-5, 3, 11, 19], [0, 20, 40, 60], [40, 0, 40, 7], [0, 1000, 5, 10**12]],
    ids=["overlapping", "adjacent", "unordered", "far apart"],
)
def test_windows_read_together_equal_windows_read_alone(origins: list[int]) -> None:
    """Sharing a read between the windows of a batch never changes a value, whatever their positions."""
    keys = [[KEY, KEY + 1], [KEY, KEY + 1], [KEY + 2, KEY + 1], [KEY, KEY + 1]]
    together = positional_uniforms(keys, np.array(origins), width=20, channels=2, draws=2)
    for b, (window, origin) in enumerate(zip(keys, origins, strict=True)):
        alone = positional_uniforms([window], np.array([origin]), width=20, channels=2, draws=2)
        assert np.array_equal(together[b], alone[0])


def test_one_key_per_window_is_required() -> None:
    with pytest.raises(ValueError, match="one key per window"):
        positional_uniforms([[KEY]], np.array([0, 1]), width=4, channels=1, draws=1)


def test_one_key_per_channel_is_required() -> None:
    with pytest.raises(ValueError, match="one key per channel"):
        positional_uniforms([[KEY]], np.array([0]), width=4, channels=2, draws=1)


# --- jitter and impulse_noise on the series clock


@pytest.mark.parametrize(
    ("cls", "params"),
    [(Jitter, {"sigma": 0.5}), (ImpulseNoise, {"rate": 0.3, "amplitude": 2.0})],
    ids=["jitter", "impulse_noise"],
)
def test_overlapping_windows_agree_and_series_differ(cls: type, params: dict) -> None:
    """Two windows of one series, in separate batches, share their overlap; another series does not."""
    algorithm = cls({**params, "clock": "series", "seed": 0})
    zeros = np.zeros((1, 50, 2))
    a = algorithm.apply_batch(_batch(zeros, ["ETTh1"], [100]))
    b = algorithm.apply_batch(_batch(zeros, ["ETTh1"], [120]))
    other = algorithm.apply_batch(_batch(zeros, ["ETTh2"], [100]))
    assert np.array_equal(a[0, 20:], b[0, :30])
    assert not np.array_equal(a, other)


@pytest.mark.parametrize(
    ("cls", "params"),
    [(Jitter, {"sigma": 0.5}), (ImpulseNoise, {"rate": 0.3, "amplitude": 2.0})],
    ids=["jitter", "impulse_noise"],
)
def test_the_noise_of_a_channel_does_not_depend_on_the_selection(cls: type, params: dict) -> None:
    """A channel gets the same noise alone, reordered or among all; two channels get different noise."""
    algorithm = cls({**params, "clock": "series", "seed": 0})

    def noise(channels: list[int] | None, width: int) -> np.ndarray:
        return algorithm.apply_batch(_batch(np.zeros((1, 50, width)), ["ETTh1"], [100], channels=channels))[0]

    every = noise(None, 7)
    assert np.array_equal(noise([6], 1)[:, 0], every[:, 6])
    assert np.array_equal(noise([6, 2], 2), every[:, [6, 2]])
    assert not np.array_equal(noise([5], 1), noise([6], 1))


def test_the_source_channels_column_must_match_the_windows() -> None:
    """A ``source_channels`` column that lists another number of channels is refused."""
    algorithm = Jitter({"sigma": 0.5, "clock": "series", "seed": 0})
    with pytest.raises(ValueError, match="must list the 2 channels"):
        algorithm.apply_batch(_batch(np.zeros((1, 8, 2)), ["a"], [0], channels=[3]))


@pytest.mark.parametrize("change", [{"seed": 1}, {"sigma": 0.6}])
def test_the_seed_and_the_parameters_decide_the_draw(change: dict) -> None:
    """Another seed, or another swept value, gives another noise (not a rescaled one)."""
    zeros = np.zeros((1, 200, 1))
    batch = _batch(zeros, ["ETTh1"], [0])
    base = {"sigma": 0.5, "clock": "series", "seed": 0}
    first = Jitter(base).apply_batch(batch)
    second = Jitter({**base, **change}).apply_batch(batch)
    assert abs(np.corrcoef(first.ravel(), second.ravel())[0, 1]) < 0.3


def test_jitter_on_the_clock_is_normal_with_sigma() -> None:
    """Mean 0, deviation ``sigma``, no correlation between consecutive steps."""
    out = Jitter({"sigma": 0.5, "clock": "series", "seed": 0}).apply_batch(
        _batch(np.zeros((4, 5000, 2)), list("abcd"), [0] * 4)
    )
    assert abs(out.mean()) < 0.01
    assert abs(out.std() - 0.5) < 0.01
    flat = out[0, :, 0]
    assert abs(np.corrcoef(flat[:-1], flat[1:])[0, 1]) < 0.05


def test_impulse_noise_on_the_clock_hits_at_the_rate_with_balanced_signs() -> None:
    """About ``rate`` of the steps are hit, by ``±amplitude``, half each way."""
    out = ImpulseNoise({"rate": 0.05, "amplitude": 2.0, "clock": "series", "seed": 0}).apply_batch(
        _batch(np.zeros((4, 5000, 2)), list("abcd"), [0] * 4)
    )
    hits = out[out != 0]
    assert abs(hits.size / out.size - 0.05) < 0.005
    assert set(np.unique(hits)) == {-2.0, 2.0}
    assert abs((hits > 0).mean() - 0.5) < 0.05


def test_multiplicative_spikes_scale_with_the_signal() -> None:
    """``x * (1 + n)``: a hit step of value 10 becomes 10 ± 10 * amplitude."""
    out = ImpulseNoise(
        {"rate": 0.5, "amplitude": 0.2, "mode": "multiplicative", "clock": "series", "seed": 0}
    ).apply_batch(_batch(np.full((1, 400, 1), 10.0), ["a"], [0]))
    assert set(np.unique(np.round(out, 9))) == {8.0, 10.0, 12.0}


@pytest.mark.parametrize(
    ("cls", "fn", "params"),
    [
        (Jitter, jitter, {"sigma": 0.5}),
        (ImpulseNoise, impulse_noise, {"rate": 0.3, "amplitude": 2.0, "mode": "additive"}),
    ],
    ids=["jitter", "impulse_noise"],
)
def test_the_window_clock_is_unchanged(cls: type, fn: object, params: dict) -> None:
    """``clock: window`` (the default) still draws from each window's own generator."""
    algorithm = cls({**params, "seed": 0})
    batch = _batch(np.zeros((2, 30, 1)), ["a", "a"], [0, 10])
    expected = fn(batch.data, **params, rngs=algorithm.rngs(batch.ids))  # type: ignore[operator]
    assert np.array_equal(algorithm.apply_batch(batch), expected)


@pytest.mark.parametrize(
    ("cls", "params"),
    [(Jitter, {"sigma": 0.5}), (ImpulseNoise, {"rate": 0.3, "amplitude": 2.0})],
    ids=["jitter", "impulse_noise"],
)
def test_the_series_clock_needs_the_window_key(cls: type, params: dict) -> None:
    """Bare windows, or windows without ``series_id``, cannot be drawn on the series clock."""
    algorithm = cls({**params, "clock": "series", "seed": 0})
    with pytest.raises(ValueError, match="needs each window's key"):
        algorithm.apply(np.zeros((1, 8, 1)), algorithm.rngs(["w"]))
    batch = TimeSeriesBatch(
        name="clock", dataset="unit", ids=["w"], columns=pa.table({"start_window": [0]}), data=np.zeros((1, 8, 1))
    )
    with pytest.raises(ValueError, match="needs each window's series_id"):
        algorithm.apply_batch(batch)


@pytest.mark.parametrize(
    ("cls", "params"),
    [(Jitter, {"sigma": 0.5}), (ImpulseNoise, {"rate": 0.3, "amplitude": 2.0})],
    ids=["jitter", "impulse_noise"],
)
def test_a_continuity_requirement_suggests_the_series_clock(cls: type, params: dict) -> None:
    """The refusal of ``operations.requires`` names the parameter change that meets it."""
    requirements = RequirementsConfig.model_validate({"properties": {"window_consistent": True}})
    (line,) = requirements.unmet([("noise", cls, params)])
    assert line.endswith("to meet it, set clock: 'series'")
