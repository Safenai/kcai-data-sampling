"""The properties every time-series transformation declares.

Every algorithm registered by the package subclasses
``TimeSeriesTransformation``, so it is validated against
``TimeSeriesProperties``; the declared values are pinned here, one table for
the whole package.
"""

from kcai_data_sampling_core.utils.registry import get_transformations_registry
from kcai_data_sampling_timeseries.api.selection import TimeSeriesBatch
from kcai_data_sampling_timeseries.api.transformation import TimeSeriesTransformation
import numpy as np
import pyarrow as pa
import pytest

#: Class-level properties per algorithm (the default parameters). Only
#: ``level_shift`` (a constant offset) is window-consistent by default: every
#: other algorithm counts time, or draws its randomness, from each window's
#: start. ``drift``, ``add_sinusoid``, ``jitter`` and ``impulse_noise`` become
#: window-consistent with ``clock: series`` (checked below).
EXPECTED = {
    "low_pass": {"window_consistent": False},
    "high_pass": {"window_consistent": False},
    "add_sinusoid": {"window_consistent": False},
    "drift": {"window_consistent": False},
    "level_shift": {"window_consistent": True},
    "hold": {"window_consistent": False},
    "dropout": {"window_consistent": False},
    "jitter": {"window_consistent": False},
    "colored_noise": {"window_consistent": False},
    "ou_noise": {"window_consistent": False},
    "garch_noise": {"window_consistent": False},
    "impulse_noise": {"window_consistent": False},
}


def _package_algorithms() -> dict[str, type]:
    """The registered algorithms that come from the time-series package."""
    return {
        name: cls
        for name, cls in get_transformations_registry().items()
        if cls.__module__.startswith("kcai_data_sampling_timeseries.")
    }


def test_every_package_algorithm_is_a_time_series_transformation() -> None:
    """No algorithm of the package escapes the properties schema."""
    algorithms = _package_algorithms()
    assert set(algorithms) == set(EXPECTED)
    assert all(issubclass(cls, TimeSeriesTransformation) for cls in algorithms.values())


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_declared_properties(name: str) -> None:
    """Each algorithm declares the pinned window consistency."""
    assert _package_algorithms()[name].declared_properties() == EXPECTED[name]


def test_an_algorithm_without_properties_is_refused() -> None:
    """Both properties are required: a subclass that declares nothing fails."""

    class Undeclared(TimeSeriesTransformation):
        algorithm = "undeclared"

    with pytest.raises(ValueError, match="undeclared: invalid properties"):
        Undeclared.declared_properties()


#: Every configuration that declares itself window-consistent, with the
#: parameters to build it for the behaviour check below.
CONSISTENT_CASES = [
    ("level_shift", {"offset": -0.7}),
    ("drift", {"slope": 0.3, "clock": "series"}),
    ("add_sinusoid", {"frequency": 0.07, "amplitude": 2.0, "phase": 0.4, "clock": "series"}),
    ("jitter", {"sigma": 0.5, "clock": "series"}),
    ("impulse_noise", {"rate": 0.2, "amplitude": 3.0, "clock": "series"}),
    ("impulse_noise", {"rate": 0.2, "amplitude": 0.5, "mode": "multiplicative", "clock": "series"}),
]

#: Step 0 of the series on the shared clock, for the behaviour check.
T0_SERIES = 100


def _windows(data: np.ndarray, start: int) -> TimeSeriesBatch:
    """One window of a series starting at ``T0_SERIES``, with its key columns."""
    return TimeSeriesBatch(
        name="check",
        dataset="unit",
        ids=[f"w{start}"],
        columns=pa.table({"series_id": ["s"], "t0_series": [T0_SERIES], "start_window": [start]}),
        data=data,
    )


def _candidate_parameters(cls: type) -> list[dict]:
    """The parameter sets that can change an algorithm's properties: the defaults, and each clock."""
    candidates: list[dict] = [{}]
    if "clock" in cls.Config.model_fields:
        candidates.append({"clock": "series"})
    return candidates


def test_every_window_consistent_configuration_has_a_behaviour_check() -> None:
    """A configuration declared window-consistent cannot skip the check below."""
    declared = {
        (name, params.get("clock", "window"))
        for name, cls in _package_algorithms().items()
        for params in _candidate_parameters(cls)
        if cls.properties_for(params)["window_consistent"]
    }
    checked = {(name, params.get("clock", "window")) for name, params in CONSISTENT_CASES}
    assert declared == checked


@pytest.mark.parametrize(("name", "params"), CONSISTENT_CASES, ids=[name for name, _ in CONSISTENT_CASES])
def test_window_consistent_declaration_holds(name: str, params: dict) -> None:
    """A window transformed alone equals the same steps of the transformed series.

    Both go through ``apply_batch`` with the key columns the loader emits
    (``series_id``, ``start_window``, ``t0_series``), on a series that does
    not start at the clock's origin. The window ids differ, so a stochastic
    algorithm passes only if its draw does not depend on them.
    """
    algorithm = _package_algorithms()[name]({**params, "seed": 0})
    assert algorithm.describe()["properties"]["window_consistent"] is True
    series = np.random.default_rng(0).normal(size=(1, 64, 2))
    whole = algorithm.apply_batch(_windows(series, start=0))
    for start, end in [(0, 16), (10, 42), (48, 64)]:
        window = algorithm.apply_batch(_windows(series[:, start:end], start=start))
        assert np.allclose(window, whole[:, start:end])


@pytest.mark.parametrize("name", ["drift", "add_sinusoid", "jitter", "impulse_noise"])
def test_the_clock_decides_window_consistency(name: str) -> None:
    """Window-consistent on the series clock only; the default clock is the window's."""
    cls = _package_algorithms()[name]
    assert cls.properties_for({"clock": "window"})["window_consistent"] is False
    assert cls.properties_for({"clock": "series"})["window_consistent"] is True
