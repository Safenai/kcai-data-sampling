"""The properties every time-series transformation declares.

Every algorithm registered by the package subclasses
``TimeSeriesTransformation``, so it is validated against
``TimeSeriesProperties``; the declared values are pinned here, one table for
the whole package.
"""

from kcai_data_sampling_core.utils.registry import get_transformations_registry
from kcai_data_sampling_timeseries.api.transformation import TimeSeriesTransformation
import numpy as np
import pytest

#: Declared properties per algorithm. Only ``level_shift`` (a constant offset)
#: is window-consistent: every other algorithm counts time, or draws its
#: randomness, from each window's start.
EXPECTED = {
    "low_pass": {"window_consistent": False, "domain": "frequency"},
    "add_sinusoid": {"window_consistent": False, "domain": "time"},
    "drift": {"window_consistent": False, "domain": "time"},
    "level_shift": {"window_consistent": True, "domain": "time"},
    "jitter": {"window_consistent": False, "domain": "time"},
    "colored_noise": {"window_consistent": False, "domain": "frequency"},
    "ou_noise": {"window_consistent": False, "domain": "time"},
    "garch_noise": {"window_consistent": False, "domain": "time"},
    "impulse_noise": {"window_consistent": False, "domain": "time"},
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
    """Each algorithm declares the pinned window consistency and domain."""
    assert _package_algorithms()[name].declared_properties() == EXPECTED[name]


def test_an_algorithm_without_properties_is_refused() -> None:
    """Both properties are required: a subclass that declares nothing fails."""

    class Undeclared(TimeSeriesTransformation):
        algorithm = "undeclared"

    with pytest.raises(ValueError, match="undeclared: invalid properties"):
        Undeclared.declared_properties()


#: Parameters to build each window-consistent algorithm, for the check below.
CONSISTENT_PARAMS = {"level_shift": {"offset": -0.7}}


def test_every_window_consistent_algorithm_has_parameters_for_the_check() -> None:
    """A new window-consistent declaration cannot skip the behaviour check."""
    declared = {name for name, props in EXPECTED.items() if props["window_consistent"]}
    assert declared == set(CONSISTENT_PARAMS)


@pytest.mark.parametrize("name", sorted(CONSISTENT_PARAMS))
def test_window_consistent_declaration_holds(name: str) -> None:
    """A window transformed alone equals the same steps of the transformed series."""
    algorithm = _package_algorithms()[name](CONSISTENT_PARAMS[name])
    series = np.random.default_rng(0).normal(size=(1, 64, 2))
    whole = algorithm.apply(series)
    for start, end in [(0, 16), (10, 42), (48, 64)]:
        assert np.allclose(algorithm.apply(series[:, start:end]), whole[:, start:end])
