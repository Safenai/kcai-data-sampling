"""The base every time-series transformation shares, and the properties it declares.

The core mechanism (``Transformation.Properties`` / ``properties``) carries no
vocabulary; this module is the time-series one. Every algorithm of the package
subclasses :class:`TimeSeriesTransformation`, so the registry refuses one that
does not declare these properties.

The base also gives an algorithm each window's position on the **series
clock**: ``t0_series + start_window``, the step of the window's first step
counted from step 0 of the earliest series (``t0_series`` is 0 when the loader
has no ``t0_column``). An algorithm with ``clock: series`` counts its time on
that clock, so windows transformed separately agree on the steps they share.
"""

from typing import Literal

from kcai_data_sampling_core.api.selection import Batch
from kcai_data_sampling_core.api.unary import UnaryTransformation
import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from typing_extensions import override


class TimeSeriesProperties(BaseModel):
    """The properties every time-series transformation declares.

    Both are required: no default, so an algorithm has to state them.

    Attributes:
        window_consistent: Does transforming a window give the same values as
            transforming its whole series, then cutting the window out? Only
            then do adjacent or overlapping windows, transformed separately,
            stay continuous with each other.
        domain: Where the algorithm computes: ``"frequency"`` when it goes
            through the Fourier domain (an FFT of the window), ``"time"``
            otherwise.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    window_consistent: bool = Field(
        description="T(series[a:b]) == T(series)[a:b]: windows transformed separately stay continuous."
    )
    domain: Literal["time", "frequency"] = Field(
        description="'frequency' when the algorithm goes through an FFT, 'time' otherwise."
    )


def series_origins(batch: Batch) -> np.ndarray:
    """Each window's first step on the series clock: ``t0_series + start_window``.

    Args:
        batch: Windows with their key columns, as the ``timeseries_parquet``
            loader emits them.

    Returns:
        One step per window, int64, shape ``(B,)``.

    Raises:
        ValueError: If the batch has no ``start_window`` column.
    """
    names = batch.columns.column_names
    if "start_window" not in names:
        raise ValueError(
            "clock: series needs each window's start_window column (the timeseries_parquet loader provides it)"
        )
    origins = np.asarray(batch.columns.column("start_window").to_pylist(), dtype=np.int64)
    if "t0_series" in names:
        origins = origins + np.asarray(batch.columns.column("t0_series").to_pylist(), dtype=np.int64)
    return origins


class TimeSeriesTransformation(UnaryTransformation):
    """A unary transformation of ``(B, W, C)`` windows, with declared properties.

    Sets the :class:`TimeSeriesProperties` schema; each algorithm fills
    ``properties``. An algorithm whose time depends on the window's position
    takes a ``clock`` parameter and implements :meth:`apply_at`.
    """

    Properties = TimeSeriesProperties

    @override
    def apply_batch(self, batch: Batch) -> np.ndarray:
        """Call :meth:`apply_at` with each window's position on the chosen clock.

        Args:
            batch: The decoded window batch.

        Returns:
            The transformed stack ``(B, W, C)``.
        """
        if self.params.get("clock", "window") == "series":
            origins = series_origins(batch)
        else:
            origins = np.zeros(len(batch), dtype=np.int64)
        return self.apply_at(batch.data, self.rngs(batch.ids), origins)

    def apply_at(
        self,
        xs: np.ndarray,
        rngs: list[np.random.Generator] | None,
        origins: np.ndarray,
    ) -> np.ndarray:
        """Map the windows, knowing where each one starts on the clock.

        The default ignores the position and calls ``apply``: most algorithms
        do not depend on it.

        Args:
            xs: Batch of windows shaped ``(B, W, C)``, floating point.
            rngs: One generator per window, or ``None`` when deterministic.
            origins: Position of each window's first step on the clock, shape
                ``(B,)``: all 0 with ``clock: window``.

        Returns:
            The transformed batch, same shape.
        """
        del origins
        return self.apply(xs, rngs)
