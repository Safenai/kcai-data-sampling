"""The base every time-series transformation shares, and the property it declares.

The core mechanism (``Transformation.Properties`` / ``properties``) carries no
vocabulary; this module is the time-series one. Every algorithm of the package
subclasses :class:`TimeSeriesTransformation`, so the registry refuses one that
does not declare it.

The base also gives an algorithm each window's position on the **series
clock**: ``t0_series + start_window``, the step of the window's first step
counted from the reference shared by the series (``t0_series`` is 0 when the
loader has no ``t0_column``), and the series it was cut from
(``series_id``). An algorithm with ``clock: series`` counts its time on
that clock, so windows transformed separately agree on the steps they share.
A stochastic one also draws its randomness by position on that clock, from a
key per series (:meth:`TimeSeriesTransformation.positional_keys`), instead of
from a generator per window.
"""

import hashlib
import json

from kcai_data_sampling_core.api.selection import Batch
from kcai_data_sampling_core.api.unary import UnaryTransformation
import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from typing_extensions import override


class TimeSeriesProperties(BaseModel):
    """The property every time-series transformation declares.

    Required: no default, so an algorithm has to state it.

    Attributes:
        window_consistent: Does transforming a window give the same values as
            transforming its whole series, then cutting the window out? Only
            then do adjacent or overlapping windows, transformed separately,
            stay continuous with each other.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    window_consistent: bool = Field(
        description="T(series[a:b]) == T(series)[a:b]: windows transformed separately stay continuous."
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


def series_ids(batch: Batch) -> list[str]:
    """The series each window was cut from: its ``series_id`` column.

    Args:
        batch: Windows with their key columns, as the ``timeseries_parquet``
            loader emits them.

    Returns:
        One series id per window, as text.

    Raises:
        ValueError: If the batch has no ``series_id`` column.
    """
    if "series_id" not in batch.columns.column_names:
        raise ValueError(
            "this transformation needs each window's series_id column (the timeseries_parquet loader provides it)"
        )
    return [str(s) for s in batch.columns.column("series_id").to_pylist()]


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

        On the series clock, a stochastic algorithm is called through
        :meth:`apply_on_clock` instead, with one positional key per window
        (from its ``series_id``) in place of a generator per window.

        Args:
            batch: The decoded window batch.

        Returns:
            The transformed stack ``(B, W, C)``.
        """
        if self.params.get("clock", "window") == "series":
            origins = series_origins(batch)
            if self.stochastic:
                return self.apply_on_clock(batch.data, self.positional_keys(series_ids(batch)), origins)
        else:
            origins = np.zeros(len(batch), dtype=np.int64)
        return self.apply_at(batch.data, self.rngs(batch.ids), origins)

    def positional_keys(self, series: list[str]) -> list[int]:
        """One positional key per window: the seed, its series and the parameters.

        Windows of one series get the same key, so they read the same
        positional stream; another series, seed or parameter value (a swept
        variant) gets another. The parameters include ``clock``, so these
        keys never coincide with a ``clock: window`` draw.

        Args:
            series: Each window's ``series_id``.

        Returns:
            One Philox key per window, in ``[0, 2**128)``.
        """
        assert self.seed is not None
        params_key = json.dumps(self.params, sort_keys=True, default=str)
        return [
            int.from_bytes(hashlib.sha1(f"{self.seed}::{s}::{params_key}".encode()).digest()[:16], "big")
            for s in series
        ]

    def apply_on_clock(self, xs: np.ndarray, keys: list[int], origins: np.ndarray) -> np.ndarray:
        """Map the windows of a stochastic algorithm, drawing by position on the series clock.

        Only an algorithm that offers ``clock: series`` and draws randomness
        implements it.

        Args:
            xs: Batch of windows shaped ``(B, W, C)``, floating point.
            keys: One positional key per window (see :meth:`positional_keys`).
            origins: Position of each window's first step on the series clock,
                shape ``(B,)``.

        Returns:
            The transformed batch, same shape.

        Raises:
            NotImplementedError: If the algorithm has no positional draw.
        """
        raise NotImplementedError(f"{self.algorithm}: no draw on the series clock")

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
