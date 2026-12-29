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
key per channel of a series
(:meth:`TimeSeriesTransformation.positional_keys`), instead of from a generator
per window.
"""

import dataclasses
import hashlib
import json
from typing import Any

from kcai_data_sampling_core.api.selection import Batch
from kcai_data_sampling_core.api.unary import UnaryTransformation
import numpy as np
import pyarrow as pa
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


def source_channels(batch: Batch) -> list[list[int]]:
    """The channels of the series each window holds: its ``source_channels`` column.

    Args:
        batch: Windows ``(B, W, C)`` with their key columns, as the
            ``timeseries_parquet`` loader emits them.

    Returns:
        Per window, the index in the series of each of its ``C`` channels.
        Without a ``source_channels`` column, the windows hold every
        channel: ``0..C-1``.

    Raises:
        ValueError: If a window does not list exactly ``C`` channels.
    """
    width = batch.data.shape[2]
    if "source_channels" not in batch.columns.column_names:
        return [list(range(width))] * len(batch)
    channels: list[list[int]] = batch.columns.column("source_channels").to_pylist()
    if any(c is None or len(c) != width for c in channels):
        raise ValueError(f"the source_channels column must list the {width} channels of each window")
    return channels


def channel_positions(batch: Batch, channels: list[int]) -> np.ndarray:
    """Where each window holds the channels to transform.

    Args:
        batch: Windows ``(B, W, C)`` with their key columns.
        channels: Indices in the series.

    Returns:
        Per window, the position in the window of each channel, shape
        ``(B, len(channels))``.

    Raises:
        ValueError: If a window does not hold one of the channels.
    """
    held = source_channels(batch)
    missing = sorted({c for window in held for c in channels if c not in window})
    if missing:
        raise ValueError(f"channels {missing} are not in the window, which holds {held[0]}")
    return np.array([[window.index(c) for c in channels] for window in held], dtype=np.int64).reshape(-1, len(channels))


class TimeSeriesTransformation(UnaryTransformation):
    """A unary transformation of ``(B, W, C)`` windows, with declared properties.

    Sets the :class:`TimeSeriesProperties` schema; each algorithm fills
    ``properties``. An algorithm whose time depends on the window's position
    takes a ``clock`` parameter and implements :meth:`apply_at`.

    Every algorithm takes ``channels``. The base hands the algorithm these
    channels only, so ``apply`` keeps transforming every channel it receives.
    """

    Properties = TimeSeriesProperties

    @override
    def resolve(self, given: dict[str, Any]) -> dict[str, Any]:
        """Complete the parameters; ``channels`` is recorded only when it is given.

        Without it, the parameters are those of a configuration that does not
        know it, and so are the ids and the draws, which are keyed by them.

        Args:
            given: The raw parameters from the config.

        Returns:
            The parameters, without ``channels`` when it is ``None``.
        """
        params = super().resolve(given)
        if params.get("channels") is None:
            params.pop("channels", None)
        return params

    @override
    def apply_batch(self, batch: Batch) -> np.ndarray:
        """Transform the chosen channels of each window, and keep the others.

        Args:
            batch: The decoded window batch.

        Returns:
            The transformed stack ``(B, W, C)``.
        """
        channels = self.params.get("channels")
        if channels is None:
            return self._apply_windows(batch)
        positions = channel_positions(batch, channels)[:, None, :]
        columns = batch.columns
        if "source_channels" in columns.column_names:
            columns = columns.drop_columns(["source_channels"])
        chosen = dataclasses.replace(
            batch,
            data=np.take_along_axis(batch.data, positions, axis=2),
            columns=columns.append_column("source_channels", pa.array([channels] * len(batch), pa.list_(pa.int64()))),
        )
        out = batch.data.copy()
        np.put_along_axis(out, positions, self._apply_windows(chosen), axis=2)
        return out

    def _apply_windows(self, batch: Batch) -> np.ndarray:
        """Call :meth:`apply_at` with each window's position on the chosen clock.

        On the series clock, a stochastic algorithm is called through
        :meth:`apply_on_clock` instead, with one positional key per channel of
        each window (from its ``series_id`` and ``source_channels``) in
        place of a generator per window.

        Args:
            batch: The decoded window batch.

        Returns:
            The transformed stack ``(B, W, C)``.
        """
        if self.params.get("clock", "window") == "series":
            origins = series_origins(batch)
            if self.stochastic:
                keys = self.positional_keys(series_ids(batch), source_channels(batch))
                return self.apply_on_clock(batch.data, keys, origins)
        else:
            origins = np.zeros(len(batch), dtype=np.int64)
        return self.apply_at(batch.data, self.rngs(batch.ids), origins)

    def positional_keys(self, series: list[str], channels: list[list[int]]) -> list[list[int]]:
        """One positional key per window and channel: the seed, the series, the channel and the parameters.

        Windows of one series get the same key for the same channel, so they
        read the same positional stream; another series, channel, seed or
        parameter value (a swept variant) gets another. The channel is its
        index in the series, so its noise does not depend on which other
        channels were selected, by the loader or by ``channels``. The
        parameters include ``clock``, so these keys never coincide with a
        ``clock: window`` draw.

        Args:
            series: Each window's ``series_id``.
            channels: Each window's channels, as indices in its series (see
                :func:`source_channels`).

        Returns:
            Per window, one Philox key per channel, in ``[0, 2**128)``.
        """
        assert self.seed is not None
        params = {name: value for name, value in self.params.items() if name != "channels"}
        params_key = json.dumps(params, sort_keys=True, default=str)
        windows = [(s, tuple(window)) for s, window in zip(series, channels, strict=True)]
        keys = {
            (s, window): [
                int.from_bytes(hashlib.sha1(f"{self.seed}::{s}::{c}::{params_key}".encode()).digest()[:16], "big")
                for c in window
            ]
            for s, window in set(windows)
        }
        return [keys[window] for window in windows]

    def apply_on_clock(self, xs: np.ndarray, keys: list[list[int]], origins: np.ndarray) -> np.ndarray:
        """Map the windows of a stochastic algorithm, drawing by position on the series clock.

        Only an algorithm that offers ``clock: series`` and draws randomness
        implements it.

        Args:
            xs: Batch of windows shaped ``(B, W, C)``, floating point.
            keys: Per window, one positional key per channel (see :meth:`positional_keys`).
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
