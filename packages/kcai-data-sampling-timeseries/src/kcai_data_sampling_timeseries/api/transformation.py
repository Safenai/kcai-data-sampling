"""The base every time-series transformation shares, and the properties it declares.

The core mechanism (``Transformation.Properties`` / ``properties``) carries no
vocabulary; this module is the time-series one. Every algorithm of the package
subclasses :class:`TimeSeriesTransformation`, so the registry refuses one that
does not declare these properties.
"""

from typing import Literal

from kcai_data_sampling_core.api.unary import UnaryTransformation
from pydantic import BaseModel, ConfigDict, Field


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


class TimeSeriesTransformation(UnaryTransformation):
    """A unary transformation of ``(B, W, C)`` windows, with declared properties.

    Sets the :class:`TimeSeriesProperties` schema; each algorithm fills
    ``properties``.
    """

    Properties = TimeSeriesProperties
