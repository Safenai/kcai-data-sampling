"""Input checks and the step clock shared by the time-series math functions."""

import numpy as np


def require_windows(xs: np.ndarray, algorithm: str) -> None:
    """Refuse anything but a floating-point ``(B, W, C)`` window stack.

    Args:
        xs: The batch handed to the algorithm.
        algorithm: The algorithm name, for the error message.

    Raises:
        ValueError: If ``xs`` is not 3-D, or not floating point.
    """
    if xs.ndim != 3:
        raise ValueError(f"{algorithm}: expected a (B, W, C) window stack, got shape {xs.shape}")
    if not np.issubdtype(xs.dtype, np.floating):
        raise ValueError(f"{algorithm}: expected floating-point windows, got {xs.dtype}")


def clock_steps(xs: np.ndarray, origins: np.ndarray | None) -> np.ndarray:
    """The clock step of every window step: ``origins[i] + t`` for ``t`` in ``0..W-1``.

    Args:
        xs: The ``(B, W, C)`` window stack.
        origins: Position of each window's first step on the clock, shape
            ``(B,)``, or ``None`` for 0 (each window on its own clock).

    Returns:
        The steps, float64, shape ``(B, W)``.

    Raises:
        ValueError: If ``origins`` does not hold one position per window.
    """
    steps = np.arange(xs.shape[1], dtype=np.float64)[None, :]
    if origins is None:
        return np.broadcast_to(steps, (xs.shape[0], xs.shape[1]))
    origins = np.asarray(origins)
    if origins.shape != (xs.shape[0],):
        raise ValueError(f"expected one origin per window, shape ({xs.shape[0]},), got {origins.shape}")
    return origins.astype(np.float64)[:, None] + steps


def fault_steps(width: int, start: int, length: int | None, algorithm: str) -> slice:
    """The steps of a window that a fault covers.

    A fault that would leave the window is refused rather than cut: the ledger
    records ``start`` and ``length``, and they are the label of the fault.

    Args:
        width: Number of steps of the window.
        start: First step of the fault; a negative value counts from the end.
        length: Number of steps, or ``None`` up to the end of the window.
        algorithm: The algorithm name, for the error message.

    Returns:
        The slice of the steps, with a non-negative start.

    Raises:
        ValueError: If the fault does not hold in the window, or has no step.
    """
    first = start + width if start < 0 else start
    end = width if length is None else first + length
    if not 0 <= first < end <= width:
        raise ValueError(f"{algorithm}: start {start} and length {length} do not fit in a window of {width} steps")
    return slice(first, end)
