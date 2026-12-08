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
