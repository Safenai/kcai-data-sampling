"""Random numbers indexed by position on the series clock.

A generator such as ``np.random.default_rng`` draws in sequence: the numbers a
window gets depend on where the draw started, so two overlapping windows that
draw separately get unrelated values on the steps they share. Here the numbers
of a step are read at a position of a **counter-based** generator (numpy's
``Philox``), one stream per channel: the value at absolute step ``t`` and draw
``j`` depends only on the channel's key and on ``(t, j)``, never on the window
that asks for it, nor on the other channels the window holds. Two windows of
one series, transformed separately, then get the same noise on the steps they
share, as if the whole series had been transformed at once.

Each step takes a fixed block of Philox counters (one counter gives four
64-bit numbers), so step ``t`` starts at counter ``t * blocks``. The counter
wraps modulo ``2**256``, so a step before the clock's origin (a negative
position) is read the same way.

Since a value depends on its position only, windows of one series that overlap or
touch are read together: their shared range is drawn once, then cut.
"""

import numpy as np

#: 64-bit numbers given by one Philox counter.
_PER_COUNTER = 4

#: The Philox counter is 256 bits: positions wrap modulo this.
_COUNTER_MODULUS = 2**256


def _read_stream(key: int, origin: int, steps: int, draws: int) -> np.ndarray:
    """Read consecutive steps of one stream.

    Args:
        key: The Philox key of the stream.
        origin: The first step read.
        steps: How many steps to read.
        draws: Numbers needed per step.

    Returns:
        ``(steps, draws)`` float64 in ``[0, 1)``.
    """
    blocks = -(-draws // _PER_COUNTER)
    counter = (origin * blocks) % _COUNTER_MODULUS
    raw = np.random.Philox(key=key, counter=counter).random_raw(steps * blocks * _PER_COUNTER)
    raw = raw.reshape(steps, blocks * _PER_COUNTER)[:, :draws]
    uniforms: np.ndarray = (raw >> np.uint64(11)) * 2.0**-53
    return uniforms


def _read_windows(key: int, starts: list[int], width: int, draws: int) -> np.ndarray:
    """Read several windows of one stream.

    Their whole range is read once and cut, unless it is longer than the
    windows themselves (windows far apart): never more steps than requested.

    Args:
        key: The Philox key of the stream.
        starts: The first step of each window, in any order.
        width: Steps per window.
        draws: Numbers needed per step.

    Returns:
        ``(len(starts), width, draws)`` float64 in ``[0, 1)``.
    """
    first = min(starts)
    span = max(starts) - first + width
    if span > len(starts) * width:
        return np.stack([_read_stream(key, start, width, draws) for start in starts])
    shared = _read_stream(key, first, span, draws)
    return np.stack([shared[start - first : start - first + width] for start in starts])


def positional_uniforms(
    keys: list[list[int]], origins: np.ndarray, width: int, channels: int, draws: int
) -> np.ndarray:
    """Uniform numbers in ``[0, 1)``, one per window, step, channel and draw, read by position.

    Args:
        keys: Per window, one Philox key per channel, in ``[0, 2**128)``; the
            same key reads the same stream (the same channel of a series).
        origins: Each window's first step on the clock, shape ``(B,)``.
        width: Steps per window ``W``.
        channels: Channels per window ``C``.
        draws: Numbers needed per step and channel.

    Returns:
        ``(B, W, C, draws)`` float64. The value for absolute step ``t`` is the
        same in every window that contains ``t``, for the channels with the
        same key.

    Raises:
        ValueError: If there is not one list of keys per origin, or not one
            key per channel.
    """
    if len(keys) != len(origins):
        raise ValueError(f"expected one key per window, got {len(keys)} for {len(origins)}")
    if any(len(window) != channels for window in keys):
        raise ValueError(f"expected one key per channel, {channels} per window")
    out = np.empty((len(keys), width, channels, draws))
    same_keys: dict[tuple[int, ...], list[int]] = {}
    for b, window in enumerate(keys):
        same_keys.setdefault(tuple(window), []).append(b)
    for window_keys, rows in same_keys.items():
        starts = [int(origins[b]) for b in rows]
        for c, key in enumerate(window_keys):
            out[rows, :, c] = _read_windows(key, starts, width, draws)
    return out


def positional_normals(keys: list[list[int]], origins: np.ndarray, width: int, channels: int) -> np.ndarray:
    """Standard normal numbers, one per window, step and channel, read by position.

    Box-Muller on two positional uniforms per step and channel: exact, and
    each value depends only on its own two uniforms, so it keeps their
    positional property.

    Args:
        keys: Per window, one Philox key per channel (see :func:`positional_uniforms`).
        origins: Each window's first step on the clock, shape ``(B,)``.
        width: Steps per window ``W``.
        channels: Channels per window ``C``.

    Returns:
        ``(B, W, C)`` float64, ``N(0, 1)``.
    """
    u = positional_uniforms(keys, origins, width, channels, draws=2)
    radius = np.sqrt(-2.0 * np.log1p(-u[..., 0]))
    return radius * np.cos(2.0 * np.pi * u[..., 1])
