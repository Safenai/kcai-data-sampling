"""Random numbers indexed by position on the series clock.

A generator such as ``np.random.default_rng`` draws in sequence: the numbers a
window gets depend on where the draw started, so two overlapping windows that
draw separately get unrelated values on the steps they share. Here the numbers
of a step are read at a position of a **counter-based** generator (numpy's
``Philox``): the value at absolute step ``t``, channel ``c`` and draw ``j``
depends only on the key and on ``(t, c, j)``, never on the window that asks for
it. Two windows of one series, transformed separately, then get the same noise
on the steps they share, as if the whole series had been transformed at once.

Each step takes a fixed block of Philox counters (one counter gives four
64-bit numbers), so step ``t`` starts at counter ``t * blocks``. The counter
wraps modulo ``2**256``, so a step before the clock's origin (a negative
position) is read the same way.
"""

import numpy as np

#: 64-bit numbers given by one Philox counter.
_PER_COUNTER = 4

#: The Philox counter is 256 bits: positions wrap modulo this.
_COUNTER_MODULUS = 2**256


def positional_uniforms(keys: list[int], origins: np.ndarray, width: int, channels: int, draws: int) -> np.ndarray:
    """Uniform numbers in ``[0, 1)``, one per window, step, channel and draw, read by position.

    Args:
        keys: One Philox key per window, in ``[0, 2**128)``; windows with the
            same key read the same stream (the same series).
        origins: Each window's first step on the clock, shape ``(B,)``.
        width: Steps per window ``W``.
        channels: Channels per window ``C``.
        draws: Numbers needed per step and channel.

    Returns:
        ``(B, W, C, draws)`` float64. The value for absolute step ``t`` is the
        same for every window with the same key that contains ``t``.

    Raises:
        ValueError: If there is not one key per origin.
    """
    if len(keys) != len(origins):
        raise ValueError(f"expected one key per window, got {len(keys)} for {len(origins)}")
    per_step = channels * draws
    blocks = -(-per_step // _PER_COUNTER)
    out = np.empty((len(keys), width, channels, draws))
    for b, (key, origin) in enumerate(zip(keys, origins, strict=True)):
        counter = (int(origin) * blocks) % _COUNTER_MODULUS
        raw = np.random.Philox(key=key, counter=counter).random_raw(width * blocks * _PER_COUNTER)
        raw = raw.reshape(width, blocks * _PER_COUNTER)[:, :per_step]
        out[b] = ((raw >> np.uint64(11)) * 2.0**-53).reshape(width, channels, draws)
    return out


def positional_normals(keys: list[int], origins: np.ndarray, width: int, channels: int) -> np.ndarray:
    """Standard normal numbers, one per window, step and channel, read by position.

    Box-Muller on two positional uniforms per step and channel: exact, and
    each value depends only on its own two uniforms, so it keeps their
    positional property.

    Args:
        keys: One Philox key per window (see :func:`positional_uniforms`).
        origins: Each window's first step on the clock, shape ``(B,)``.
        width: Steps per window ``W``.
        channels: Channels per window ``C``.

    Returns:
        ``(B, W, C)`` float64, ``N(0, 1)``.
    """
    u = positional_uniforms(keys, origins, width, channels, draws=2)
    radius = np.sqrt(-2.0 * np.log1p(-u[..., 0]))
    return radius * np.cos(2.0 * np.pi * u[..., 1])
