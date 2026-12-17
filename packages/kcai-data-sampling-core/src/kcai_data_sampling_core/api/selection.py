"""What goes into a transformation run: one generic decoded batch.

A **batch is a row**: one ``load_batch_size`` chunk of a selection becomes a
:class:`Batch` — the chunk's source columns stay arrow-native (a pyarrow table,
the sample column dropped) and the sample column decodes **once** into a numpy
``(B, *sample)`` stack. Row ``i`` on every axis is the same sample: ``ids[i]``,
``columns`` slice ``i``, ``data[i]``. There is no ``Sample(x, y)`` and there is
no ``y`` — pyarrow wherever possible, numpy only where the sample math requires
it. Nothing here assumes images: the sample's space is declared by
``sample_axes`` and ``value_range``, both optional because a datatype package
fixes them on its own subclass (``-images`` defines
:class:`~kcai_data_sampling_images.api.selection.ImageBatch`).
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Self

import numpy as np
import pyarrow as pa


def stack_samples(samples: Sequence[np.ndarray]) -> np.ndarray:
    """Put samples in one array, whatever their shapes.

    Args:
        samples: The samples, at least one.

    Returns:
        The stack ``(B, *sample)`` when they all have one shape, else an
        object array ``(B,)`` that holds them one by one.
    """
    if len({sample.shape for sample in samples}) == 1:
        return np.stack(samples)
    mixed = np.empty(len(samples), dtype=object)
    for i, sample in enumerate(samples):
        mixed[i] = sample
    return mixed


@dataclass
class Batch:
    """One decoded chunk of a selection.

    The batch is the in-memory authority on what a sample is, and nothing
    more: how batches relate to each other (streaming order) is a loader
    concern, and how many batches coalesce for execution changes nothing in
    the outputs (batch invariance).

    Attributes:
        name: Unique name of the selection this batch belongs to.
        dataset: Names the reader (loader) that assembled the selection.
        ids: One row identifier per sample, in row order.
        columns: The chunk's source columns as a pyarrow table — the sample
            column is dropped — kept arrow-native for ledger pass-through.
        data: The decoded sample stack ``(B, *sample)``, one row per source
            row, in row order. Samples of different shapes come as an object
            array ``(B,)`` (:func:`stack_samples`); a transformation always
            gets a stack, see :meth:`groups`.
        sample_axes: Labels of the sample dimensions, or ``None`` when the
            datatype declares none.
        value_range: ``(low, high)`` domain of sample values, or ``None``.
    """

    name: str
    dataset: str
    ids: list[str]
    columns: pa.Table
    data: np.ndarray
    sample_axes: tuple[str, ...] | None = None
    value_range: tuple[float, float] | None = None

    def __len__(self) -> int:
        """Return the number of rows (samples) in this batch."""
        return len(self.data)

    def row(self, index: int) -> "Batch":
        """Return a single-row batch: the sample at ``index``.

        Slicing keeps the pyarrow columns and the numpy stack aligned with the
        ids, so a row is usable anywhere the whole batch is (the runner, a
        unary ``transform``), at ``(B=1, *sample)``.

        Args:
            index: Row index into every axis of the batch.

        Returns:
            The one-row batch.
        """
        return Batch(
            name=self.name,
            dataset=self.dataset,
            ids=[self.ids[index]],
            columns=self.columns.slice(index, 1),
            data=self.data[index : index + 1],
            sample_axes=self.sample_axes,
            value_range=self.value_range,
        )

    def slice(self, start: int, length: int) -> Self:
        """Return consecutive rows as a batch of the same class.

        Args:
            start: Index of the first row.
            length: Number of rows; cut short at the end of the batch.

        Returns:
            The sub-batch, whose ``data`` is a view of this batch's.
        """
        return replace(
            self,
            ids=self.ids[start : start + length],
            columns=self.columns.slice(start, length),
            data=self.data[start : start + length],
        )

    def groups(self, size: int) -> list[list[int]]:
        """Cut the batch into groups of samples that can be stacked.

        Args:
            size: The most samples in one group.

        Returns:
            The positions of each group's samples. A group holds samples of one
            shape, which need not follow each other; the groups are in the
            order of their first sample.
        """
        if self.data.dtype != object:
            return [list(range(start, min(start + size, len(self)))) for start in range(0, len(self), size)]
        by_shape: dict[tuple[int, ...], list[int]] = {}
        for i, sample in enumerate(self.data):
            by_shape.setdefault(sample.shape, []).append(i)
        cut = [same[start : start + size] for same in by_shape.values() for start in range(0, len(same), size)]
        return sorted(cut)

    def take(self, positions: list[int]) -> Self:
        """Return some rows as a batch of the same class, stacked when their shapes allow it.

        Args:
            positions: The rows' positions, in the order wanted.

        Returns:
            The sub-batch; its ``data`` is a view of this batch's when the
            rows follow each other in a stack.
        """
        if self.data.dtype != object and positions == list(range(positions[0], positions[0] + len(positions))):
            return self.slice(positions[0], len(positions))
        return replace(
            self,
            ids=[self.ids[i] for i in positions],
            columns=self.columns.take(pa.array(positions, pa.int64())),
            data=stack_samples([self.data[i] for i in positions]),
        )
