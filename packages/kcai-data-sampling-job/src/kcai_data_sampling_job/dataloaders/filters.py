"""Shared filter utilities for data loaders."""

from collections.abc import Callable
from typing import Any

from kcai_data_sampling_core.utils.matching import has_pattern
import pyarrow as pa


def build_filter_condition(
    col: str,
    values: Any,
    wildcard_fn: Callable[[str, list[str]], Any],
    isin_fn: Callable[[str, list[Any]], Any],
    equal_fn: Callable[[str, Any], Any],
) -> Any:
    """Build a filter condition for a column based on the values.

    Args:
        col: Column name to apply the filter on.
        values: Single value or list of values to filter by.
        wildcard_fn: Called with ``(col, values)`` when values contain
            wildcard patterns.
        isin_fn: Called with ``(col, values)`` when values is a list without
            wildcards.
        equal_fn: Called with ``(col, value)`` when values is a single value.

    Returns:
        A filter condition suitable for the target backend.
    """
    if isinstance(values, list):
        if any(isinstance(v, str) and has_pattern(v) for v in values):
            return wildcard_fn(col, values)
        return isin_fn(col, values)
    return equal_fn(col, values)


def filter_rows(record: pa.RecordBatch, filter_expr: Any) -> tuple[pa.RecordBatch, list[int]]:
    """Keep the rows that the filters select, and tell which ones they were.

    Args:
        record: The rows read from the file.
        filter_expr: The filter expression, or ``None`` to keep every row.

    Returns:
        The kept rows, and their positions in ``record``.
    """
    if filter_expr is None:
        return record, list(range(record.num_rows))
    index_column = "_row_index"
    while index_column in record.schema.names:
        index_column += "_"
    indexed = pa.Table.from_batches([record]).append_column(index_column, pa.array(range(record.num_rows), pa.int64()))
    filtered = indexed.filter(filter_expr)
    kept = pa.RecordBatch.from_arrays(
        [filtered.column(name).combine_chunks() for name in record.schema.names], schema=record.schema
    )
    return kept, filtered.column(index_column).to_pylist()
