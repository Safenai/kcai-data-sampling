"""What the loaders share to apply the ``errors`` settings."""

from collections.abc import Callable, Collection, Iterable
import logging
from typing import Any

import pyarrow as pa

logger = logging.getLogger(__name__)


def errors_section(loader: Any) -> str:
    """The ``errors`` section that applies to a loader's samples.

    Args:
        loader: The loader, or its class.

    Returns:
        Its ``errors_section``, or ``"images"`` when it declares none.
    """
    return getattr(loader, "errors_section", "images")


def add_skip_hint(error: BaseException, what: str, setting: str) -> None:
    """Tell, under an error's message, which setting skips what failed.

    Args:
        error: The error about to stop the job.
        what: What would be skipped, e.g. ``"such images"``.
        setting: The setting's full key, e.g. ``"errors.images.on_decode_failure"``.
    """
    error.add_note(f"To skip {what}, set {setting}: silent_fail.")


def count_selected(fragment: Any, filter_expr: Any, filter_columns: Collection[str]) -> int:
    """Count a file's rows that the filters keep; only the filters' columns are read.

    Args:
        fragment: The file, as a pyarrow fragment.
        filter_expr: The filter expression, or ``None``.
        filter_columns: The columns it reads.

    Returns:
        The number of rows; all of them when the file lacks a filter column,
        since no one can tell which ones the filters would keep.
    """
    known = set(filter_columns) <= set(fragment.physical_schema.names)
    return int(fragment.count_rows(filter=filter_expr if known else None))


def files_to_skip(
    loader: str,
    fragments: Iterable[Any],
    missing: Callable[[pa.Schema], list[str]],
    count: Callable[[Any], int],
    action: str,
) -> dict[str, int]:
    """Find the Parquet files that lack a needed column.

    Args:
        loader: The loader's type, for the messages.
        fragments: The dataset's files, as pyarrow fragments.
        missing: Gives the needed columns that a file's schema lacks.
        count: Gives a file's number of selected rows.
        action: The ``on_missing_column`` action.

    Returns:
        The number of selected rows per file to skip, by file path.

    Raises:
        ValueError: If a file lacks a column, under ``fail_fast``.
    """
    skipped: dict[str, int] = {}
    for fragment in fragments:
        columns = missing(fragment.physical_schema)
        if not columns:
            continue
        message = f"{loader}: column {', '.join(map(repr, columns))} not found in {fragment.path}"
        if action == "fail_fast":
            error = ValueError(message)
            add_skip_hint(error, "such files", "errors.tabular.on_missing_column")
            raise error
        skipped[fragment.path] = count(fragment)
        logger.warning("%s: its %s rows are skipped and count as failed", message, skipped[fragment.path])
    return skipped
