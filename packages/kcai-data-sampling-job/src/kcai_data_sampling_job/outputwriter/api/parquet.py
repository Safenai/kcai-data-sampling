"""The ``parquet`` output writer: the metadata-only ledger.

Accumulates the rows of one selection and writes a single parquet file at
``flush()``, so the written ledger never depends on ``flush_batch_size``
(batch invariance). Rows carry no pixels: each references its artifact
file in ``samples_dir``.
"""

import logging
from pathlib import Path
from typing import Any

from kcai_data_sampling_core.api.output_writer import OutputWriter
import pyarrow as pa
import pyarrow.parquet as pq
from typing_extensions import override

logger = logging.getLogger(__name__)

#: The columns of a ledger without rows, which has no values to infer types from.
EMPTY_LEDGER_SCHEMA = pa.schema(
    [
        ("selection", pa.string()),
        ("dataloader", pa.string()),
        ("parent_id", pa.string()),
        ("id", pa.string()),
        ("algorithm", pa.string()),
        ("family", pa.string()),
        ("arity", pa.string()),
        ("reversible", pa.bool_()),
        ("properties", pa.string()),
        ("params", pa.string()),
        ("seed", pa.int64()),
        ("tool_model", pa.string()),
        ("target_model", pa.string()),
        ("artifact", pa.string()),
    ]
)


class ParquetOutputWriter(OutputWriter):
    """Ledger writer for the generated-sample rows.

    The plugin for the ``parquet`` registered type
    (``kcai_data_sampling.outputwriter`` entry point). ``add_payload`` is
    inherited as a no-op: this writer owns the ledger, not the pixels.

    Attributes:
        name: Unique writer name.
    """

    def __init__(self, name: str, config: dict[str, Any] | None = None):
        """Build the ledger writer.

        Args:
            name: Unique writer name.
            config: Writer configuration; ``path_pattern`` (ledger path with
                ``{selection}`` substitutable) and ``flush_batch_size``
                (accepted, buffering hint — the file is written once) are
                honored.

        Raises:
            ValueError: If ``path_pattern`` is missing.
        """
        config = config or {}
        if "path_pattern" not in config:
            raise ValueError("parquet output writer requires a 'path_pattern'")
        super().__init__(name, config)
        self.path_pattern = config["path_pattern"]
        self.file_path: Path | None = None
        self._rows: list[dict[str, Any]] = []

    @override
    def add_rows(self, selection_name: str, rows: list[dict[str, Any]]) -> None:
        """Buffer ledger rows for one selection.

        Args:
            selection_name: The selection the rows belong to; its ledger file
                name is fixed at the first added batch.
            rows: The row dictionaries; an empty list opens the ledger, so
                that a selection without rows still gets its file.
        """
        if self.file_path is None:
            self.file_path = Path(self.path_pattern.format(selection=selection_name))
            self.file_path.parent.mkdir(parents=True, exist_ok=True)
        self._rows.extend(rows)

    @override
    def flush(self) -> None:
        """Write all buffered rows to the ledger, once, then reset.

        A single ``write_table`` is what makes the ledger byte-identical
        whatever the flush batch size. An open ledger without rows is written
        empty: it replaces the one of an earlier run. Does nothing when no
        ledger is open.
        """
        if self.file_path is None:
            return
        table = pa.Table.from_pylist(self._rows) if self._rows else EMPTY_LEDGER_SCHEMA.empty_table()
        pq.write_table(table, self.file_path)
        logger.info("Wrote ledger with %s rows to %s", len(self._rows), self.file_path)
        self._rows = []
        self.file_path = None
