"""The payload output writer: one hashed PNG payload file per row.

Writes the pixel side of the metadata-only ledger:
``write_samples: false`` turns the run into a pure recipe trace (hashes only),
the payload files hold the pixels.

Payload rows are encoded to bytes in memory and buffered; ``flush()`` writes
them. ``flush_batch_size`` bounds the buffer, so the writer never holds more
than that many encoded rows in memory.

With ``write_threads`` above 1, a pool of threads encodes and writes the files
while the job goes on; at most twice that many samples wait, not yet encoded.
"""

from concurrent.futures import Future, ThreadPoolExecutor
import logging
from pathlib import Path
from typing import Any, ClassVar

from kcai_data_sampling_core.api.output import Output
from kcai_data_sampling_core.api.output_writer import OutputWriter
import numpy as np
from typing_extensions import override

from kcai_data_sampling_job.utils.images import artifact_name, png_bytes

logger = logging.getLogger(__name__)


class ImagesOutputWriter(OutputWriter):
    """Writes one encoded image file per output row.

    The plugin for the ``images`` registered type
    (``kcai_data_sampling.outputwriter`` entry point). It owns the payload
    files only; the parquet writer owns the ledger, so this writer inherits
    the common writer protocol's no-op ``add_rows``.

    The file format is two hooks, ``suffix`` and :meth:`encode`; the other
    payload writers (``npy``) subclass this one and override only those.
    :meth:`encode` must not change the writer: several threads may call it at
    once.

    Attributes:
        name: Unique writer name.
        suffix: The payload file extension, without the dot.
    """

    suffix: ClassVar[str] = "png"

    def __init__(self, name: str, config: dict[str, Any] | None = None):
        """Build the payload writer.

        Args:
            name: Unique writer name.
            config: Writer configuration; ``samples_dir`` (payload directory
                pattern, ``{selection}`` substitutable), ``write_samples``
                (emit files or trace-only), ``flush_batch_size`` (payload
                rows buffered before a flush), ``png_compression`` (0 to 9)
                and ``write_threads`` (1 for the main thread) are honored.
        """
        config = config or {}
        super().__init__(name, config)
        self.samples_dir = config.get("samples_dir", "outputs/image/")
        self.write_samples = bool(config.get("write_samples", True))
        self.flush_batch_size = config.get("flush_batch_size", 5)
        self.png_compression = config.get("png_compression", 6)
        self.write_threads = config.get("write_threads", 1)
        self._buffer: list[tuple[Path, bytes]] = []
        self._pool: ThreadPoolExecutor | None = None
        self._pending: dict[Path, Future[None]] = {}

    def encode(self, x: np.ndarray) -> bytes:
        """Encode one sample to the payload file's bytes.

        Args:
            x: The ``(H, W, 3|4)`` uint8 image.

        Returns:
            The PNG file bytes.
        """
        return png_bytes(x, self.png_compression)

    @override
    def add_payload(self, selection_name: str, output: Output) -> str | None:
        """Encode one output row and buffer it, or hand it to the threads.

        The artifact name is content-addressed and computed here, so neither
        the flush order nor the threads can change the pixels on disk or the
        ledger.

        Args:
            selection_name: The selection the row belongs to; substituted
                into the ``samples_dir`` pattern.
            output: The output row; its ``x`` is the ``(H, W, 4)`` uint8 array.

        Returns:
            The artifact file name (``{selection}__{id}__{c6}.<suffix>``). In
            trace-only mode the name is still returned (hash-only trace) but
            nothing is buffered.
        """
        artifact = artifact_name(
            selection_name=selection_name,
            output_id=output.id,
            x=output.x,
            suffix=self.suffix,
        )
        if self.write_samples:
            path = Path(self.samples_dir.format(selection=selection_name)) / artifact
            if self.write_threads > 1:
                self._submit(path, output.x)
                return artifact
            self._buffer.append((path, self.encode(output.x)))
            if len(self._buffer) >= self.flush_batch_size:
                self.flush()
        return artifact

    def _submit(self, path: Path, x: np.ndarray) -> None:
        """Hand one sample to the threads, waiting first when too many do.

        A path already waiting is skipped: the name covers the content, and two
        threads must not write one file at the same time.

        The thread gets a copy: the transformation may reuse its array, and
        ``x`` is often a view that would keep its whole batch in memory.

        Args:
            path: The payload file.
            x: The sample array.
        """
        while self._pending and (
            len(self._pending) >= 2 * self.write_threads or next(iter(self._pending.values())).done()
        ):
            self._wait_for_oldest()
        if path in self._pending:
            return
        if self._pool is None:
            self._pool = ThreadPoolExecutor(self.write_threads, thread_name_prefix="kcai-write")
        self._pending[path] = self._pool.submit(self._encode_and_write, path, np.array(x))

    def _encode_and_write(self, path: Path, x: np.ndarray) -> None:
        """Encode one sample and write its file (runs in a thread).

        Args:
            path: The payload file.
            x: The sample array.
        """
        _write(path, self.encode(x))

    def _wait_for_oldest(self) -> None:
        """Wait for the oldest waiting sample; its error, if any, stops the job."""
        future = self._pending.pop(next(iter(self._pending)))
        try:
            future.result()
        except BaseException:
            self.abort()
            raise

    def _close_pool(self) -> None:
        """Stop the threads; the samples not started yet are dropped."""
        if self._pool is not None:
            self._pool.shutdown(cancel_futures=True)
            self._pool = None

    @override
    def add_rows(self, selection_name: str, rows: list[dict[str, Any]]) -> None:
        """Ledger rows belong to the parquet writer; nothing to do here.

        Args:
            selection_name: Ignored.
            rows: Ignored.
        """
        del selection_name, rows

    @override
    def flush(self) -> None:
        """Write all buffered payloads, then clear the buffer.

        Called by the job at selection end, and by the writer itself once the
        threshold is reached. With several threads, waits until every file is
        written, then stops them.
        """
        for path, data in self._buffer:
            _write(path, data)
        self._buffer.clear()
        while self._pending:
            self._wait_for_oldest()
        self._close_pool()

    @override
    def abort(self) -> None:
        """Drop the waiting samples and stop the threads.

        The files being written are finished first. An error among them is
        logged: the job is already stopping on another one.
        """
        self._buffer.clear()
        self._close_pool()
        for path, future in self._pending.items():
            error = None if future.cancelled() else future.exception()
            if error is not None:
                logger.error("Could not write %s: %s", path, error)
        self._pending.clear()


def _write(path: Path, data: bytes) -> None:
    """Write one payload file, creating its directory.

    Args:
        path: The payload file.
        data: The file bytes.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
