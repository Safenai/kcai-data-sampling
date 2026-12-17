"""The orchestration job: selections in, metadata rows and payloads out.

Streaming contract: the job decodes one
``load_batch_size`` chunk into an in-memory selection, runs each configured
transformation over the chunk through the runner, ``transform_batch_size``
samples at a time, encodes the payloads (in memory, buffered by the writers) as
it goes, buffers the metadata rows, and drops the chunk. Batching never changes
the rows nor their order. It does not change the values either, except that a
model may round differently from one batch size to another.

A row per output: every transformation is applied independently to the same
chunk, and each output is its own row — there is no chain and no intermediate
stage between the source sample and the output.
"""

from fractions import Fraction
from itertools import chain
import json
import logging
from typing import Any, cast

from kcai_data_sampling_core.api.output import Output
from kcai_data_sampling_core.api.selection import Batch
from kcai_data_sampling_core.api.transformation import Transformation
from kcai_data_sampling_core.models.global_ import ErrorsConfig
from kcai_data_sampling_core.utils.matching import resolve_include_exclude
from kcai_data_sampling_core.utils.runner import TransformationRunner

from kcai_data_sampling_job.dataloaders import DataLoader
from kcai_data_sampling_job.dataloaders import DataSelection as SourceSelection
from kcai_data_sampling_job.dataloaders.errors import add_skip_hint, errors_section

logger = logging.getLogger(__name__)

#: The generator columns of the ledger; pass-through source columns may not
#: overwrite them (the source row id already lives in ``parent_id``).
GENERATOR_COLUMNS = (
    "selection",
    "dataloader",
    "parent_id",
    "id",
    "algorithm",
    "family",
    "arity",
    "reversible",
    "properties",
    "params",
    "seed",
    "tool_model",
    "target_model",
    "artifact",
)


class OutputCountError(ValueError):
    """A unary transformation did not give one output per sample."""


class SamplingJob:
    """Orchestrates loading, transforming, and writing one job run.

    Attributes:
        dataloaders: Map of loader name → loader.
        transformations: The list of transformations, each applied
            independently to the same chunk.
        payload_writer: Writer that encodes each output to a payload file.
        ledger_writer: Writer that persists the metadata-only rows.
        errors: The merged error policy for the transformations interface.
        transform_batch_size: Number of samples handed to ``apply`` at once.
    """

    def __init__(
        self,
        dataloaders: dict[str, DataLoader],
        transformations: list[Transformation],
        payload_writer: Any | None = None,
        ledger_writer: Any | None = None,
        errors: ErrorsConfig | None = None,
        progress_bar: bool = True,
        transform_batch_size: int = 1,
        include_columns: list[str] | None = None,
        exclude_columns: list[str] | None = None,
    ):
        """Build the job.

        Args:
            dataloaders: Loader instances to run.
            transformations: Ordered transformations.
            payload_writer: The payload (images) writer, or ``None``.
            ledger_writer: The ledger (parquet) writer, or ``None``.
            errors: Merged interface error policy.
            progress_bar: Show tqdm progress bars.
            transform_batch_size: Number of samples handed to a transformation
                at once, capped by each loader's ``load_batch_size``.
            include_columns: Source columns to pass through to the ledger
                (wildcards ok); ``None`` passes nothing unless
                ``exclude_columns`` is set.
            exclude_columns: Source columns withheld from the ledger; wins
                over ``include_columns``.
        """
        self.dataloaders = dataloaders
        self.transformations = transformations
        self.payload_writer = payload_writer
        self.ledger_writer = ledger_writer
        self.errors = errors or ErrorsConfig()
        self.progress_bar = progress_bar
        self.transform_batch_size = transform_batch_size
        self.include_columns = include_columns
        self.exclude_columns = exclude_columns
        self._passed_column_names: list[str] | None = None
        self._passed_column_names_available: tuple[str, ...] | None = None
        self._errors_section = "images"
        self._nb_transformed = 0
        self._nb_transform_failures = 0

    def run(self) -> dict[str, int]:
        """Run the job over every selection of every loader.

        Returns:
            A summary mapping each selection name to its number of emitted
            output rows.

        Raises:
            RuntimeError: If a selection's failure rate exceeds
                ``errors.max_failure_rate``.
        """
        try:
            return self._run_selections()
        except BaseException:
            for writer in (self.payload_writer, self.ledger_writer):
                if writer is not None:
                    writer.abort()
            raise

    def _run_selections(self) -> dict[str, int]:
        """Process every selection, and flush the writers after each one.

        Returns:
            The number of emitted output rows per selection name; a selection
            whose file does not exist is not in it.

        Raises:
            FileNotFoundError: If no selection has its file.
        """
        summary: dict[str, int] = {}
        from tqdm import tqdm

        selections = [
            (errors_section(loader), s) for loader in self.dataloaders.values() for s in loader.get_selections()
        ]

        selection_iter = tqdm(selections, desc="selection", position=0) if self.progress_bar else selections

        for section, selection in selection_iter:
            self._errors_section = section
            if self._open(selection):
                summary[selection.name] = self._run_selection(selection)
        if selections and not summary:
            raise FileNotFoundError("no loader has its Parquet file: nothing was processed")
        return summary

    def _run_selection(self, selection: SourceSelection) -> int:
        """Process every batch of an open selection, then flush the writers.

        Args:
            selection: The selection, already open.

        Returns:
            The number of emitted output rows.
        """
        from tqdm import tqdm

        self._nb_transformed = self._nb_transform_failures = 0
        self._stop_above_failure_rate(selection)
        if self.ledger_writer is not None and self.transformations:
            self.ledger_writer.add_rows(selection.name, [])  # no row may follow
        batches_iter = (
            tqdm(
                selection,
                desc="batches",
                position=1,
                leave=False,
                total=selection.get_nb_batches(),
            )
            if self.progress_bar
            else selection
        )

        row_count = 0
        for batch in batches_iter:
            row_count += self._process_batch(selection, batch)

        counts = self._stop_above_failure_rate(selection, final=True)
        if counts:
            logger.warning("selection '%s': %s; they are skipped", selection.name, counts)

        for writer in (self.payload_writer, self.ledger_writer):
            if writer is not None:
                writer.flush()
        logger.info(
            "Selection '%s': %s output rows, %s payload files",
            selection.name,
            row_count,
            (self.payload_writer and "enabled") or "disabled",
        )
        return row_count

    def _open(self, selection: SourceSelection) -> bool:
        """Open a selection's dataset.

        Args:
            selection: The selection to open.

        Returns:
            ``False`` when its file does not exist and is to be skipped.

        Raises:
            FileNotFoundError: If its file does not exist, under ``fail_fast``.
        """
        try:
            selection.bootstrap(None)
        except FileNotFoundError as error:
            if self.errors.actions(self._errors_section)["on_file_not_found"] == "fail_fast":
                add_skip_hint(error, "such loaders", "errors.tabular.on_file_not_found")
                raise
            logger.warning("selection '%s' skipped, file not found: %s", selection.name, error)
            return False
        return True

    def _process_batch(self, selection: SourceSelection, batch: Batch) -> int:
        """Run every transformation independently over one decoded batch.

        The batch is cut into groups of at most ``transform_batch_size``
        samples of one shape, and each transformation (one instance per swept
        value, in config order) runs on a whole group. The ledger rows are in
        the order of the samples, then in config order: they depend neither on
        the group size nor on how the shapes are mixed. A group's outputs are
        held in memory together.

        Args:
            selection: The source selection the batch came from.
            batch: The decoded batch (batch = row).

        Returns:
            The number of output rows emitted for this chunk.
        """
        self._stop_above_failure_rate(selection)
        runner = TransformationRunner(batch)
        rows: list[list[dict[str, Any]]] = [[] for _ in range(len(batch))]
        passed = self._passed_rows(batch)

        for positions in batch.groups(self.transform_batch_size):
            group = batch.take(positions)
            failed: set[int] = set()
            outputs = [
                self._outputs_or_skip(runner, transformation, group, failed) for transformation in self.transformations
            ]
            self._nb_transformed += len(group)
            self._nb_transform_failures += len(failed)
            self._stop_above_failure_rate(selection)
            for i, position in enumerate(positions):
                rows[position] = [
                    self._emit(selection, output, passed[position])
                    for per_sample in outputs
                    for output in per_sample[i]
                ]

        pending = list(chain.from_iterable(rows))
        if self.ledger_writer is not None and pending:
            self.ledger_writer.add_rows(selection.name, pending)
        return len(pending)

    def _outputs_or_skip(
        self,
        runner: TransformationRunner,
        transformation: Transformation,
        group: Batch,
        failed: set[int],
        first: int = 0,
    ) -> list[list[Output]]:
        """Apply one transformation to a group, under ``on_transform_error``.

        When it fails on several samples together, it runs again on each one
        alone, so only the samples at fault are skipped.

        Args:
            runner: The batch's transformation runner.
            transformation: The transformation to apply.
            group: The samples to transform.
            failed: Receives the positions of the samples it fails on.
            first: The position of the group's first sample.

        Returns:
            One list of outputs per sample of the group; empty for a sample
            it fails on.

        Raises:
            Exception: The transformation's own error, under ``fail_fast``.
        """
        try:
            return self._outputs_per_sample(runner, transformation, group)
        except OutputCountError:
            raise
        except Exception as error:
            if self.errors.actions(self._errors_section)["on_transform_error"] == "fail_fast":
                error.add_note(f"{transformation.algorithm} failed on {_some_ids(group)}.")
                add_skip_hint(error, "such samples", f"errors.{self._errors_section}.on_transform_error")
                raise
            if len(group) == 1:
                failed.add(first)
                logger.warning("%s failed on %s, skipped: %s", transformation.algorithm, _some_ids(group), error)
                return [[]]
        return [
            outputs
            for i in range(len(group))
            for outputs in self._outputs_or_skip(runner, transformation, group.slice(i, 1), failed, first + i)
        ]

    @staticmethod
    def _outputs_per_sample(
        runner: TransformationRunner, transformation: Transformation, group: Batch
    ) -> list[list[Output]]:
        """Apply one transformation to a group, keeping each sample's outputs apart.

        A unary transformation gets the whole group and gives one output per
        sample. An n-ary one gets one sample at a time: its pairing may give
        any number of outputs.

        Args:
            runner: The batch's transformation runner.
            transformation: The transformation to apply.
            group: The samples to transform.

        Returns:
            One list of outputs per sample of the group, in order.

        Raises:
            OutputCountError: If a unary transformation did not give one
                output per sample.
        """
        if transformation.arity == "n-ary":
            return [runner.run(transformation, batch=group.slice(i, 1)) for i in range(len(group))]
        outputs = runner.run(transformation, batch=group)
        if len(outputs) != len(group):
            raise OutputCountError(
                f"{transformation.algorithm} gave {len(outputs)} outputs for {len(group)} samples; "
                "a unary transformation gives one per sample."
            )
        return [[output] for output in outputs]

    def _emit(self, selection: SourceSelection, output: Output, passed: dict[str, Any]) -> dict[str, Any]:
        """Hand one output to the payload writer and build its ledger row.

        Args:
            selection: The source selection the output came from.
            output: The generated output.
            passed: The source row's ledger pass-through values.

        Returns:
            The output's ledger row.
        """
        artifact = None
        if self.payload_writer is not None:
            artifact = self.payload_writer.add_payload(selection.name, output)
        return self._row(selection.name, selection.dataset, output, artifact, passed)

    def _passed_rows(self, batch: Batch) -> list[dict[str, Any]]:
        """The ledger pass-through source columns of a batch, per row.

        ``outputs.include``/``exclude`` select source columns arrow-natively
        from the batch's arrow table; ``exclude`` wins over ``include`` and
        generator columns are never overwritten. With neither set, nothing is
        passed through.

        Args:
            batch: The decoded batch.

        Returns:
            One dict per row holding its selected source values.
        """
        available = batch.columns.column_names
        available_tuple = tuple(available)
        if self._passed_column_names_available != available_tuple:
            if self.include_columns is not None or self.exclude_columns is not None:
                names = resolve_include_exclude(self.include_columns, self.exclude_columns, available)
                names = [c for c in names if c in available and c not in GENERATOR_COLUMNS]
            else:
                names = []
            self._passed_column_names = names
            self._passed_column_names_available = available_tuple
        names = self._passed_column_names or []
        if not names:
            return [{} for _ in range(len(batch))]
        return cast(list[dict[str, Any]], batch.columns.select(names).to_pylist())

    @staticmethod
    def _row(
        selection_name: str,
        dataset: str,
        output: Output,
        artifact: str | None,
        passed: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build one metadata-only ledger row from an output.

        The 14 generator columns are fixed; ``passed`` source values are
        appended without overwriting them (the source row id already lives in
        ``parent_id``).

        Args:
            selection_name: The selection the row belongs to.
            dataset: The loader that assembled the selection.
            output: The generated output.
            artifact: The payload artifact file name, or ``None`` in
                trace-only mode.
            passed: One row's selected source values, or ``None``.

        Returns:
            The row dictionary (the ledger columns).
        """
        row = {
            "selection": selection_name,
            "dataloader": dataset,
            "parent_id": output.parent_id,
            "id": output.id,
            "algorithm": output.algorithm,
            "family": output.family,
            "arity": output.arity,
            "reversible": output.reversible,
            "properties": json.dumps(output.properties, sort_keys=True, default=str),
            "params": json.dumps(output.params, sort_keys=True, default=str),
            "seed": output.seed,
            "tool_model": output.tool_model,
            "target_model": output.target_model,
            "artifact": artifact,
        }
        if passed:
            row.update({k: v for k, v in passed.items() if k not in row})
        return row

    def _stop_above_failure_rate(self, selection: SourceSelection, final: bool = False) -> str:
        """Stop the job once too many of the selection's samples failed.

        Before the end, the share lost is the one of the whole selection if
        all that is left succeeds: the job stops as soon as it cannot end
        within the limit, and never when it still can.

        What fails at load is counted in rows of the source, and what fails
        in a transformation in samples: one series gives many windows. The
        second share applies to what the first one leaves. A sample counts
        once, however many transformations fail on it.

        Args:
            selection: The selection being processed.
            final: Whether every batch is processed.

        Returns:
            What failed, as text; empty when nothing did.

        Raises:
            RuntimeError: If the share lost exceeds ``max_failure_rate``.
        """
        failures = int(getattr(selection, "failures", 0))
        rows = int(getattr(selection, "nb_samples", 0))
        if not failures and not self._nb_transform_failures:
            return ""
        # Exact fractions: 5 failures out of 100 are not above 0.05.
        lost = Fraction(failures, rows) if rows else Fraction(0)
        counts = f"{failures}/{rows} rows failed"
        # A loader that does not give its number of samples is judged at the end.
        samples = self._nb_transformed if final else getattr(selection, "max_samples", None)
        if self._nb_transform_failures and samples is not None:
            samples = max(samples, self._nb_transformed)
            lost += (1 - lost) * Fraction(self._nb_transform_failures, samples)
            counts += f" at load and {self._nb_transform_failures}/{samples} samples in a transformation"
        if float(lost) > self.errors.max_failure_rate:
            raise RuntimeError(
                f"selection '{selection.name}': {counts}, above the max_failure_rate {self.errors.max_failure_rate}"
            )
        return counts


def _some_ids(group: Batch) -> str:
    """Name a group's samples by their ids, the first five at most.

    Args:
        group: The samples.

    Returns:
        The text, e.g. ``"sample 12"`` or ``"one of the samples 12, 13"``.
    """
    ids = [str(i) for i in group.ids]
    if len(ids) == 1:
        return f"sample {ids[0]}"
    return f"one of the samples {', '.join(ids[:5])}{', ...' if len(ids) > 5 else ''}"
