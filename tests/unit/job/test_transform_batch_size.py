"""``operations.transform_batch_size``: how many samples one ``apply`` gets.

The job hands a transformation that many samples at once, and emits the outputs
sample by sample, then in config order, whatever the size.
"""

from types import SimpleNamespace

from kcai_data_sampling_core.api.output import Output
from kcai_data_sampling_core.api.selection import Batch
from kcai_data_sampling_core.api.unary import UnaryTransformation
from kcai_data_sampling_core.models.transformation import TransformationConfig
from kcai_data_sampling_job.job import SamplingJob
import numpy as np
import pyarrow as pa
import pytest

N_SAMPLES = 5


class _AddConfig(TransformationConfig):
    """``amount`` is added to every value."""

    type: str = "test_batch_add"
    amount: float = 1.0


class _Add(UnaryTransformation):
    """Adds a constant and records the size of every batch it gets."""

    algorithm = "test_batch_add"
    Config = _AddConfig

    def __init__(self, config: dict) -> None:
        super().__init__(config)
        self.sizes: list[int] = []

    def apply(self, xs: np.ndarray, rngs: list[np.random.Generator] | None = None) -> np.ndarray:
        self.sizes.append(len(xs))
        return xs + self.params["amount"]


class _PayloadRecorder:
    """A payload writer that keeps the outputs in memory."""

    def __init__(self) -> None:
        self.outputs: list[Output] = []

    def add_payload(self, selection: str, output: Output) -> str:
        self.outputs.append(output)
        return f"{output.id}.npy"


class _LedgerRecorder:
    """A ledger writer that keeps the rows in memory."""

    def __init__(self) -> None:
        self.rows: list[dict] = []

    def add_rows(self, selection: str, rows: list[dict]) -> None:
        self.rows.extend(rows)


def _batch() -> Batch:
    """Five samples of three values, with one source column."""
    return Batch(
        name="sel",
        dataset="unit",
        ids=[f"s{i}" for i in range(N_SAMPLES)],
        columns=pa.table({"tag": [f"tag{i}" for i in range(N_SAMPLES)]}),
        data=np.arange(N_SAMPLES * 3, dtype=np.float64).reshape(N_SAMPLES, 3),
    )


def _process(transformations: list, **knobs: int) -> tuple[int, list[dict], list[Output]]:
    """Process the five samples; return the count, the ledger rows and the payloads."""
    payloads, ledger = _PayloadRecorder(), _LedgerRecorder()
    job = SamplingJob(
        dataloaders={},
        transformations=transformations,
        payload_writer=payloads,
        ledger_writer=ledger,
        include_columns=["tag"],
        **knobs,
    )
    count = job._process_batch(SimpleNamespace(name="sel", dataset="unit"), _batch())
    return count, ledger.rows, payloads.outputs


@pytest.mark.parametrize(
    ("knobs", "sizes"),
    [
        ({}, [1, 1, 1, 1, 1]),
        ({"transform_batch_size": 2}, [2, 2, 1]),
        ({"transform_batch_size": 100}, [5]),
    ],
)
def test_apply_gets_transform_batch_size_samples(knobs: dict[str, int], sizes: list[int]) -> None:
    """One sample per call by default, otherwise full groups and a shorter last one."""
    transformation = _Add({"amount": 1.0})
    _process([transformation], **knobs)
    assert transformation.sizes == sizes


@pytest.mark.parametrize("size", [1, 2, 3, 100])
def test_outputs_keep_the_sample_then_config_order(size: int) -> None:
    """Rows, pass-through columns and payloads stay aligned, in the same order."""
    count, rows, outputs = _process([_Add({"amount": 10.0}), _Add({"amount": 20.0})], transform_batch_size=size)

    expected = [(i, amount) for i in range(N_SAMPLES) for amount in (10.0, 20.0)]
    assert count == len(rows) == len(outputs) == len(expected)
    for (i, amount), row, output in zip(expected, rows, outputs, strict=True):
        assert (row["parent_id"], row["tag"], output.parent_id) == (f"s{i}", f"tag{i}", f"s{i}")
        assert row["id"] == output.id
        assert row["artifact"] == f"{output.id}.npy"
        np.testing.assert_array_equal(output.x, _batch().data[i] + amount)


def test_n_ary_transformation_gets_one_sample_at_a_time() -> None:
    """Pairing may give any number of outputs, so each sample keeps its own."""
    seen: list[int] = []

    class _Twice(_Add):
        arity = "n-ary"

        def select_parents(self, batch: Batch) -> Batch:
            seen.append(len(batch))
            return batch

        def transform(self, batch: Batch, value_range: tuple[float, float] | None = None) -> list[Output]:
            return super().transform(batch, value_range) * 2

    _, rows, _ = _process([_Twice({"amount": 1.0})], transform_batch_size=4)
    assert seen == [1] * N_SAMPLES
    assert [row["parent_id"] for row in rows] == [f"s{i}" for i in range(N_SAMPLES) for _ in range(2)]


def test_unary_transformation_must_give_one_output_per_sample() -> None:
    """A missing output is refused instead of shifting the next samples."""

    class _DropsOne(_Add):
        def transform(self, batch: Batch, value_range: tuple[float, float] | None = None) -> list[Output]:
            return super().transform(batch, value_range)[:-1]

    with pytest.raises(ValueError, match="gave 2 outputs for 3 samples"):
        _process([_DropsOne({"amount": 1.0})], transform_batch_size=3)
