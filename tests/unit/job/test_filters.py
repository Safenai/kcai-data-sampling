"""Filter-condition building: dispatch on wildcard presence and value shape."""

from kcai_data_sampling_job.dataloaders.api.parquet import ParquetDataLoader, ParquetImageLoaderConfig
from kcai_data_sampling_job.dataloaders.filters import build_filter_condition
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

COLUMN = "label"


def test_list_of_values_with_a_wildcard_goes_to_the_wildcard_function() -> None:
    """Any wildcard member routes the whole list to ``wildcard_fn``."""
    sentinel = object()
    assert (
        build_filter_condition(
            COLUMN,
            ["cat*", "dog"],
            wildcard_fn=lambda col, values: sentinel,
            isin_fn=lambda col, values: object(),
            equal_fn=lambda col, value: object(),
        )
        is sentinel
    )


def test_plain_list_goes_to_the_isin_function() -> None:
    """A wildcard-free list routes to ``isin_fn``."""
    sentinel = object()
    assert (
        build_filter_condition(
            COLUMN,
            ["cat", "dog"],
            wildcard_fn=lambda col, values: object(),
            isin_fn=lambda col, values: sentinel,
            equal_fn=lambda col, value: object(),
        )
        is sentinel
    )


@pytest.mark.parametrize(
    ("column", "values", "kept"),
    [("row", [1, 3], ["1", "3"]), ("row", [1.0], ["1"]), ("even", [True], ["0", "2"])],
    ids=["integers", "floats", "booleans"],
)
def test_numbers_and_booleans_select_rows(tmp_path, column: str, values: list, kept: list[str]) -> None:
    """Values that are not text are compared as they are."""
    path = tmp_path / "rows.parquet"
    table = {"row": [0, 1, 2, 3], "even": [True, False, True, False], "image": [b"\0" * 4] * 4}
    pq.write_table(pa.table(table), path)
    config = ParquetImageLoaderConfig(
        name="x",
        path=str(path),
        id_column="row",
        image_shape=[1, 1, 4],
        sample_path=[{"column": "image"}],
        filters=[{"column": column, "values": values}],
    )
    (selection,) = ParquetDataLoader("x", config).get_selections()
    selection.bootstrap(None)
    assert [i for batch in selection for i in batch.ids] == kept


def test_single_value_goes_to_the_equality_function() -> None:
    """A non-list value routes to ``equal_fn``."""
    sentinel = object()
    assert (
        build_filter_condition(
            COLUMN,
            "cat",
            wildcard_fn=lambda col, values: object(),
            isin_fn=lambda col, values: object(),
            equal_fn=lambda col, value: sentinel,
        )
        is sentinel
    )


@pytest.mark.parametrize("load_batch_size", [1, 3, 10])
def test_a_row_keeps_its_number_whatever_the_filter(tmp_path, load_batch_size: int) -> None:
    """Without an ``id_column``, the id is the row's number in the dataset, before the filters."""
    path = tmp_path / "rows.parquet"
    pq.write_table(pa.table({"label": ["cat", "dog", "cat", "dog", "cat"], "image": [b"\0" * 4] * 5}), path)

    def ids(**filters) -> list[str]:
        config = ParquetImageLoaderConfig(
            name="x",
            path=str(path),
            image_shape=[1, 1, 4],
            sample_path=[{"column": "image"}],
            load_batch_size=load_batch_size,
            **filters,
        )
        (selection,) = ParquetDataLoader("x", config).get_selections()
        selection.bootstrap(None)
        return [i for batch in selection for i in batch.ids]

    assert ids() == ["0", "1", "2", "3", "4"]
    assert ids(filters=[{"column": "label", "values": ["dog"]}]) == ["1", "3"]
