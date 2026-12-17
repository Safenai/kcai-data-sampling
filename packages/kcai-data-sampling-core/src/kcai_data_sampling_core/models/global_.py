"""Global configuration models: storage, compute, and error handling.

Composed from dqm-ml's ``global_.py`` with S3 support deliberately cut:
storage is local only, but the ``type`` discriminator keeps the same
shape so S3 can be re-added later behind the same interface.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class StorageConfig(BaseModel):
    """Local storage configuration.

    Local only. The ``type`` field
    keeps the discriminator shape so an S3 backend can be re-added behind the
    same interface.
    """

    model_config = ConfigDict(extra="forbid")

    type: Literal["local"] = Field(default="local", description="Storage backend type.")


class ComputeConfig(BaseModel):
    """Global compute / runtime settings.

    Attributes:
        seed: Random seed for reproducibility.
        log_level: Logging verbosity.
        max_memory: Maximum memory per worker (e.g. ``"4Gi"``), used as a
            memory-flush threshold.
        device: Device handed to the models whose constructor takes a
            ``device``: ``"auto"`` picks cuda if torch finds a GPU, else cpu.
        progress_bar: Show tqdm progress bars.
        threads: Threads that read the Parquet files and decode the image
            files. Writing the samples has its own setting,
            ``operations.outputs.write_threads``.
    """

    model_config = ConfigDict(extra="forbid")

    seed: int = Field(default=42, description="Random seed for reproducibility.")
    log_level: Literal["debug", "info", "warning", "error"] = Field(
        default="warning",
        description="Logging verbosity.",
    )
    max_memory: str | None = Field(default=None, description="Maximum memory per worker (e.g. '4Gi').")
    device: Literal["auto", "cpu", "cuda"] = Field(
        default="auto",
        description="Device the models run on: 'auto' picks cuda if available.",
    )
    progress_bar: bool = Field(default=True, description="Show tqdm progress bars.")
    threads: int = Field(default=4, gt=0, description="Number of threads that read the input files.")


#: ``fail_fast`` stops the job; ``silent_fail`` skips what failed and counts it.
ErrorAction = Literal["silent_fail", "fail_fast"]


class ImageErrorsConfig(BaseModel):
    """What to do when an image sample fails; a key left unset follows ``errors.default``.

    Attributes:
        on_decode_failure: When an image cannot be read (missing or damaged
            file, null value, wrong size).
        on_transform_error: When a transformation fails on an image.
        on_unsupported_format: When a file is in no image format that Pillow
            reads.
    """

    model_config = ConfigDict(extra="forbid")

    on_decode_failure: ErrorAction | None = Field(
        default=None,
        description="Action when an image cannot be read; unset: errors.default.",
    )
    on_transform_error: ErrorAction | None = Field(
        default=None,
        description="Action when a transformation fails on an image; unset: errors.default.",
    )
    on_unsupported_format: ErrorAction | None = Field(
        default=None,
        description="Action when a file is in no known image format; unset: errors.default.",
    )


class TimeSeriesErrorsConfig(BaseModel):
    """What to do when a time-series sample fails; a key left unset follows ``errors.default``.

    Attributes:
        on_invalid_series: When a series cannot be cut into windows as asked.
        on_transform_error: When a transformation fails on a window.
    """

    model_config = ConfigDict(extra="forbid")

    on_invalid_series: ErrorAction | None = Field(
        default=None,
        description="Action when a series cannot be cut into windows; unset: errors.default.",
    )
    on_transform_error: ErrorAction | None = Field(
        default=None,
        description="Action when a transformation fails on a window; unset: errors.default.",
    )


class TabularErrorsConfig(BaseModel):
    """What to do when a Parquet file is unusable; a key left unset follows ``errors.default``.

    Attributes:
        on_missing_column: When a file lacks a column the loader needs.
        on_file_not_found: When a loader's ``path`` does not exist.
    """

    model_config = ConfigDict(extra="forbid")

    on_missing_column: ErrorAction | None = Field(
        default=None,
        description="Action when a Parquet file lacks a needed column; unset: errors.default.",
    )
    on_file_not_found: ErrorAction | None = Field(
        default=None,
        description="Action when a loader's path does not exist; unset: errors.default.",
    )


class ErrorsConfig(BaseModel):
    """What the job does when something fails.

    Attributes:
        default: The action of every key left unset below.
        images: The actions for the loaders that read images.
        timeseries: The actions for the loaders that read time series.
        tabular: The actions for the Parquet files, whatever they hold.
        max_failure_rate: The share of skipped samples (0.0 to 1.0) above
            which the job stops.
    """

    model_config = ConfigDict(extra="forbid")

    default: ErrorAction = Field(
        default="fail_fast",
        description="Action of every key left unset: 'fail_fast' stops the job, 'silent_fail' skips and counts.",
    )
    images: ImageErrorsConfig | None = None
    timeseries: TimeSeriesErrorsConfig | None = None
    tabular: TabularErrorsConfig | None = None
    max_failure_rate: float = Field(
        default=0.05,
        ge=0,
        le=1,
        description="Maximum tolerated failure rate before the job aborts (from 0.0 to 1.0).",
    )

    def actions(self, section: str) -> dict[str, ErrorAction]:
        """The action of every key that applies to one kind of data.

        Args:
            section: ``"images"`` or ``"timeseries"``.

        Returns:
            The action per key, of that section and of ``tabular``.
        """
        sections: dict[str, BaseModel] = {
            "images": self.images or ImageErrorsConfig(),
            "timeseries": self.timeseries or TimeSeriesErrorsConfig(),
        }
        policies = (sections[section], self.tabular or TabularErrorsConfig())
        return {key: action or self.default for policy in policies for key, action in policy}
