"""Job helpers shared between the CLI and the orchestrator."""

from typing import Any

from kcai_data_sampling_core.models.global_ import ErrorsConfig


def merge_errors(global_errors: ErrorsConfig | None, interface_errors: ErrorsConfig | None) -> ErrorsConfig:
    """Merge the job's error policy and the one under ``operations``, key by key.

    A key written under ``operations`` wins; one that is not written there
    keeps the job's value.

    Args:
        global_errors: The job-level error policy.
        interface_errors: The interface-level override (may be ``None``).

    Returns:
        A new, merged ``ErrorsConfig``.
    """
    merged: dict[str, Any] = {}
    for errors in (global_errors, interface_errors):
        if errors is None:
            continue
        for key, value in errors.model_dump(exclude_unset=True, exclude_none=True).items():
            merged[key] = {**merged.get(key, {}), **value} if isinstance(value, dict) else value
    return ErrorsConfig.model_validate(merged)


def parse_memory_string(memory_str: str) -> int:
    """Parse a memory string (e.g. ``"2GB"``, ``"500MB"``) into bytes.

    Args:
        memory_str: Memory string, optionally suffixed with GB/MB/KB/B.

    Returns:
        The memory size in bytes.
    """
    text = memory_str.strip().upper()
    for suffix, factor in (("GB", 1024**3), ("MB", 1024**2), ("KB", 1024), ("B", 1)):
        if text.endswith(suffix):
            return int(float(text[: -len(suffix)]) * factor)
    return int(text)
