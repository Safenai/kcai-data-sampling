"""Command-line interface for running jobs from YAML configuration files.

Port of dqm-ml's ``cli.py`` to the single-transformations-interface shape:
one interface with a list of transformations each applied independently to the
same selection, an outputs section (ledger + payload store), and
error/batch overrides.
"""

import argparse
from collections.abc import Callable, Iterator
from contextlib import contextmanager
import importlib.util
import inspect
import logging
from pathlib import Path
import re
from typing import Any

from kcai_data_sampling_core.models.config import JobConfig
from kcai_data_sampling_core.models.global_ import ErrorsConfig
from kcai_data_sampling_core.utils.registry import PluginLoadedRegistry, get_transformations_registry, load_model_source
import pyarrow as pa
from pydantic import ValidationError
import yaml

from kcai_data_sampling_job.dataloaders.errors import errors_section
from kcai_data_sampling_job.job import SamplingJob
from kcai_data_sampling_job.utils.shared import merge_errors

logger = logging.getLogger(__name__)


def parse_args(arg_list: list[str] | None) -> Any:
    """Parse the job CLI arguments.

    Args:
        arg_list: List of arguments (default: ``sys.argv[1:]``).

    Returns:
        The parsed argparse namespace.
    """
    parser = argparse.ArgumentParser(
        prog="kcai-data-sampling-job",
        description="kcai data-sampling job client",
        epilog="Run a sample-generation job from a YAML configuration.",
    )
    parser.add_argument(
        "-p",
        "--process-config",
        type=str,
        nargs="+",
        required=True,
        help="configuration files to execute",
    )
    parser.add_argument(
        "--save-config",
        type=str,
        help="path to save the resolved configuration",
    )
    return parser.parse_args(arg_list)


def execute(arg_list: list[str] | None = None) -> None:
    """Run a job from one or more YAML configuration files.

    Args:
        arg_list: Command-line arguments (default: ``sys.argv[1:]``).

    Raises:
        SystemExit: With code 1 when a configuration file is missing, is not
            valid YAML or not a mapping, or the configuration is refused; the reason is logged,
            without a traceback.
    """
    args = parse_args(arg_list)
    config: dict[str, Any] = {}

    for config_file in args.process_config:
        config_path = Path(config_file).resolve()
        if not config_path.is_file():
            logger.error("Config file does not exist: %s", config_file)
            raise SystemExit(1)
        with config_path.open() as stream:
            try:
                content = yaml.safe_load(stream)
            except yaml.YAMLError as exc:
                logger.error("Failed to parse job configuration: %s", config_file)
                print(exc)
                raise SystemExit(1) from None
        if not isinstance(content, dict):
            found = "an empty file" if content is None else f"a {type(content).__name__}"
            logger.error("The job configuration must be a mapping of keys, got %s: %s", found, config_file)
            raise SystemExit(1)
        config.update(content)

    if args.save_config:
        save_path = Path(args.save_config).resolve()
        save_path.parent.mkdir(parents=True, exist_ok=True)
        with save_path.open("w") as stream:
            yaml.safe_dump(config, stream)

    try:
        run(config)
    except ValidationError as error:
        if error.title != JobConfig.__name__:
            raise
        logger.error("The job configuration is refused:\n%s", config_errors(error))
        raise SystemExit(1) from None


def config_errors(error: ValidationError) -> str:
    """The reasons a job configuration is refused, without pydantic's technical details.

    One entry per error: where it is in the configuration, then the message,
    without the error type, the input dump and the documentation link that
    pydantic adds.

    Args:
        error: The error raised when validating the configuration.

    Returns:
        The reasons, one entry per error, as text.
    """
    entries = []
    for problem in error.errors():
        where = ".".join(str(part) for part in problem["loc"]) or "configuration"
        message = problem["msg"].removeprefix("Value error, ")
        # The details end the line; the input they quote may itself hold brackets.
        lines = [re.sub(r" \[type=.*\]$", "", line) for line in message.splitlines()]
        message = "\n".join(line for line in lines if not line.strip().startswith("For further information"))
        entries.append(f"{where}: {message}")
    return "\n".join(entries)


def _resolve_compute_config(validated: JobConfig) -> dict[str, Any]:
    """Resolve the compute settings, providing defaults when not specified.

    Args:
        validated: The validated job configuration.

    Returns:
        The compute settings as a dict.
    """
    compute = validated.compute
    return {
        "seed": compute.seed if compute else 42,
        "log_level": compute.log_level if compute else "warning",
        "max_memory": compute.max_memory if compute else None,
        "device": compute.device if compute else "auto",
        "progress_bar": compute.progress_bar if compute else True,
        "threads": compute.threads if compute else 4,
    }


@contextmanager
def _reading_threads(threads: int) -> Iterator[None]:
    """Give pyarrow this many threads, then put the previous number back.

    A pyarrow read only takes threads on or off; their number is the size of a
    pool shared by the whole process.

    Args:
        threads: The number of threads.

    Yields:
        Nothing; the number holds inside the ``with`` block.
    """
    previous = pa.cpu_count()
    pa.set_cpu_count(threads)
    try:
        yield
    finally:
        pa.set_cpu_count(previous)


def _warn_unused_errors(errors: ErrorsConfig, sections: set[str]) -> None:
    """Warn about an ``errors`` section that no loader of the job uses.

    Args:
        errors: The merged error policy.
        sections: The sections the loaders use.
    """
    for section, data in (("images", "images"), ("timeseries", "time series")):
        if getattr(errors, section) is not None and section not in sections:
            used = " and ".join(f"errors.{name}" for name in sorted(sections))
            logger.warning("errors.%s has no effect: no loader reads %s. This job uses %s.", section, data, used)


def _build_writers(
    validated: JobConfig,
    outputs_registry: dict[str, Any],
) -> tuple[Any | None, Any | None]:
    """Build the payload and ledger writers from the outputs config.

    Args:
        validated: The validated job configuration.
        outputs_registry: The registered ``kcai_data_sampling.outputwriter``
            plugins.

    Returns:
        A ``(payload_writer, ledger_writer)`` tuple; each may be ``None``.

    Raises:
        ValueError: If ``outputs.payload_format`` names no registered writer.
            A missing default ``images`` writer only warns (trace-only run).
    """
    outputs = validated.operations.outputs

    ledger_writer = None
    if "parquet" in outputs_registry:
        ledger_writer = outputs_registry["parquet"](
            name="ledger",
            config={"path_pattern": outputs.path, "flush_batch_size": outputs.flush_batch_size},
        )
    else:
        logger.warning("Output writer type 'parquet' not found in the registry; no ledger is written.")

    payload_writer = None
    payload_format = outputs.payload_format
    if payload_format in outputs_registry:
        payload_writer = outputs_registry[payload_format](
            name=payload_format,
            config={
                "samples_dir": outputs.samples_dir,
                "write_samples": outputs.write_samples,
                "flush_batch_size": outputs.flush_batch_size,
                "png_compression": outputs.png_compression,
                "write_threads": outputs.write_threads,
            },
        )
    elif payload_format == "images":
        logger.warning("Output writer type 'images' not found in the registry; trace-only run.")
    else:
        raise ValueError(f"unknown payload_format {payload_format!r}; registered writers: {sorted(outputs_registry)}")

    return payload_writer, ledger_writer


def _available_models(models: dict[str, Any]) -> str:
    """The declared ``models:`` names, sorted, or ``'none declared'`` when empty.

    Args:
        models: The built model instances, keyed by their ``models:`` names.

    Returns:
        The comma-joined names, or ``'none declared'``.
    """
    return ", ".join(sorted(models)) or "none declared"


def _resolve_device(device: str) -> str:
    """Resolve ``compute.device`` to the device the models run on.

    torch is imported here only, so a job without a device-aware model never
    needs it. Without torch, ``auto`` means cpu and an explicit device is
    left for the model's own framework to accept or refuse.

    Args:
        device: The configured device: ``auto``, ``cpu`` or ``cuda``.

    Returns:
        ``"cpu"`` or ``"cuda"``.

    Raises:
        ValueError: If ``cuda`` is asked for and torch finds no GPU.
    """
    if device == "cpu":
        return device
    if importlib.util.find_spec("torch") is None:
        return "cpu" if device == "auto" else device
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if device == "cuda":
        raise ValueError(
            "compute.device is 'cuda' but torch finds no GPU: use 'cpu' or 'auto', or install a CUDA build of torch."
        )
    return "cpu"


def _device_kwargs(name: str, factory: Callable[..., Any], params: dict[str, Any], device: str) -> dict[str, str]:
    """The ``device`` argument of a model's constructor, when it takes one.

    Args:
        name: The ``models:`` entry name.
        factory: The class or function that builds the model.
        params: The entry's own ``params``; a ``device`` set there wins.
        device: The configured ``compute.device``.

    Returns:
        ``{"device": ...}``, or ``{}`` when the entry sets its own device or
        the constructor has no parameter named ``device``.
    """
    if "device" in params:
        return {}
    try:
        accepted = "device" in inspect.signature(factory).parameters
    except (TypeError, ValueError):  # no readable signature (compiled code)
        accepted = False
    if accepted:
        return {"device": _resolve_device(device)}
    if device == "cuda":
        logger.warning("model %r takes no 'device' argument: compute.device 'cuda' is not applied to it.", name)
    return {}


def _build_model(name: str, ref: Any, registry: dict[str, Any], device: str = "auto") -> Any:
    """Instantiate one ``models:`` entry into an adapter instance.

    ``weights=ref.weights`` is dropped when unset; the plugin's own knobs ride
    along as ``**ref.params``. A ``type: python`` entry sources the user's own
    code instead (its file/module and export were already resolved at config
    load): the exported class or factory function is constructed with the same
    conventions, and an exported instance is used as-is.

    Args:
        name: The ``models:`` entry name.
        ref: The validated model reference.
        registry: The loaded models registry (plugin adapters).
        device: The configured ``compute.device``, handed to a constructor
            that takes a ``device``.

    Returns:
        The adapter instance.

    Raises:
        ValueError: If a model ``type`` is not registered (belt-and-braces:
            config load already refuses unknown types).
    """
    kwargs = {} if ref.weights is None else {"weights": ref.weights}
    if ref.type == "python":
        export = load_model_source(name, ref.path, ref.module, ref.export)
        if inspect.isclass(export) or inspect.isfunction(export):
            return export(**kwargs, **_device_kwargs(name, export, ref.params, device), **ref.params)
        return export
    adapter = registry.get(ref.type)
    if adapter is None:
        raise ValueError(
            f"model {name!r}: unknown type {ref.type!r} (registered models: {', '.join(sorted(registry)) or 'none'})"
        )
    return adapter(**kwargs, **_device_kwargs(name, adapter, ref.params, device), **ref.params)


def _build_models(validated: JobConfig, device: str = "auto") -> dict[str, Any]:
    """Instantiate the named ``models:`` references into a name→adapter map.

    Each reference is ``{type, weights, params, channels}``: the adapter class
    comes from the loaded models registry and is constructed with
    ``weights=ref.weights`` (dropped when unset) plus ``**ref.params`` — the
    plugin's own knobs. The optional ``channels`` override is enforced at
    config load (``ModelRefConfig`` refuses a conflict with the adapter's
    declared count) and by the adapter at run time against the actual batch.

    A ``type: python`` reference names the user's own source instead (its
    file/module and export were already resolved at config load); see
    :func:`_build_model`.

    Args:
        validated: The validated job configuration.
        device: The configured ``compute.device``.

    Returns:
        A mapping of model names (as referenced by transformations) to adapter
        instances; empty when no ``models:`` section is present.
    """
    if validated.models is None:
        return {}
    registry = PluginLoadedRegistry.get_models_registry()
    return {name: _build_model(name, ref, registry, device) for name, ref in validated.models.models.items()}


_SLOT_BY_ROLE = {"tool": "tool_model", "target": "target_model"}

#: Config keys split off before the resolved algorithm parameters reach the
#: transformation; they are the base schema's, not the algorithm's.
_EXCLUDED_PARAMS = ("name", "type", "seed", "storage", "columns")


def _bind_role_model(entry: Any, role: str | None, models: dict[str, Any]) -> dict[str, Any]:
    """Resolve a transformation's model role to its adapter instance.

    A model-bearing algorithm (``tool``/``target`` role) references its model
    by name in the config; the name is checked against the built ``models``
    map and the adapter instance lands under the base class's slot key, so the
    base class's slot/exactly-one checks run as usual.

    Args:
        entry: The validated transformation entry.
        role: The algorithm's model role (``tool``/``target``), or ``None``.
        models: The built model instances, keyed by their ``models:`` names.

    Returns:
        The ``{slot: adapter}`` params to inject, or ``{}`` when the algorithm
        carries no model role.

    Raises:
        ValueError: If the algorithm names an unknown model, or omits the
            model name outright.
    """
    if role is None:
        return {}
    slot = _SLOT_BY_ROLE[role]
    name = getattr(entry, slot, None)
    if name is None:
        raise ValueError(
            f"{entry.type!r} needs a model ({role} role): set '{slot}:' in the "
            f"transformation config to a name from the models: section "
            f"({_available_models(models)})"
        )
    model = models.get(name)
    if model is None:
        raise ValueError(
            f"{entry.type!r}: unknown {slot} model {name!r} (models: section names: {_available_models(models)})"
        )
    return {slot: model}


def _build_transformations(
    validated: JobConfig,
    transformations_registry: dict[str, Any],
    models: dict[str, Any],
) -> list[Any]:
    """Instantiate the transformations for the interface.

    Each validated entry is its algorithm's own config instance; the extra
    config keys (``name``, ``type``, ``seed``, ``storage``, ``columns``) are
    split off and only the resolved algorithm parameters reach the
    transformation. An algorithm with a model role (``tool``/``target``)
    references its model by name; the name is resolved against the built
    ``models`` map (see :func:`_bind_role_model`).

    Args:
        validated: The validated job configuration.
        transformations_registry: The registered transformations.
        models: The built model instances, keyed by their ``models:`` names.

    Returns:
        A list of transformation instances, one per configured entry.
    """
    instances: list[Any] = []
    for raw_entry in validated.operations.transformations:
        entry = raw_entry
        algorithm = transformations_registry[entry.type]
        dumped = entry.model_dump()
        params = {k: v for k, v in dumped.items() if k not in _EXCLUDED_PARAMS}
        params.update(_bind_role_model(entry, getattr(algorithm, "model_role", None), models))
        instances.append(algorithm(config={"seed": dumped.get("seed"), **params}))
    return instances


def run(config: dict[str, Any]) -> dict[str, int]:
    """Execute a job from a validated configuration dictionary.

    Args:
        config: The job configuration.

    Returns:
        The per-selection output row counts.

    Raises:
        ValueError: If the configuration is empty or invalid.
    """
    if not config:
        raise ValueError("Job requires a configuration dictionary.")

    validated = JobConfig.model_validate(config)

    dataloaders_registry = PluginLoadedRegistry.get_dataloaders_registry()
    outputs_registry = PluginLoadedRegistry.get_outputwriter_registry()
    transformations_registry = get_transformations_registry()

    compute = _resolve_compute_config(validated)
    if compute["log_level"]:
        logging.basicConfig(level=getattr(logging, compute["log_level"].upper()))

    errors = merge_errors(validated.errors, validated.operations.errors)

    dataloaders: dict[str, Any] = {}
    for raw_loader_cfg in validated.dataloaders.loaders:
        loader_cfg = raw_loader_cfg
        loader_cls = dataloaders_registry.get(loader_cfg.type)
        if loader_cls is None:
            raise ValueError(f"unknown dataloader type {loader_cfg.type!r}")
        dataloaders[loader_cfg.name] = loader_cls(
            name=loader_cfg.name,
            config=loader_cfg,
            errors=errors.actions(errors_section(loader_cls)),
            threads=compute["threads"],
        )
    _warn_unused_errors(errors, {errors_section(loader) for loader in dataloaders.values()})

    payload_writer, ledger_writer = _build_writers(validated, outputs_registry)
    models = _build_models(validated, compute["device"])
    transformations = _build_transformations(validated, transformations_registry, models)

    job = SamplingJob(
        dataloaders=dataloaders,
        transformations=transformations,
        payload_writer=payload_writer,
        ledger_writer=ledger_writer,
        errors=errors,
        progress_bar=compute["progress_bar"],
        transform_batch_size=validated.operations.transform_batch_size,
        include_columns=validated.operations.outputs.include,
        exclude_columns=validated.operations.outputs.exclude,
    )

    with _reading_threads(compute["threads"]):
        return job.run()


if __name__ == "__main__":
    execute()
