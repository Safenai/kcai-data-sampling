"""The job CLI (``kcai-data-sampling-job``): argument handling and guards.

The surface: ``parse_args`` understands ``-p``/``--process-config``;
``execute`` runs each YAML with a mocked ``run`` and honors ``--save-config``;
a YAML parse error, a missing config file or a refused configuration is
logged and exits with code 1, without a traceback; ``run`` itself guards the empty config and the registry-resolved
dataloader/transformation types with the registered ``ValueError``s.
"""

from pathlib import Path

from kcai_data_sampling_job import cli as job_cli
from kcai_data_sampling_job.cli import execute, parse_args, run
from pydantic import ValidationError
import pytest
import yaml

from tests.e2e.fixtures.configs import write_yaml
from tests.utils.configs import build_config, build_loader


def test_parse_args_accepts_short_and_long_config_flags() -> None:
    """``-p`` and ``--process-config`` both populate ``process_config``.

    The short form takes several files; the long form mirrors it — the two
    spellings a user meets in the README behave identically.
    """
    short = parse_args(["-p", "a.yaml", "b.yaml"])
    assert short.process_config == ["a.yaml", "b.yaml"]
    long = parse_args(["--process-config", "a.yaml", "b.yaml"])
    assert long.process_config == ["a.yaml", "b.yaml"]


def test_parse_args_requires_a_config() -> None:
    """A call without ``-p`` terminates with the parser's usage error."""
    with pytest.raises(SystemExit):
        parse_args([])


def test_execute_runs_the_config_with_a_mocked_run(monkeypatch, tmp_path: Path) -> None:
    """``execute(["-p", valid])`` loads the YAML and hands it to ``run``.

    The config dict the mocked ``run`` receives is exactly the YAML that was
    written — the CLI's only job is to turn the file into a dict.
    """
    config_path = write_yaml(tmp_path / "cfg.yaml", {"compute": {"progress_bar": False}})
    received: dict = {}

    def fake_run(config: dict):
        received.update(config)

    monkeypatch.setattr(job_cli, "run", fake_run)

    execute(["-p", str(config_path)])
    assert received == {"compute": {"progress_bar": False}}


def test_execute_save_config_writes_the_resolved_config(monkeypatch, tmp_path: Path) -> None:
    """``--save-config`` dumps the parsed config to disk untouched.

    The resolved configuration file (what a later ``-p`` would consume) is
    written even though ``run`` is mocked away.
    """
    config_path = write_yaml(tmp_path / "cfg.yaml", {"compute": {"progress_bar": False}})
    save_path = tmp_path / "out" / "resolved.yaml"

    monkeypatch.setattr(job_cli, "run", lambda config: None)
    execute(["-p", str(config_path), "--save-config", str(save_path)])

    assert yaml.safe_load(save_path.read_text()) == {"compute": {"progress_bar": False}}


def test_execute_exits_on_a_missing_config_file(monkeypatch, tmp_path: Path, caplog) -> None:
    """A nonexistent config file is logged and exits with code 1, before ``run``.

    The CLI reports the missing path without a traceback, and the non-zero exit
    code lets a script or a CI step see the failure.
    """
    calls: list[dict] = []
    monkeypatch.setattr(job_cli, "run", lambda config: calls.append(config))

    with pytest.raises(SystemExit) as exit_info:
        execute(["-p", str(tmp_path / "absent.yaml")])
    assert exit_info.value.code == 1
    assert "Config file does not exist" in caplog.text
    assert calls == []


def test_execute_exits_on_a_yaml_parse_error(monkeypatch, tmp_path: Path, caplog) -> None:
    """A malformed YAML is logged and exits with code 1, without calling ``run``.

    An unclosed bracket parses as a ``YAMLError``; the CLI catches it, prints
    the error, and exits with code 1 — no ``run``, no traceback.
    """
    bad_path = tmp_path / "bad.yaml"
    bad_path.write_text("[[[]\n  still_open\n$%^@#\n")
    calls: list[dict] = []
    monkeypatch.setattr(job_cli, "run", lambda config: calls.append(config))

    with pytest.raises(SystemExit) as exit_info:
        execute(["-p", str(bad_path)])
    assert exit_info.value.code == 1
    assert "Failed to parse job configuration" in caplog.text
    assert calls == []


@pytest.mark.parametrize(
    ("text", "found"),
    [("", "an empty file"), ("# only a comment\n", "an empty file"), ("- a\n- b\n", "a list"), ("job\n", "a str")],
)
def test_execute_exits_on_a_config_that_is_not_a_mapping(
    monkeypatch, tmp_path: Path, caplog, text: str, found: str
) -> None:
    """Valid YAML that is not a mapping is logged and exits with code 1, without calling ``run``."""
    config_path = tmp_path / "cfg.yaml"
    config_path.write_text(text)
    calls: list[dict] = []
    monkeypatch.setattr(job_cli, "run", lambda config: calls.append(config))

    with pytest.raises(SystemExit) as exit_info:
        execute(["-p", str(config_path)])
    assert exit_info.value.code == 1
    assert f"must be a mapping of keys, got {found}" in caplog.text
    assert calls == []


def test_execute_reports_a_refused_config_without_a_traceback(tmp_path: Path, caplog) -> None:
    """A config refused at load exits with code 1 and logs only the reasons.

    ``horizontal_flip`` declares no ``window_consistent``, so requiring it
    refuses the config; the log names the transformation and why, without
    pydantic's error type or documentation link.
    """
    config = build_config(
        loaders=[build_loader(parquet_path="missing.parquet")],
        output_path=str(tmp_path / "ledger.parquet"),
        samples_dir=str(tmp_path / "s"),
        transformations=[{"name": "mirror", "type": "horizontal_flip"}],
    )
    config["operations"]["requires"] = {"properties": {"window_consistent": True}}
    config_path = write_yaml(tmp_path / "cfg.yaml", config)

    with pytest.raises(SystemExit) as exit_info:
        execute(["-p", str(config_path)])

    assert exit_info.value.code == 1
    assert "mirror (horizontal_flip): does not declare 'window_consistent'" in caplog.text
    assert "[type=" not in caplog.text
    assert "For further information" not in caplog.text


def test_execute_strips_pydantic_details_quoting_a_list(tmp_path: Path, caplog) -> None:
    """An input with brackets leaves nothing of pydantic's details in the message."""
    config = {
        "operations": {"requires": {"properties": {"window_consistent": [1, 2]}}, "transformations": []},
    }
    with pytest.raises(SystemExit):
        execute(["-p", str(write_yaml(tmp_path / "cfg.yaml", config))])

    assert "invalid required value [1, 2]" in caplog.text
    assert "Input should be a valid boolean\n" in caplog.text
    assert "input_type" not in caplog.text


def test_run_still_raises_the_validation_error() -> None:
    """``run`` keeps raising for Python callers: only the CLI turns it into a message."""
    with pytest.raises(ValidationError, match="unknown property 'window_consistant'"):
        run({"operations": {"requires": {"properties": {"window_consistant": True}}, "transformations": []}})


def test_run_guards_the_empty_config() -> None:
    """``run({})`` raises kcai's own ValueError, before any validation.

    The guard is ours (not pydantic's): an empty dict is refused loudly.
    """
    with pytest.raises(ValueError, match="requires a configuration"):
        run({})


def test_run_refuses_an_unknown_transformation_type(tmp_path: Path) -> None:
    """An unregistered transformation ``type`` fails with the registered error."""
    config = build_config(
        loaders=[build_loader(parquet_path="missing.parquet")],
        output_path=str(tmp_path / "ledger.parquet"),
        samples_dir=str(tmp_path / "s"),
        transformations=[{"type": "no_such_algorithm"}],
    )
    with pytest.raises(ValueError, match="unknown transformation type 'no_such_algorithm'"):
        run(config)


def test_run_refuses_an_unknown_dataloader_type(tmp_path: Path) -> None:
    """An unregistered dataloader ``type`` fails with the registered error."""
    loader = build_loader(parquet_path="missing.parquet")
    loader["type"] = "csv"
    config = build_config(
        loaders=[loader],
        output_path=str(tmp_path / "ledger.parquet"),
        samples_dir=str(tmp_path / "s"),
    )
    with pytest.raises(ValueError, match="unknown dataloader type 'csv'"):
        run(config)
