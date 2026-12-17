"""The checkpoint download: a partial file never passes for the checkpoint."""

from pathlib import Path
import urllib.request

import pytest

pytest.importorskip("kcai_data_sampling_lama.api.models.weights")

pytestmark = pytest.mark.lama

from kcai_data_sampling_lama.api.models.weights import fetch  # noqa: E402


def test_an_interrupted_download_is_started_again(tmp_path: Path, monkeypatch) -> None:
    """The first try fails halfway and leaves nothing; the second one downloads the whole file."""
    monkeypatch.setenv("KCAI_WEIGHTS_DIR", str(tmp_path))

    def interrupted(url: str, path: Path) -> None:
        Path(path).write_bytes(b"half")
        raise ConnectionError("cut")

    monkeypatch.setattr(urllib.request, "urlretrieve", interrupted)
    with pytest.raises(ConnectionError, match="cut"):
        fetch("model.pt", "https://example.org/model.pt")
    assert list(tmp_path.iterdir()) == []

    monkeypatch.setattr(urllib.request, "urlretrieve", lambda url, path: Path(path).write_bytes(b"whole file"))
    assert fetch("model.pt", "https://example.org/model.pt").read_bytes() == b"whole file"
    assert [p.name for p in tmp_path.iterdir()] == ["model.pt"]
