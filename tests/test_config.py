from pathlib import Path

from paperfinder.config import ROOT, Settings


def test_settings_defaults_point_inside_the_repo(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    settings = Settings(_env_file=None)
    assert settings.gemini_model == "gemini-3.5-flash-lite"
    assert settings.cache_dir == ROOT / ".cache"
    assert isinstance(settings.data_dir, Path)
