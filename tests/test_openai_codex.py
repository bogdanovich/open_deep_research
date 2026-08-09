from pathlib import Path

from open_deep_research.openai_codex import _auth_path


def _clear_auth_environment(monkeypatch):
    for name in (
        "MINTCLAW_OPENAI_AUTH_FILE",
        "OPENAI_CODEX_AUTH_FILE",
        "MINTCLAW_HOME",
    ):
        monkeypatch.delenv(name, raising=False)


def test_auth_path_prefers_explicit_argument(monkeypatch, tmp_path):
    _clear_auth_environment(monkeypatch)
    env_auth = tmp_path / "env-auth.json"
    monkeypatch.setenv("MINTCLAW_OPENAI_AUTH_FILE", str(env_auth))

    explicit = tmp_path / "explicit-auth.json"

    assert _auth_path(str(explicit)) == explicit


def test_auth_path_prefers_mintclaw_auth_environment(monkeypatch, tmp_path):
    _clear_auth_environment(monkeypatch)
    generic_auth = tmp_path / "generic-auth.json"
    mintclaw_auth = tmp_path / "mintclaw-auth.json"
    monkeypatch.setenv("OPENAI_CODEX_AUTH_FILE", str(generic_auth))
    monkeypatch.setenv("MINTCLAW_OPENAI_AUTH_FILE", str(mintclaw_auth))

    assert _auth_path(None) == mintclaw_auth


def test_auth_path_uses_generic_codex_environment(monkeypatch, tmp_path):
    _clear_auth_environment(monkeypatch)
    generic_auth = tmp_path / "generic-auth.json"
    monkeypatch.setenv("OPENAI_CODEX_AUTH_FILE", str(generic_auth))

    assert _auth_path(None) == generic_auth


def test_auth_path_uses_mintclaw_home(monkeypatch, tmp_path):
    _clear_auth_environment(monkeypatch)
    monkeypatch.setenv("MINTCLAW_HOME", str(tmp_path))

    assert _auth_path(None) == tmp_path / "auth.json"


def test_auth_path_defaults_to_mintclaw_directory(monkeypatch, tmp_path):
    _clear_auth_environment(monkeypatch)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    assert _auth_path(None) == tmp_path / ".mintclaw" / "auth.json"
