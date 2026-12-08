import pytest

from app.main import get_version

FULL_SHA = "0123456789abcdef0123456789abcdef01234567"


def test_git_sha_env_wins_over_render_commit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GIT_SHA", "fromenv")
    monkeypatch.setenv("RENDER_GIT_COMMIT", FULL_SHA)
    assert get_version() == "fromenv"


def test_render_commit_is_cut_to_7_chars(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GIT_SHA", raising=False)
    monkeypatch.setenv("RENDER_GIT_COMMIT", FULL_SHA)
    assert get_version() == "0123456"
