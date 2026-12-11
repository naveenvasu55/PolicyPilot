"""Settings: env handling that has caused real bugs."""

import pytest
from pydantic import ValidationError

from core.settings import Settings


def test_blank_env_value_means_not_set(monkeypatch):
    # Regression: "API_KEY=" in .env used to switch auth ON with an empty key
    monkeypatch.setenv("API_KEY", "")
    assert Settings(_env_file=None).api_key is None


def test_env_value_is_read_and_secret_is_hidden(monkeypatch):
    monkeypatch.setenv("API_KEY", "secret-123")
    s = Settings(_env_file=None)
    assert s.api_key.get_secret_value() == "secret-123"
    assert "secret-123" not in repr(s)          # SecretStr never prints the value


def test_ui_backend_only_accepts_known_modes(monkeypatch):
    monkeypatch.setenv("UI_BACKEND", "cloud")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_question_cap_has_sane_bounds(monkeypatch):
    monkeypatch.setenv("MAX_QUESTIONS_PER_SESSION", "0")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)
