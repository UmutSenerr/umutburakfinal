import pytest

from src.api import main  # noqa: F401  (loads .env, so the key can be removed below)


@pytest.fixture(autouse=True)
def no_cloud(monkeypatch):
    """Tests never use the real key, even when .env has one."""
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
