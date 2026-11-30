"""Shared pytest fixtures. The LLM is mocked, so the tests use no API requests."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from src import config  # noqa: E402
from src.llm import LLMRouter  # noqa: E402


@pytest.fixture
def mock_llm(monkeypatch):
    """Replace the LLM call with a fake answer that cites source [1]. Returns the prompts sent."""
    prompts = []

    def fake_generate(self, prompt, system):
        prompts.append(prompt)
        self.last_provider = "mock"
        return "This is a mock answer based on the context [1]."

    monkeypatch.setattr(LLMRouter, "generate", fake_generate)
    return prompts


@pytest.fixture
def fresh_app(monkeypatch):
    """Clear the cached pipeline so each app test builds it with its own settings."""
    st.cache_resource.clear()
    yield
    st.cache_resource.clear()


@pytest.fixture
def no_api_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(config, "get_gemini_api_key", lambda: None)
    monkeypatch.setattr(config, "LLM_FALLBACKS", [])
