"""Tests for the Strix Abliterated Edition defaults."""

from __future__ import annotations

import pytest

from strix.config.models import model_supports_images, resolve_api_type
from strix.config.settings import (
    ABLITERATED_API_BASE,
    DEFAULT_ABLITERATED_MODEL,
    LlmSettings,
    Settings,
)


_ENV_VARS = (
    "STRIX_LLM",
    "ABLITERATED_API_KEY",
    "ABLITERATED_API_BASE",
    "LLM_API_KEY",
    "OPENAI_API_KEY",
    "LLM_API_BASE",
    "OPENAI_API_BASE",
    "OPENAI_BASE_URL",
    "LITELLM_BASE_URL",
    "OLLAMA_API_BASE",
    "STRIX_LLM_INPUT_COST_PER_MTOK",
    "STRIX_LLM_OUTPUT_COST_PER_MTOK",
    "STRIX_LLM_CACHED_INPUT_COST_PER_MTOK",
)


@pytest.fixture(autouse=True)
def _clean_llm_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _ENV_VARS:
        monkeypatch.delenv(name, raising=False)


def test_defaults_point_at_abliteratedai() -> None:
    llm = Settings().llm
    assert llm.model == DEFAULT_ABLITERATED_MODEL
    assert llm.api_base == ABLITERATED_API_BASE
    assert (llm.input_cost_per_mtok, llm.output_cost_per_mtok, llm.cached_input_cost_per_mtok) == (
        0.10,
        0.60,
        0.039,
    )


def test_abliterated_key_is_preferred_over_generic_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ABLITERATED_API_KEY", "our-key")
    monkeypatch.setenv("LLM_API_KEY", "generic-key")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    llm = LlmSettings()
    assert llm.api_key == "our-key"


@pytest.mark.parametrize("model", ["openai/glm-5.4-abliterated", "Qwen4-35b-abliterated"])
def test_other_abliterated_models_route_to_our_endpoint(
    monkeypatch: pytest.MonkeyPatch, model: str
) -> None:
    monkeypatch.setenv("STRIX_LLM", model)
    llm = LlmSettings()
    assert llm.api_base == ABLITERATED_API_BASE
    assert llm.input_cost_per_mtok is not None
    assert llm.output_cost_per_mtok is not None


def test_explicit_upstream_model_keeps_upstream_routing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STRIX_LLM", "openrouter/z-ai/glm-5.3")
    monkeypatch.setenv("LLM_API_KEY", "generic-key")
    llm = LlmSettings()
    assert llm.model == "openrouter/z-ai/glm-5.3"
    assert llm.api_key == "generic-key"
    assert llm.api_base is None
    assert llm.input_cost_per_mtok is None


def test_custom_base_and_prices_win(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_API_BASE", "https://gateway.example/v1")
    monkeypatch.setenv("STRIX_LLM_INPUT_COST_PER_MTOK", "0.5")
    llm = LlmSettings()
    assert llm.api_base == "https://gateway.example/v1"
    assert llm.input_cost_per_mtok == 0.5
    assert llm.output_cost_per_mtok == 0.60


def test_abliterated_models_are_text_only_and_use_chat_completions() -> None:
    settings = Settings()
    assert model_supports_images(DEFAULT_ABLITERATED_MODEL) is False
    assert resolve_api_type(DEFAULT_ABLITERATED_MODEL, settings) == "chat_completions"
