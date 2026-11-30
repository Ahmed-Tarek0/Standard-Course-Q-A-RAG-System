"""
LLM providers: gemini (default, needs GEMINI_API_KEY), ollama and huggingface.

LLM_PROVIDER picks the main provider. The ones in LLM_FALLBACKS are only tried
if it fails or is not configured.
"""

import random
import time

import numpy as np
import requests

from src import config

random.seed(42)
np.random.seed(42)


class LLMError(Exception):
    """Raised when a provider cannot answer. kind is "no_key", "quota" or "unavailable"."""

    def __init__(self, message: str, kind: str = "unavailable"):
        super().__init__(message)
        self.kind = kind


class GeminiLLM:
    name = "gemini"

    def __init__(self, model: str = config.GEMINI_MODEL,
                 fallback_model: str | None = config.GEMINI_FALLBACK_MODEL,
                 max_retries: int = 4):
        api_key = config.get_gemini_api_key()
        if not api_key:
            raise LLMError("GEMINI_API_KEY is not set.", kind="no_key")
        from google import genai

        self.client = genai.Client(api_key=api_key)
        self.models = [model] + ([fallback_model] if fallback_model and fallback_model != model else [])
        self.max_retries = max_retries
        self.last_model = None

    @staticmethod
    def _is_retryable(error: Exception) -> bool:
        """429 = rate limit, 500/503 = server busy."""
        code = getattr(error, "code", None) or getattr(error, "status_code", None)
        text = str(error)
        return code in (429, 500, 503) or any(s in text for s in
                                              ("RESOURCE_EXHAUSTED", "UNAVAILABLE", "429", "503"))

    @staticmethod
    def _is_daily_quota(error: Exception) -> bool:
        """A daily quota error, where retrying soon will not help."""
        text = str(error)
        return "PerDay" in text or "per day" in text.lower()

    def _config(self, system: str, with_thinking: bool):
        from google.genai import types

        return types.GenerateContentConfig(
            system_instruction=system,
            temperature=config.LLM_TEMPERATURE,
            max_output_tokens=1024,
            # Some models reject this setting; generate() then retries without it.
            thinking_config=types.ThinkingConfig(thinking_level="low") if with_thinking else None,
        )

    def generate(self, prompt: str, system: str) -> str:
        last_error = None
        for model in self.models:
            with_thinking = True
            for attempt in range(self.max_retries):
                try:
                    response = self.client.models.generate_content(
                        model=model, contents=prompt, config=self._config(system, with_thinking))
                    text = (response.text or "").strip()
                    if not text:
                        raise LLMError("Gemini returned an empty answer.")
                    self.last_model = model
                    return text
                except Exception as error:  # noqa: BLE001
                    last_error = error
                    if "INVALID_ARGUMENT" in str(error) and with_thinking:
                        with_thinking = False
                        continue
                    if not self._is_retryable(error) or self._is_daily_quota(error):
                        break
                    # Backoff: about 2, 4, 8 seconds
                    time.sleep(2 ** (attempt + 1) + random.random())
        if self._is_daily_quota(last_error):
            raise LLMError("The Gemini daily request limit is reached.", kind="quota")
        raise LLMError(f"Gemini request failed: {type(last_error).__name__}: {str(last_error)[:200]}")


class OllamaLLM:
    name = "ollama"

    def __init__(self, model: str = config.OLLAMA_MODEL, url: str = config.OLLAMA_URL):
        self.model = model
        self.url = url.rstrip("/")
        self.last_model = model
        try:
            tags = requests.get(f"{self.url}/api/tags", timeout=3).json()
        except Exception as error:
            raise LLMError(f"Ollama server is not reachable at {self.url}.") from error
        names = [m.get("name", "") for m in tags.get("models", [])]
        if not any(n == model or n.split(":")[0] == model for n in names):
            raise LLMError(f"Ollama model '{model}' is not installed (run: ollama pull {model}).")

    def generate(self, prompt: str, system: str) -> str:
        payload = {
            "model": self.model, "stream": False,
            "options": {"temperature": config.LLM_TEMPERATURE, "seed": 42},
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": prompt}],
        }
        try:
            resp = requests.post(f"{self.url}/api/chat", json=payload, timeout=300)
            resp.raise_for_status()
            return resp.json()["message"]["content"].strip()
        except Exception as error:
            raise LLMError(f"Ollama request failed: {error}") from error


class HuggingFaceLLM:
    name = "huggingface"
    _pipeline = None  # shared, so the model is loaded once

    def __init__(self, model: str = config.HF_MODEL):
        if config.running_on_streamlit_cloud():
            raise LLMError("The local Hugging Face model is disabled on Streamlit Cloud.")
        self.model = model
        self.last_model = model

    def _load(self):
        if HuggingFaceLLM._pipeline is None:
            import torch
            from transformers import pipeline

            torch.manual_seed(42)
            HuggingFaceLLM._pipeline = pipeline("text-generation", model=self.model)
        return HuggingFaceLLM._pipeline

    def generate(self, prompt: str, system: str) -> str:
        try:
            pipe = self._load()
            messages = [{"role": "system", "content": system},
                        {"role": "user", "content": prompt}]
            out = pipe(messages, max_new_tokens=300, do_sample=False)
            return out[0]["generated_text"][-1]["content"].strip()
        except Exception as error:
            raise LLMError(f"Local Hugging Face model failed: {error}") from error


PROVIDERS = {"gemini": GeminiLLM, "ollama": OllamaLLM, "huggingface": HuggingFaceLLM}


class LLMRouter:
    """Try the main provider, then the fallbacks. Remembers which one answered."""

    def __init__(self, provider: str = config.LLM_PROVIDER,
                 fallbacks: list[str] | None = None):
        fallbacks = config.LLM_FALLBACKS if fallbacks is None else fallbacks
        self.order = [provider] + [p for p in fallbacks if p != provider]
        self._instances = {}
        self.last_provider = None
        self.errors = []

    def _get(self, name: str):
        if name not in self._instances:
            if name not in PROVIDERS:
                raise LLMError(f"Unknown LLM provider '{name}'.")
            self._instances[name] = PROVIDERS[name]()
        return self._instances[name]

    def generate(self, prompt: str, system: str) -> str:
        self.errors = []
        kind = None
        for name in self.order:
            try:
                llm = self._get(name)
                answer = llm.generate(prompt, system)
                self.last_provider = f"{name} ({llm.last_model})"
                return answer
            except LLMError as error:
                self.errors.append(f"{name}: {error}")
                kind = kind or error.kind  # the main provider's reason decides the message
        raise LLMError("All LLM providers failed. " + " | ".join(self.errors), kind=kind or "unavailable")
