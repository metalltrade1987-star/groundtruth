"""OpenAI-совместимый LLM-клиент (Strata / Ollama / любой) + FakeLLM для тестов и CI."""
from __future__ import annotations

import re
import time

import httpx


class LLMClient:
    def __init__(self, base_url: str, model: str, api_key: str = "local", timeout: float = 300.0):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout

    def chat(self, messages: list[dict], temperature: float = 0.0) -> dict:
        t0 = time.monotonic()
        r = httpx.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={"model": self.model, "messages": messages, "temperature": temperature, "stream": False},
            timeout=self.timeout,
        )
        r.raise_for_status()
        data = r.json()
        usage = data.get("usage") or {}
        return {
            "text": data["choices"][0]["message"]["content"],
            "tokens": usage.get("total_tokens"),
            "latency_ms": int((time.monotonic() - t0) * 1000),
        }

    def health(self) -> bool:
        try:
            r = httpx.get(f"{self.base_url}/models", timeout=5)
            return r.status_code == 200
        except Exception:
            return False


class FakeLLM:
    """Детерминированный LLM для тестов/CI:
    - судья (eval faithfulness) -> 1
    - rerank -> номера по порядку
    - RAG-запрос -> экстрактивный ответ из контекста (гарантированно содержит ключевые слова)
    """

    def chat(self, messages: list[dict], temperature: float = 0.0) -> dict:
        prompt = messages[-1]["content"]
        if "судья" in prompt.lower() or "judge" in prompt.lower():
            return {"text": "1", "tokens": 10, "latency_ms": 1}
        if "ТОЛЬКО номера" in prompt:
            n = len(re.findall(r"^\[\d+\]", prompt, re.M))
            return {"text": ", ".join(str(i) for i in range(1, n + 1)), "tokens": 10, "latency_ms": 1}
        # экстрактивный ответ: склеиваем сниппеты контекста
        snippets = re.findall(r"^\[\d+\][^\n]*", prompt, re.M)
        text = " ".join(s[4:].strip() for s in snippets[:2]) or "Не нашёл информации в контексте."
        return {"text": f"[1] {text}", "tokens": 50, "latency_ms": 1}

    def health(self) -> bool:
        return True
