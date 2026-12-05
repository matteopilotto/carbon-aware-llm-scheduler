"""Mistral chat client over the REST API, traced as a Langfuse generation."""

from __future__ import annotations

import time

import httpx

from .config import settings
from .tracing import observation

API = "https://api.mistral.ai/v1/chat/completions"


class MistralLLM:
    def __init__(self) -> None:
        if not settings.mistral_api_key:
            raise RuntimeError("Set MISTRAL_API_KEY in .env to run the agents.")
        self._client = httpx.Client(timeout=180, headers={"Authorization": f"Bearer {settings.mistral_api_key}"})

    def chat(self, agent: str, model: str, messages: list[dict], tools: list[dict] | None = None,
             json_mode: bool = False) -> dict:
        """Return {'message', 'tokens_in', 'tokens_out', 'latency_ms', 'model'}."""
        body: dict = {"model": model, "messages": messages, "temperature": 0.1}
        if tools:
            body["tools"], body["tool_choice"] = tools, "auto"
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        with observation(f"{agent}.llm", as_type="generation", model=model, input=messages) as gen:
            started = time.time()
            for attempt in range(4):
                resp = self._client.post(API, json=body)
                if resp.status_code in (429, 500, 502, 503):
                    time.sleep(2 * (attempt + 1))
                    continue
                break
            if resp.status_code != 200:
                raise RuntimeError(f"Mistral {resp.status_code}: {resp.text[:400]}")
            data = resp.json()
            message = data["choices"][0]["message"]
            usage = data.get("usage", {})
            tin, tout = int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))
            update = {"output": message, "usage_details": {"input": tin, "output": tout}}
            cost = run_cost(tin, tout)
            if cost is not None:
                update["cost_details"] = {"total": cost}
            gen.update(**update)
        return {"message": message, "tokens_in": tin, "tokens_out": tout,
                "latency_ms": int(1000 * (time.time() - started)), "model": data.get("model", model)}


def run_cost(tokens_in: int, tokens_out: int) -> float | None:
    """Cost from the per-million prices in .env, or None when they are not set."""
    if not settings.price_in_per_m or not settings.price_out_per_m:
        return None
    return tokens_in / 1e6 * float(settings.price_in_per_m) + tokens_out / 1e6 * float(settings.price_out_per_m)
