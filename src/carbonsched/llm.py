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
            cost = call_cost(model, tin, tout)
            gen.update(output=message, usage_details={"input": tin, "output": tout},
                       cost_details={"total": cost})
        return {"message": message, "tokens_in": tin, "tokens_out": tout, "cost_usd": cost,
                "latency_ms": int(1000 * (time.time() - started)), "model": data.get("model", model)}


def call_cost(model: str, tokens_in: int, tokens_out: int) -> float:
    """USD for one call, at the orchestrator's or the sub-agents' per-million prices."""
    if model == settings.orchestrator_model:
        price_in, price_out = settings.orchestrator_price_in, settings.orchestrator_price_out
    else:
        price_in, price_out = settings.subagent_price_in, settings.subagent_price_out
    return tokens_in / 1e6 * price_in + tokens_out / 1e6 * price_out
