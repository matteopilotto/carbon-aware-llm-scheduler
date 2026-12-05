"""HTTP client for the hosted Timestral forecast API."""

from __future__ import annotations

import time

import httpx

from .config import QUANTILES, settings


class TimestralError(RuntimeError):
    pass


def forecast(
    series: list[dict],
    horizon: int,
    model: str | None = None,
    quantiles: list[float] | None = None,
    batch_size: int = 32,
) -> tuple[list[dict], dict]:
    """Forecast many series. Each item needs 'id' and 'values' (None = missing).

    Returns (one result per input series in order, usage summed over batches).
    """
    if not settings.timestral_url or not settings.timestral_api_key:
        raise TimestralError("Set TIMESTRAL_URL and TIMESTRAL_API_KEY in .env")
    model = model or settings.timestral_model
    out: list[dict] = []
    usage = {"series": 0, "context_points": 0, "latency_ms": 0, "calls": 0}
    headers = {
        "Authorization": f"Bearer {settings.timestral_api_key}",
        "User-Agent": "carbon-aware-llm-scheduler/0.1",
    }
    with httpx.Client(timeout=300, headers=headers) as client:
        for i in range(0, len(series), batch_size):
            body = {
                "model": model,
                "series": series[i : i + batch_size],
                "horizon": horizon,
                "quantiles": quantiles or QUANTILES,
            }
            for attempt in range(5):
                try:
                    resp = client.post(f"{settings.timestral_url}/v1/forecast", json=body)
                except httpx.TransportError:
                    time.sleep(2 * (attempt + 1))
                    continue
                if resp.status_code in (429, 502, 503, 504):
                    time.sleep(2 * (attempt + 1))
                    continue
                break
            else:
                raise TimestralError("Timestral did not answer after 5 attempts")
            if resp.status_code != 200:
                raise TimestralError(f"Timestral {resp.status_code}: {resp.text[:300]}")
            payload = resp.json()
            data = sorted(payload["data"], key=lambda d: d["index"])
            out.extend(data)
            for k in ("series", "context_points", "latency_ms"):
                usage[k] += payload.get("usage", {}).get(k, 0)
            usage["calls"] += 1
            usage["model"] = payload.get("model", model)
    return out, usage
