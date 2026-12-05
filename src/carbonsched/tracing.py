"""Langfuse tracing. With no Langfuse keys, every helper is a no-op so the pipeline still runs."""

from __future__ import annotations

import functools
from contextlib import contextmanager

from .config import settings

ENABLED = bool(settings.langfuse_public_key and settings.langfuse_secret_key)


def client():
    if not ENABLED:
        return None
    from langfuse import get_client

    return get_client()


class _Noop:
    def update(self, **_):
        return None


@contextmanager
def observation(name: str, as_type: str = "span", **kwargs):
    """Context manager around Langfuse's start_as_current_observation."""
    lf = client()
    if lf is None:
        yield _Noop()
        return
    with lf.start_as_current_observation(name=name, as_type=as_type, **kwargs) as obs:
        yield obs


def observe_span(name: str, as_type: str = "span"):
    """Decorator: trace a function call, recording keyword arguments and a dict result."""

    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            if not ENABLED:
                return fn(*args, **kwargs)
            safe = {k: (v if isinstance(v, (str, int, float, bool, list, dict, type(None))) else str(v))
                    for k, v in kwargs.items()}
            with observation(name, as_type=as_type, input=safe) as obs:
                result = fn(*args, **kwargs)
                if isinstance(result, (dict, str, int, float, list)):
                    obs.update(output=result)
                return result

        return wrapper

    return deco


def trace_id() -> str:
    lf = client()
    return (lf.get_current_trace_id() or "") if lf else ""


def trace_url(tid: str | None = None) -> str:
    lf = client()
    if not lf:
        return ""
    return lf.get_trace_url(trace_id=tid) or ""


def score_trace(name: str, value: float | str, comment: str = "", tid: str | None = None) -> None:
    lf = client()
    if not lf:
        return
    if tid:
        lf.create_score(name=name, value=value, trace_id=tid, comment=comment or None)
    else:
        lf.score_current_trace(name=name, value=value, comment=comment or None)


def flush() -> None:
    lf = client()
    if lf:
        lf.flush()
