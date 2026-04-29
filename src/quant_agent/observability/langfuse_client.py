"""Langfuse trace client. No-op when credentials are absent."""

from __future__ import annotations

from typing import Any

import structlog

from quant_agent.config import get_settings

logger = structlog.get_logger(__name__)


class _NoOpTrace:
    """Fallback trace object used when Langfuse is not configured."""

    def span(self, **_: Any) -> _NoOpTrace:
        return self

    def event(self, **_: Any) -> None:
        return None

    def update(self, **_: Any) -> None:
        return None

    def end(self, **_: Any) -> None:
        return None


def get_langfuse() -> Any:
    """Return a Langfuse client, or `None` if disabled."""
    settings = get_settings()
    if not settings.langfuse_enabled:
        return None
    try:
        from langfuse import Langfuse

        return Langfuse(
            public_key=settings.langfuse_public_key,
            secret_key=settings.langfuse_secret_key,
            host=settings.langfuse_host,
        )
    except Exception as exc:
        logger.warning("langfuse_init_failed", error=str(exc))
        return None


def trace(name: str, **metadata: Any) -> Any:
    """Create a top-level trace for a request."""
    client = get_langfuse()
    if client is None:
        return _NoOpTrace()
    return client.trace(name=name, metadata=metadata)
