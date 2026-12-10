"""Eval-only retry for the job match evals (like T3.9): Gemini sometimes answers 503 "high
demand" mid-run. Each model call is retried on a 5xx, waiting 20 s then 40 s (3 tries). The
app's own handling is Module 8 (error event) and Module 11 (Groq fallback)."""

import time
from collections.abc import Callable
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.runnables import Runnable, RunnableLambda

from app.api.chat import provider_status

RETRY_WAITS_S = (20.0, 40.0)


def is_server_error(exc: BaseException) -> bool:
    status = provider_status(exc)
    return status is not None and status >= 500


class RetryingModel:
    """Wraps a chat model for JobMatchAgent, which only calls `with_structured_output(...)`.
    The returned runnable retries that one call, so a failure in call 2 never repeats call 1.
    `retries` counts the retries made."""

    def __init__(
        self,
        model: BaseChatModel,
        waits: tuple[float, ...] = RETRY_WAITS_S,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._model = model
        self._waits = waits
        self._sleep = sleep
        self.retries = 0

    def with_structured_output(self, schema: Any, **kwargs: Any) -> Runnable[Any, Any]:
        inner = self._model.with_structured_output(schema, **kwargs)
        return RunnableLambda(lambda messages: self._call(inner, messages))

    def _call(self, inner: Runnable[Any, Any], messages: Any) -> Any:
        for wait in (*self._waits, None):
            try:
                return inner.invoke(messages)
            except Exception as exc:
                if wait is None or not is_server_error(exc):
                    raise
                self.retries += 1
                self._sleep(wait)
        raise AssertionError("unreachable")
