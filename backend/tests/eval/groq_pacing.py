"""Eval-only: which chat model an eval measures. Gemini alone by default (never the fallback, so
a result is always about one model); with --force-groq, Groq for every chat call, paced to stay
under the free plan's per-minute limits. The daily limits are not paced: spread the runs."""

import time
from collections.abc import Callable
from typing import Any, cast

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.runnables import Runnable, RunnableLambda

from app.agents.research import gemini_chat_model, groq_chat_model
from app.config import Settings

TOKENS_PER_MIN = 8000  # free plan, both gpt-oss models (Groq docs, December 2026)
REQUESTS_PER_MIN = 10
WINDOW_S = 60.0
CHARS_PER_TOKEN = 3  # low on purpose, so prompts are over-counted

ModelFactory = Callable[[int | None, float | None], BaseChatModel]  # (output cap, timeout_s)
DEFAULT_OUTPUT_CAP = 2048  # the research agent's, for an eval that sets none


class Pacer:
    """Waits until a call of about `tokens` fits in the last minute's limits. One pacer serves
    every model of a run, because the limits are per account."""

    def __init__(
        self,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._clock = clock
        self._sleep = sleep
        self._calls: list[tuple[float, int]] = []  # (time, tokens)

    def wait(self, tokens: int) -> None:
        tokens = min(tokens, TOKENS_PER_MIN)  # an oversized call waits for an empty minute
        while True:
            now = self._clock()
            self._calls = [c for c in self._calls if now - c[0] < WINDOW_S]
            used = sum(t for _, t in self._calls)
            if used + tokens <= TOKENS_PER_MIN and len(self._calls) < REQUESTS_PER_MIN:
                self._calls.append((now, tokens))
                return
            self._sleep(WINDOW_S - (now - self._calls[0][0]) + 0.1)


class PacedModel:
    """Paces `with_structured_output(...)`, the only call the router, research and jobmatch
    make. Counts the prompt plus the whole output cap, in case Groq reserves the cap."""

    def __init__(self, model: BaseChatModel, output_cap: int, pacer: Pacer) -> None:
        self._model = model
        self._cap = output_cap
        self._pacer = pacer

    def with_structured_output(self, schema: Any, **kwargs: Any) -> Runnable[Any, Any]:
        inner = self._model.with_structured_output(schema, strict=True, **kwargs)

        def run(messages: Any) -> Any:
            prompt = sum(len(str(m.content)) for m in messages) // CHARS_PER_TOKEN
            self._pacer.wait(prompt + self._cap)
            return inner.invoke(messages)

        return RunnableLambda(run)


def eval_chat_model(settings: Settings, force_groq: bool) -> ModelFactory:
    if not force_groq:
        return lambda tokens, timeout: gemini_chat_model(settings, tokens, timeout)
    pacer = Pacer()

    def paced(tokens: int | None, timeout: float | None) -> BaseChatModel:
        cap = tokens or DEFAULT_OUTPUT_CAP
        model = groq_chat_model(settings, cap, timeout)  # raises when Groq is not set up
        return cast(BaseChatModel, PacedModel(model, model.max_tokens or cap, pacer))

    return paced
