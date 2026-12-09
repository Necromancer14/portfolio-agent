from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import BaseModel


class FakeReply(BaseModel):
    """One scripted reply: the text and the token counts it reports."""

    text: str
    tokens_in: int = 0
    tokens_out: int = 0


class FakeChatModel(BaseChatModel):
    """Chat model for tests: returns scripted replies in order, never calls a network."""

    script: list[FakeReply]
    calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "fake-chat-model"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        if self.calls >= len(self.script):
            raise AssertionError(f"FakeChatModel script exhausted after {self.calls} call(s)")
        reply = self.script[self.calls]
        self.calls += 1
        message = AIMessage(
            content=reply.text,
            usage_metadata={
                "input_tokens": reply.tokens_in,
                "output_tokens": reply.tokens_out,
                "total_tokens": reply.tokens_in + reply.tokens_out,
            },
        )
        return ChatResult(generations=[ChatGeneration(message=message)])


class FakeEmbedder:
    """Deterministic bag-of-words embeddings: texts sharing words are similar, unrelated
    texts are near-orthogonal. No network."""

    model_id = "fake-embed"
    dim = 256

    def __init__(self) -> None:
        self.document_calls: list[list[str]] = []
        self.query_calls: list[str] = []

    def _vec(self, text: str) -> list[float]:
        import hashlib
        import re

        v = [0.0] * self.dim
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            if len(word) > 3:
                v[int(hashlib.sha256(word.encode()).hexdigest(), 16) % self.dim] += 1.0
        return v

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.document_calls.append(list(texts))
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        self.query_calls.append(text)
        return self._vec(text)
