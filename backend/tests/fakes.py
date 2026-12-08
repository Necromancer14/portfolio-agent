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
