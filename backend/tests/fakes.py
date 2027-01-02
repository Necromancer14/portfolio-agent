from collections.abc import Callable, Sequence
from typing import Any, cast

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import LanguageModelInput
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field, ValidationError

from app.retrieval.chunk import Chunk
from app.retrieval.fuse import Retrieval


class FakeReply(BaseModel):
    """One scripted reply: the text, the tool calls it asks for ({"name", "args"}) and the
    token counts it reports."""

    text: str = ""
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    tokens_in: int = 0
    tokens_out: int = 0


class FakeChatModel(BaseChatModel):
    """Chat model for tests: returns scripted replies in order, never calls a network.
    `inputs` holds the messages of every call; `bound_tools` the tool names last bound."""

    script: list[FakeReply]
    calls: int = 0
    inputs: list[list[BaseMessage]] = Field(default_factory=list)
    bound_tools: list[str] = Field(default_factory=list)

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
        self.inputs.append(list(messages))
        message = AIMessage(
            content=reply.text,
            tool_calls=[
                {"name": c["name"], "args": c.get("args", {}), "id": f"call-{self.calls}-{i}"}
                for i, c in enumerate(reply.tool_calls)
            ],
            usage_metadata={
                "input_tokens": reply.tokens_in,
                "output_tokens": reply.tokens_out,
                "total_tokens": reply.tokens_in + reply.tokens_out,
            },
        )
        return ChatResult(generations=[ChatGeneration(message=message)])

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Callable[..., Any] | BaseTool],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, AIMessage]:
        """Record the tool names; the scripted replies decide which tools are called."""
        self.bound_tools = [t.name if isinstance(t, BaseTool) else str(t) for t in tools]
        return cast(Runnable[LanguageModelInput, AIMessage], self)

    def with_structured_output(
        self,
        schema: dict[str, Any] | type,
        *,
        include_raw: bool = False,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, dict[str, Any] | BaseModel]:
        """Parse the scripted reply text as JSON into `schema`. With include_raw, return the
        dict langchain-core returns: {"raw": AIMessage, "parsed": model | None,
        "parsing_error": exception | None}."""
        if not (isinstance(schema, type) and issubclass(schema, BaseModel)):
            raise TypeError("FakeChatModel structured output takes a Pydantic model class")
        model_cls = schema

        def run(messages: LanguageModelInput) -> dict[str, Any] | BaseModel:
            raw = self.invoke(messages)
            try:
                parsed: BaseModel | None = model_cls.model_validate_json(str(raw.content))
                error: Exception | None = None
            except ValidationError as exc:
                if not include_raw:
                    raise
                parsed, error = None, exc
            if include_raw:
                return {"raw": raw, "parsed": parsed, "parsing_error": error}
            assert parsed is not None
            return parsed

        return RunnableLambda(run)


def make_graph(
    model: BaseChatModel,
    *,
    config_path: Any = None,
    retriever: Any = None,
    budget: Any = None,
    tools: dict[str, BaseTool] | None = None,
    max_tool_calls: int = 3,
    checkpointer: Any = None,
    saved: Any = None,
) -> Any:
    """The supervisor graph with fakes: `model` serves every model call (router and agents),
    an in-memory checkpointer unless one is given, the real agents.yaml unless a path is given."""
    import sqlite3

    from app.agents.saved import SavedAnswers
    from app.graph.harness import Deps, load_agents
    from app.graph.state import make_checkpointer
    from app.graph.supervisor import build_graph

    config = load_agents(config_path, max_tool_calls)
    deps = Deps(
        model_for=lambda limits: model,
        retriever=retriever if retriever is not None else FakeRetriever([]),
        budget=budget,
        saved=saved if saved is not None else SavedAnswers(),
        tools=tools or {},
        max_tool_calls=max_tool_calls,
    )
    if checkpointer is None:
        checkpointer = make_checkpointer(sqlite3.connect(":memory:", check_same_thread=False))
    return build_graph(config, deps, checkpointer)


# A made-up private name standing in for the real BLOCKLIST in /chat tests.
TEST_PRIVATE_NAME = "Zorblax Mutual"


def make_chat_app(
    model: BaseChatModel,
    chunks: list[Chunk],
    config_path: Any = None,
    saved: Any = None,
    budget: Any = None,
) -> Any:
    """The FastAPI app without its lifespan: graph, chunk lookup and guards injected, so
    /chat runs on fakes (no index, no network)."""
    from app.graph.harness import load_agents
    from app.guards.input import InputGuard, RateLimiter, SessionTurns
    from app.guards.output import OutputGuard, load_prompt_texts
    from app.guards.topics import OffLimits, about_maaz_off_limits
    from app.main import create_app
    from app.retrieval.blocklist import Blocklist

    config = load_agents(config_path, 3)
    blocklist = Blocklist([TEST_PRIVATE_NAME])
    app = create_app()
    app.state.graph = make_graph(model, config_path=config_path, retriever=FakeRetriever(chunks),
                                 saved=saved, budget=budget)
    app.state.chunk_lookup = {c.id: c for c in chunks}.get
    app.state.off_limits = OffLimits(blocklist, config.rules)
    app.state.output_guard = OutputGuard(
        load_prompt_texts(config), blocklist, {"jobmatch": about_maaz_off_limits}
    )
    engine = memory_engine()  # generous limits: the limit tests inject their own guard
    app.state.input_guard = InputGuard(RateLimiter(engine, 10_000), SessionTurns(engine, 10_000))
    return app


def memory_engine() -> Any:
    """One shared in-memory SQLite database across TestClient's worker threads."""
    from sqlalchemy import create_engine
    from sqlalchemy.pool import StaticPool

    return create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )


class FakeRetriever:
    """Returns the same chunks for every question and counts calls. No index, no network."""

    def __init__(self, chunks: list[Chunk], best_cosine: float = 0.9) -> None:
        self.chunks = chunks
        self.best_cosine = best_cosine
        self.calls: list[str] = []

    def retrieve(self, question: str) -> Retrieval:
        self.calls.append(question)
        if not self.chunks:
            return Retrieval([], 0.0)
        return Retrieval(list(self.chunks), self.best_cosine)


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
