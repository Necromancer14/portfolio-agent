"""The agent harness: agents.yaml is validated with Pydantic at startup and each entry becomes one
specialist subgraph. Adding an agent is a config change, not new code."""

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml
from langchain_core.language_models import LanguageModelInput
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    ValidationInfo,
    field_validator,
    model_validator,
)

from app.agents.jobmatch import JobMatchAgent
from app.agents.research import (
    CONTACT_URL,
    NO_NAMES,
    AnswerCache,
    ResearchAgent,
    RetrieverLike,
    TraceEvent,
    answered_by,
    history_messages,
)
from app.agents.saved import SavedAnswer, SavedAnswers
from app.budget import BudgetExceeded, BudgetLike
from app.graph.state import RunState, last_turns
from app.retrieval.names import Names

APP_DIR = Path(__file__).resolve().parents[1]
DEFAULT_AGENTS_PATH = APP_DIR / "agents.yaml"

# Tool names come only from the plan's module tool tables. Module 5 (GitHub): list_repos,
# get_readme. Other modules add theirs when they define them.
KNOWN_TOOLS: frozenset[str] = frozenset({"list_repos", "get_readme"})
MAX_TOOLS_PER_AGENT = 4
# Node names the supervisor graph uses itself; an agent cannot take them.
RESERVED_NAMES: frozenset[str] = frozenset({"route", "refuse", "finish"})

# What a stub answers: where to go instead. No promise of a later feature.
STUB_MESSAGE = (
    "I can't help with that here. You can ask about Maaz's work, projects and skills, or reach "
    f"him directly: {CONTACT_URL}"
)
STUB_MESSAGES = {
    "contact": (
        "I can't book meetings or pass on messages. You can reach Maaz through the contact "
        f"section of his portfolio: {CONTACT_URL}"
    ),
    "github": (
        "I can't browse GitHub from this chat, but I can answer questions about Maaz's projects. "
        "His public repositories are on his GitHub profile: https://github.com/Necromancer14"
    ),
    "invoice": (
        "I can't check invoices in this chat. You can try Maaz's Invoice Desk demo, which uses "
        "made-up data and can take about a minute to wake up: https://invoice-desk-ct8w.onrender.com"
    ),
}
BUDGET_MESSAGE = (
    "The assistant has reached its usage limit for today. Please try again tomorrow, or reach "
    f"Maaz directly: {CONTACT_URL}"
)
LIMIT_NOTE = (
    "Note: this answer stopped at the tool call limit ({limit}), so it may be incomplete."
)
LIMIT_INSTRUCTION = "The tool call limit is reached. Answer now with what you have, without tools."


class AgentsConfigError(RuntimeError):
    """agents.yaml is missing or invalid; the message names the agent and the field."""


class Limits(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_tool_calls: int = Field(ge=0)
    max_output_tokens: int = Field(gt=0)
    timeout_s: float = Field(gt=0)

    @field_validator("max_tool_calls")
    @classmethod
    def _within_global_limit(cls, value: int, info: ValidationInfo) -> int:
        cap = (info.context or {}).get("max_tool_calls")
        if cap is not None and value > cap:
            raise ValueError(f"{value} is above the global MAX_TOOL_CALLS ({cap})")
        return value


class AgentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    handler: Literal["research", "jobmatch", "stub", "tools"]
    description: str = Field(min_length=1)  # shown to the model router
    model: Literal["primary"]  # Gemini, then Groq in an outage (chat_model)
    prompt: str | None = None  # path relative to app/; not needed by a stub
    tools: list[str] = Field(default_factory=list, max_length=MAX_TOOLS_PER_AGENT)
    limits: Limits

    @field_validator("tools")
    @classmethod
    def _known_tools(cls, value: list[str], info: ValidationInfo) -> list[str]:
        known = (info.context or {}).get("known_tools", KNOWN_TOOLS)
        unknown = [name for name in value if name not in known]
        if unknown:
            raise ValueError(f"unknown tool name(s): {', '.join(unknown)}")
        if len(set(value)) != len(value):
            raise ValueError("a tool is listed twice")
        return value

    @model_validator(mode="after")
    def _prompt_file(self) -> "AgentConfig":
        if self.handler != "stub":
            if self.prompt is None:
                raise ValueError(f"prompt: required for handler '{self.handler}'")
            if not self.prompt_path.is_file():
                raise ValueError(f"prompt: file not found: {self.prompt}")
        return self

    @property
    def prompt_path(self) -> Path:
        return APP_DIR / (self.prompt or "")


class Rule(BaseModel):
    """Matches when the text has at least `min_words` words (if set) and, for every group in
    `any_of`, at least one of its phrases (whole words, any case, optional plural s).
    `personal_check` keeps the off-limits topics on for what a jobmatch text asks about Maaz."""

    model_config = ConfigDict(extra="forbid")

    route: str
    any_of: list[list[str]] = Field(default_factory=list)
    min_words: int | None = Field(default=None, gt=0)
    personal_check: bool = False

    @model_validator(mode="after")
    def _has_a_condition(self) -> "Rule":
        if not self.any_of and self.min_words is None:
            raise ValueError("a rule needs any_of or min_words")
        if any(not group for group in self.any_of):
            raise ValueError("any_of: a phrase group is empty")
        return self


class AgentsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rules: list[Rule] = Field(default_factory=list)  # checked in order
    agents: dict[str, AgentConfig]

    @model_validator(mode="after")
    def _names_and_routes(self) -> "AgentsConfig":
        for name in self.agents:
            if name in RESERVED_NAMES or not name.isidentifier() or name != name.lower():
                raise ValueError(f"agents.{name}: not a valid agent name")
        if "research" not in self.agents:
            raise ValueError("agents.research: required (the router falls back to it)")
        routes = set(self.agents) | {"refuse"}
        for i, rule in enumerate(self.rules):
            if rule.route not in routes:
                raise ValueError(f"rules[{i}].route: unknown route '{rule.route}'")
        return self

    @property
    def routes(self) -> list[str]:
        return [*self.agents, "refuse"]


def _loc(loc: tuple[int | str, ...]) -> str:
    out = ""
    for part in loc:
        out += f"[{part}]" if isinstance(part, int) else (f".{part}" if out else str(part))
    return out


def load_agents(
    path: str | Path | None = None,
    max_tool_calls: int = 3,
    known_tools: frozenset[str] = KNOWN_TOOLS,
) -> AgentsConfig:
    """Read and validate agents.yaml (default: app/agents.yaml). Raises AgentsConfigError naming
    each bad agent and field."""
    file = Path(path) if path is not None else DEFAULT_AGENTS_PATH
    try:
        data = yaml.safe_load(file.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise AgentsConfigError(f"Cannot read agents config {file}: {exc}") from None
    context = {"max_tool_calls": max_tool_calls, "known_tools": known_tools}
    try:
        return AgentsConfig.model_validate(data, context=context)
    except ValidationError as exc:
        problems = []
        for err in exc.errors():
            msg = str(err["msg"]).removeprefix("Value error, ")
            where = _loc(tuple(err["loc"]))
            problems.append(f"{where}: {msg}" if where else msg)
        raise AgentsConfigError(f"Invalid agents config {file}: " + "; ".join(problems)) from None


# ---- building the subgraphs


@dataclass
class Deps:
    """What the subgraphs need. `model_for` builds a chat model with an agent's limits."""

    model_for: Callable[[Limits], BaseChatModel]
    retriever: RetrieverLike
    cache: AnswerCache | None = None
    index_version: str = ""
    names: Names = NO_NAMES  # names in the index, to tell what a question is about
    saved: SavedAnswers = field(default_factory=SavedAnswers)  # answered ahead of time
    budget: BudgetLike | None = None
    tools: Mapping[str, BaseTool] = field(default_factory=dict)  # implementations by name
    max_tool_calls: int = 3


def saved_reply(saved: SavedAnswer) -> RunState:
    """What a specialist returns for a saved answer: no search, no model call, no budget."""
    return {
        "answer": saved.answer,
        "job_match": saved.job_match,
        "message": saved.message,
        "trace": [TraceEvent("cache", {"hit": True, "saved": True})],
    }


def budget_event() -> TraceEvent:
    return TraceEvent("budget", {"exceeded": True})


def call_model(
    runnable: Runnable[LanguageModelInput, Any],
    messages: list[BaseMessage],
    budget: BudgetLike | None,
    node: str,
) -> tuple[AIMessage, TraceEvent]:
    """One chat call: budget check before (raises BudgetExceeded), actual usage recorded after.
    Returns the reply and a `model` trace event."""
    if budget is not None:
        budget.check()
    start = time.perf_counter()
    reply = runnable.invoke(messages, config={"run_name": "model"})
    latency_ms = round((time.perf_counter() - start) * 1000)
    if not isinstance(reply, AIMessage):
        raise TypeError(f"expected an AIMessage from the model, got {type(reply).__name__}")
    usage = reply.usage_metadata
    tokens_in = usage["input_tokens"] if usage else 0
    tokens_out = usage["output_tokens"] if usage else 0
    if budget is not None:
        budget.record(tokens_in, tokens_out)
    event = TraceEvent(
        "model",
        {"node": node, "tokens_in": tokens_in, "tokens_out": tokens_out, "latency_ms": latency_ms,
         **answered_by(reply)},
    )
    return reply, event


def build_agent(name: str, cfg: AgentConfig, deps: Deps) -> CompiledStateGraph[Any, Any, Any, Any]:
    if cfg.handler == "stub":
        return _stub_graph(name)
    if cfg.handler == "research":
        return _research_graph(name, cfg, deps)
    if cfg.handler == "jobmatch":
        return _jobmatch_graph(name, cfg, deps)
    return _tools_graph(name, cfg, deps)


def _stub_graph(name: str) -> CompiledStateGraph[Any, Any, Any, Any]:
    def respond(state: RunState) -> RunState:
        return {"message": STUB_MESSAGES.get(name, STUB_MESSAGE), "answer": None}

    builder = StateGraph(RunState)
    builder.add_node("respond", respond)
    builder.add_edge(START, "respond")
    builder.add_edge("respond", END)
    return builder.compile(name=name)


def _research_graph(
    name: str, cfg: AgentConfig, deps: Deps
) -> CompiledStateGraph[Any, Any, Any, Any]:
    agent = ResearchAgent(
        deps.retriever,
        deps.model_for(cfg.limits),
        cache=deps.cache,
        index_version=deps.index_version,
        budget=deps.budget,
        system=cfg.prompt_path.read_text(encoding="utf-8"),
        names=deps.names,
    )

    def answer(state: RunState) -> RunState:
        saved = deps.saved.get(state["question"], follow_up=bool(state.get("history")))
        if saved is not None and saved.route == "research":
            return saved_reply(saved)
        try:
            reply = agent.ask(state["question"], last_turns(state.get("history", [])))
        except BudgetExceeded:
            return {"message": BUDGET_MESSAGE, "answer": None, "trace": [budget_event()]}
        return {"answer": reply.answer, "message": reply.message, "trace": reply.trace}

    builder = StateGraph(RunState)
    builder.add_node("answer", answer)
    builder.add_edge(START, "answer")
    builder.add_edge("answer", END)
    return builder.compile(name=name)


def _jobmatch_graph(
    name: str, cfg: AgentConfig, deps: Deps
) -> CompiledStateGraph[Any, Any, Any, Any]:
    """Job description match (Module 4): two model calls at most. `prompt` is the judge's
    prompt; the extractor's prompt is app/prompts/jobmatch_extract.md."""
    agent = JobMatchAgent(
        deps.retriever,
        deps.model_for(cfg.limits),
        budget=deps.budget,
        judge_system=cfg.prompt_path.read_text(encoding="utf-8"),
        skills=deps.names.skills,
    )

    def match(state: RunState) -> RunState:
        saved = deps.saved.get(state["question"], follow_up=bool(state.get("history")))
        if saved is not None and saved.route == "jobmatch":
            return saved_reply(saved)
        try:
            reply = agent.run(state["question"])
        except BudgetExceeded:
            return {"message": BUDGET_MESSAGE, "answer": None, "trace": [budget_event()]}
        return {
            "answer": reply.answer,
            "job_match": reply.result if reply.result.matches else None,
            "message": reply.message,
            "trace": reply.trace,
        }

    builder = StateGraph(RunState)
    builder.add_node("match", match)
    builder.add_edge(START, "match")
    builder.add_edge("match", END)
    return builder.compile(name=name)


class ToolLoopState(RunState, total=False):
    messages: list[BaseMessage]  # this run's conversation with the agent's model


def _tools_graph(name: str, cfg: AgentConfig, deps: Deps) -> CompiledStateGraph[Any, Any, Any, Any]:
    """model -> tools -> model ... The loop is capped in the graph, not the prompt: once
    `tool_calls` reaches the limit, the limit node makes one last call without tools and adds a
    note to the answer."""
    missing = [t for t in cfg.tools if t not in deps.tools]
    if missing:
        raise AgentsConfigError(f"agents.{name}.tools: no implementation for {', '.join(missing)}")
    tools = {t: deps.tools[t] for t in cfg.tools}
    limit = min(cfg.limits.max_tool_calls, deps.max_tool_calls)
    model = deps.model_for(cfg.limits)
    bound: Runnable[LanguageModelInput, Any] = (
        model.bind_tools(list(tools.values())) if tools else model
    )
    system = cfg.prompt_path.read_text(encoding="utf-8")

    def model_node(state: ToolLoopState) -> ToolLoopState:
        messages = state.get("messages") or [
            SystemMessage(system),
            *history_messages(last_turns(state.get("history", []))),
            HumanMessage(state["question"]),
        ]
        try:
            reply, event = call_model(bound, messages, deps.budget, "model")
        except BudgetExceeded:
            return {"messages": messages, "message": BUDGET_MESSAGE, "trace": [budget_event()]}
        return {"messages": [*messages, reply], "trace": [event]}

    def after_model(state: ToolLoopState) -> str:
        if state.get("message") is not None:
            return END
        last = state["messages"][-1]
        return "tools" if isinstance(last, AIMessage) and last.tool_calls else "respond"

    def tools_node(state: ToolLoopState) -> ToolLoopState:
        last = state["messages"][-1]
        assert isinstance(last, AIMessage)
        count = state.get("tool_calls", 0)
        results: list[BaseMessage] = []
        events: list[TraceEvent] = []
        for call in last.tool_calls:
            call_id = call["id"] or ""
            if count >= limit:
                skipped = ToolMessage("Not run: tool call limit reached.", tool_call_id=call_id)
                results.append(skipped)
                events.append(TraceEvent("tool", {"name": call["name"], "skipped": True}))
                continue
            count += 1
            tool = tools.get(call["name"])
            if tool is None:
                output = f"Unknown tool: {call['name']}"
            else:
                output = str(tool.invoke(call["args"]))
            results.append(ToolMessage(output, tool_call_id=call_id, name=call["name"]))
            events.append(TraceEvent("tool", {"name": call["name"], "args": call["args"]}))
        return {"messages": [*state["messages"], *results], "tool_calls": count, "trace": events}

    def after_tools(state: ToolLoopState) -> str:
        return "limit" if state.get("tool_calls", 0) >= limit else "model"

    def limit_node(state: ToolLoopState) -> ToolLoopState:
        reached = TraceEvent("limit", {"limit": limit, "tool_calls": state.get("tool_calls", 0)})
        messages = [*state["messages"], HumanMessage(LIMIT_INSTRUCTION)]
        try:
            reply, event = call_model(model, messages, deps.budget, "limit")
        except BudgetExceeded:
            return {"message": BUDGET_MESSAGE, "trace": [reached, budget_event()]}
        note = LIMIT_NOTE.format(limit=limit)
        text = str(reply.text).strip()
        return {
            "messages": [*messages, reply],
            "message": f"{text}\n\n{note}" if text else note,
            "answer": None,
            "trace": [reached, event],
        }

    def respond(state: ToolLoopState) -> ToolLoopState:
        last = state["messages"][-1]
        return {"message": str(last.text).strip(), "answer": None}

    builder = StateGraph(ToolLoopState)
    builder.add_node("model", model_node)
    builder.add_node("tools", tools_node)
    builder.add_node("limit", limit_node)
    builder.add_node("respond", respond)
    builder.add_edge(START, "model")
    builder.add_conditional_edges("model", after_model, ["tools", "respond", END])
    builder.add_conditional_edges("tools", after_tools, ["limit", "model"])
    builder.add_edge("limit", END)
    builder.add_edge("respond", END)
    return builder.compile(name=name)
