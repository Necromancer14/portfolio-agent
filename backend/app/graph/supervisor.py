"""The supervisor: keyword rules first, one short model call only when no rule matches, then
exactly one specialist subgraph per request."""

import re
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import cache
from typing import Any, Literal

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel

from app.agents.research import (
    CONTACT_URL,
    Answer,
    History,
    TraceEvent,
    answered_by,
    history_messages,
)
from app.budget import BudgetExceeded
from app.graph.harness import (
    APP_DIR,
    BUDGET_MESSAGE,
    AgentsConfig,
    Deps,
    Limits,
    Rule,
    budget_event,
    build_agent,
)
from app.graph.state import MAX_HISTORY_TURNS, RESET_TRACE, RunState, Turn, last_turns

ROOT_RUN_NAME = "portfolio-agent"
ROUTER_PROMPT_FILE = APP_DIR / "prompts" / "router.md"
ROUTER_PROMPT_MARK = "You are the router"  # first words of router.md
# The router answers with one short JSON object, so its output cap is small.
ROUTER_LIMITS = Limits(max_tool_calls=0, max_output_tokens=64, timeout_s=10)
REFUSE_MESSAGE = (
    "I answer questions about Maaz's work, projects and skills. To reach him directly: "
    f"{CONTACT_URL}"
)


class RouteChoice(BaseModel):
    route: str


# ---- rules


@cache
def _phrase_pattern(phrase: str) -> re.Pattern[str]:
    """Whole words, any case, any spacing between words, optional plural s."""
    words = r"\s+".join(re.escape(w) for w in phrase.split())
    return re.compile(rf"(?<!\w){words}s?(?!\w)", re.IGNORECASE)


def rule_matches(rule: Rule, text: str) -> bool:
    if rule.min_words is not None and len(text.split()) < rule.min_words:
        return False
    return all(any(_phrase_pattern(p).search(text) for p in group) for group in rule.any_of)


def match_rule(text: str, rules: list[Rule]) -> str | None:
    """The route of the first matching rule, or None."""
    for rule in rules:
        if rule_matches(rule, text):
            return rule.route
    return None


# ---- the router


def router_prompt(config: AgentsConfig) -> str:
    routes = "\n".join(f"- {name}: {agent.description}" for name, agent in config.agents.items())
    return ROUTER_PROMPT_FILE.read_text(encoding="utf-8").replace("{routes}", routes)


def history_question(state: RunState) -> str:
    """What the session history keeps of the question. A pasted job description (up to 20,000
    characters) is kept as a short stand-in, so later turns do not resend it to the model."""
    question = state["question"]
    if state.get("route") != "jobmatch":
        return question
    role = next(
        (e.data.get("role_title") for e in state.get("trace", []) if e.kind == "check"), None
    )
    return f"[job description: {role or 'role not stated'}, {len(question.split())} words]"


def answer_text(answer: Answer | None) -> str:
    return " ".join(c.text for c in answer.claims) if answer is not None else ""


@dataclass(frozen=True)
class RouteDecision:
    route: str  # "" when over budget
    route_by: Literal["rule", "model"]
    trace: list[TraceEvent]
    message: str | None = None  # the budget message when the router could not be called


def make_router(config: AgentsConfig, deps: Deps) -> Callable[[str, History], RouteDecision]:
    """Saved questions first, then rules; one short model call only when neither matches.
    Budget is checked before the call and charged after it."""
    routes = config.routes
    system = router_prompt(config)
    router = (
        deps.model_for(ROUTER_LIMITS)
        .with_structured_output(RouteChoice, include_raw=True, method="json_schema")
        .with_config(run_name="model")
    )

    def decide(question: str, history: History) -> RouteDecision:
        saved = deps.saved.get(question, follow_up=bool(history))
        if saved is not None and saved.route in config.agents:
            by_rule: str | None = saved.route
        else:
            by_rule = match_rule(question, config.rules)
        if by_rule is not None:
            event = TraceEvent("route", {"route": by_rule, "route_by": "rule"})
            return RouteDecision(by_rule, "rule", [event])

        if deps.budget is not None:
            try:
                deps.budget.check()
            except BudgetExceeded:
                return RouteDecision("", "model", [budget_event()], BUDGET_MESSAGE)
        messages = [
            SystemMessage(system),
            *history_messages(list(history)[-MAX_HISTORY_TURNS:]),
            HumanMessage(question),
        ]
        call_start = time.perf_counter()
        out = router.invoke(messages)
        latency_ms = round((time.perf_counter() - call_start) * 1000)
        raw = out.get("raw") if isinstance(out, dict) else None
        usage = raw.usage_metadata if isinstance(raw, AIMessage) else None
        tokens_in = usage["input_tokens"] if usage else 0
        tokens_out = usage["output_tokens"] if usage else 0
        if deps.budget is not None:
            deps.budget.record(tokens_in, tokens_out)
        parsed = out.get("parsed") if isinstance(out, dict) else None
        choice = parsed.route.strip().lower() if isinstance(parsed, RouteChoice) else ""
        chosen = choice if choice in routes else "research"  # research abstains if off-topic
        data: dict[str, Any] = {"route": chosen, "route_by": "model"}
        if chosen != choice:
            data["fallback_from"] = choice
        model_event = TraceEvent(
            "model",
            {
                "node": "route",
                "tokens_in": tokens_in,
                "tokens_out": tokens_out,
                "latency_ms": latency_ms,
                **answered_by(raw),
            },
        )
        return RouteDecision(chosen, "model", [TraceEvent("route", data), model_event])

    return decide


def build_graph(
    config: AgentsConfig,
    deps: Deps,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
) -> CompiledStateGraph[Any, Any, Any, Any]:
    routes = config.routes
    decide = make_router(config, deps)

    def route(state: RunState) -> RunState:
        decision = decide(state["question"], state.get("history", []))
        update: RunState = {
            "route": decision.route,
            "route_by": decision.route_by,
            "trace": decision.trace,
        }
        if decision.message is not None:
            update["message"] = decision.message
        return update

    def next_node(state: RunState) -> str:
        return "finish" if state.get("message") is not None else state["route"]

    def refuse(state: RunState) -> RunState:
        return {"message": REFUSE_MESSAGE, "answer": None}

    def finish(state: RunState) -> RunState:
        text = state.get("message") or answer_text(state.get("answer"))
        turn = Turn(question=history_question(state), answer=text)
        return {"history": last_turns([*state.get("history", []), turn])}

    builder = StateGraph(RunState)
    builder.add_node("route", route)
    for name, agent in config.agents.items():
        builder.add_node(name, build_agent(name, agent, deps))
    builder.add_node("refuse", refuse)
    builder.add_node("finish", finish)
    builder.add_edge(START, "route")
    builder.add_conditional_edges("route", next_node, [*routes, "finish"])
    for name in routes:
        builder.add_edge(name, "finish")
    builder.add_edge("finish", END)
    return builder.compile(checkpointer=checkpointer, name=ROOT_RUN_NAME)


def _turn_inputs(
    session_id: str, question: str, callbacks: list[BaseCallbackHandler] | None
) -> tuple[RunState, RunnableConfig]:
    config: RunnableConfig = {
        "configurable": {"thread_id": session_id},
        "run_name": ROOT_RUN_NAME,
    }
    if callbacks:
        config["callbacks"] = callbacks
    start: RunState = {
        "session_id": session_id,
        "question": question,
        "tool_calls": 0,
        "answer": None,
        "job_match": None,
        "message": None,
        "trace": [RESET_TRACE],
    }
    return start, config


def run_turn(
    graph: CompiledStateGraph[Any, Any, Any, Any],
    session_id: str,
    question: str,
    callbacks: list[BaseCallbackHandler] | None = None,
) -> dict[str, Any]:
    """One request on the session's thread. Earlier turns come from the checkpoint; per-run
    fields (tool count, answer, message, trace) start fresh. Each step is saved before the next
    one starts (durability "sync"), so a crashed run can resume from its last step."""
    start, config = _turn_inputs(session_id, question, callbacks)
    result: dict[str, Any] = graph.invoke(start, config, durability="sync")
    return result


def stream_turn(
    graph: CompiledStateGraph[Any, Any, Any, Any],
    session_id: str,
    question: str,
    callbacks: list[BaseCallbackHandler] | None = None,
) -> Iterator[tuple[str, dict[str, Any]]]:
    """The same run as `run_turn`, yielding `(node, update)` as each top-level node finishes
    (route, then the specialist, then finish). For /chat, which shows progress as it happens."""
    start, config = _turn_inputs(session_id, question, callbacks)
    for chunk in graph.stream(start, config, stream_mode="updates", durability="sync"):
        yield from chunk.items()


def resume_turn(graph: CompiledStateGraph[Any, Any, Any, Any], session_id: str) -> dict[str, Any]:
    """Continue the session's interrupted run from its last saved step."""
    config: RunnableConfig = {
        "configurable": {"thread_id": session_id},
        "run_name": ROOT_RUN_NAME,
    }
    result: dict[str, Any] = graph.invoke(None, config, durability="sync")
    return result
