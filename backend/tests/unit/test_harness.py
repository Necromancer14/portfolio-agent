"""Module 3 steps 3 and 4: agents.yaml harness (T3.10, T3.11) and tool-call limits (T3.5,
T3.12)."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml
from fastapi.testclient import TestClient
from langchain_core.tools import BaseTool, tool

from app.graph.harness import (
    DEFAULT_AGENTS_PATH,
    LIMIT_NOTE,
    AgentsConfigError,
    load_agents,
)
from app.graph.supervisor import run_turn
from app.main import app
from tests.fakes import FakeChatModel, FakeReply, make_graph


def base_config() -> dict[str, Any]:
    data: dict[str, Any] = yaml.safe_load(DEFAULT_AGENTS_PATH.read_text(encoding="utf-8"))
    return data


def write_config(
    tmp_path: Path, change: Callable[[dict[str, Any]], None], name: str = "agents.yaml"
) -> Path:
    data = base_config()
    change(data)
    path = tmp_path / name
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def write_prompt(tmp_path: Path) -> str:
    prompt = tmp_path / "agent_prompt.md"
    prompt.write_text("You answer questions with your tools.", encoding="utf-8")
    return str(prompt)  # absolute: joined to app/ it stays as is


def counting_list_repos(calls: list[dict[str, Any]]) -> BaseTool:
    """A fake under the Module 5 tool name; no network."""

    @tool
    def list_repos() -> str:
        """List Maaz's public repositories."""
        calls.append({})
        return "portfolio-agent, invoice-desk"

    return list_repos


def tool_reply(*names: str) -> FakeReply:
    return FakeReply(tool_calls=[{"name": n, "args": {}} for n in names], tokens_in=5)


# ---- T3.10: a bad agents.yaml stops startup


def test_the_shipped_agents_yaml_is_valid() -> None:
    config = load_agents()
    assert set(config.agents) == {"research", "jobmatch", "github", "invoice", "contact"}
    assert config.routes[-1] == "refuse"


def five_tools(data: dict[str, Any]) -> None:
    data["agents"]["github"]["tools"] = ["list_repos", "get_readme"] * 2 + ["list_repos"]


def unknown_tool(data: dict[str, Any]) -> None:
    data["agents"]["github"]["tools"] = ["list_repos", "not_a_tool"]


def too_many_tool_calls(data: dict[str, Any]) -> None:
    data["agents"]["github"]["limits"]["max_tool_calls"] = 4


@pytest.mark.parametrize(
    ("change", "field", "detail"),
    [
        (five_tools, "agents.github.tools", "at most 4"),
        (unknown_tool, "agents.github.tools", "not_a_tool"),
        (too_many_tool_calls, "agents.github.limits.max_tool_calls", "MAX_TOOL_CALLS"),
    ],
)
def test_t3_10_bad_config_is_refused_naming_the_agent_and_field(
    tmp_path: Path, change: Callable[[dict[str, Any]], None], field: str, detail: str
) -> None:
    """T3.10: 5 tools, an unknown tool name, or max_tool_calls above the global limit."""
    path = write_config(tmp_path, change)
    with pytest.raises(AgentsConfigError) as err:
        load_agents(path, max_tool_calls=3)
    assert field in str(err.value)
    assert detail in str(err.value)


@pytest.mark.parametrize("change", [five_tools, unknown_tool, too_many_tool_calls])
def test_t3_10_app_refuses_to_start_with_a_bad_agents_yaml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: Callable[[dict[str, Any]], None]
) -> None:
    monkeypatch.setenv("AGENTS_PATH", str(write_config(tmp_path, change)))
    with pytest.raises(AgentsConfigError, match="agents.github"):
        with TestClient(app):
            pass


def test_a_rule_to_an_unknown_route_is_refused(tmp_path: Path) -> None:
    path = write_config(
        tmp_path, lambda d: d["rules"].append({"route": "nobody", "any_of": [["x"]]})
    )
    with pytest.raises(AgentsConfigError, match=r"rules\[5\]\.route"):
        load_agents(path)


def test_a_tools_agent_needs_a_prompt_file(tmp_path: Path) -> None:
    def change(data: dict[str, Any]) -> None:
        data["agents"]["github"]["handler"] = "tools"

    with pytest.raises(AgentsConfigError, match="agents.github.*prompt"):
        load_agents(write_config(tmp_path, change))


def test_a_listed_tool_with_no_implementation_stops_the_build(tmp_path: Path) -> None:
    prompt = write_prompt(tmp_path)

    def change(data: dict[str, Any]) -> None:
        data["agents"]["github"].update(handler="tools", prompt=prompt, tools=["list_repos"])

    with pytest.raises(AgentsConfigError, match="agents.github.tools.*list_repos"):
        make_graph(FakeChatModel(script=[]), config_path=write_config(tmp_path, change))


# ---- T3.11: a new agent is a config change


def with_extra_agent(tmp_path: Path) -> Path:
    prompt = write_prompt(tmp_path)

    def change(data: dict[str, Any]) -> None:
        data["agents"]["faq"] = {
            "handler": "tools",
            "description": "Test agent.",
            "model": "primary",
            "prompt": prompt,
            "tools": [],
            "limits": {"max_tool_calls": 1, "max_output_tokens": 100, "timeout_s": 5},
        }
        data["rules"].insert(0, {"route": "faq", "any_of": [["zebra"]]})

    return write_config(tmp_path, change)


def test_t3_11_a_config_only_agent_is_reached_by_its_rule(tmp_path: Path) -> None:
    """T3.11: one extra test agent plus a rule that routes to it; no code change."""
    model = FakeChatModel(script=[FakeReply(text="Zebras have stripes.")])
    graph = make_graph(model, config_path=with_extra_agent(tmp_path))
    out = run_turn(graph, "s1", "Tell me about the zebra")
    assert (out["route"], out["route_by"]) == ("faq", "rule")
    assert out["message"] == "Zebras have stripes."
    assert model.calls == 1


@pytest.mark.parametrize(
    ("question", "route"),
    [
        ("Requirements: 5 years of Python.", "jobmatch"),  # T3.1
        ("Show me his GitHub repos", "github"),  # T3.2
        ("Can I book a call?", "contact"),  # T3.3
    ],
)
def test_t3_11_existing_rules_still_route_with_the_extra_agent(
    tmp_path: Path, question: str, route: str
) -> None:
    model = FakeChatModel(script=[])
    out = run_turn(make_graph(model, config_path=with_extra_agent(tmp_path)), "s1", question)
    assert (out["route"], out["route_by"]) == (route, "rule")
    assert model.calls == 0


# ---- T3.5, T3.12: the tool-call limit is enforced by the graph


def github_with_tools(tmp_path: Path, max_tool_calls: int) -> Path:
    prompt = write_prompt(tmp_path)

    def change(data: dict[str, Any]) -> None:
        data["agents"]["github"].update(handler="tools", prompt=prompt, tools=["list_repos"])
        data["agents"]["github"]["limits"]["max_tool_calls"] = max_tool_calls

    return write_config(tmp_path, change)


def limit_events(out: dict[str, Any]) -> list[dict[str, Any]]:
    return [dict(e.data) for e in out["trace"] if e.kind == "limit"]


def test_t3_5_a_specialist_that_keeps_calling_tools_stops_after_three(tmp_path: Path) -> None:
    """T3.5: fake specialist that keeps calling tools -> stops after 3; answer with a note."""
    calls: list[dict[str, Any]] = []
    script = [tool_reply("list_repos") for _ in range(10)]  # would call tools forever
    script.insert(3, FakeReply(text="He has two public repos."))  # the after-limit answer
    model = FakeChatModel(script=script)
    graph = make_graph(
        model,
        config_path=github_with_tools(tmp_path, 3),
        tools={"list_repos": counting_list_repos(calls)},
    )
    out = run_turn(graph, "s1", "Show me his GitHub repos")
    assert len(calls) == 3
    assert out["tool_calls"] == 3
    assert model.calls == 4  # three tool rounds, then one answer without tools
    assert out["message"].startswith("He has two public repos.")
    assert LIMIT_NOTE.format(limit=3) in out["message"]
    assert limit_events(out) == [{"limit": 3, "tool_calls": 3}]


def test_t3_12_agent_limit_of_one_stops_two_tool_calls_after_one(tmp_path: Path) -> None:
    """T3.12: max_tool_calls 1; the fake model asks for 2 tool calls -> stops after 1."""
    calls: list[dict[str, Any]] = []
    model = FakeChatModel(
        script=[tool_reply("list_repos", "list_repos"), FakeReply(text="One repo listed.")]
    )
    graph = make_graph(
        model,
        config_path=github_with_tools(tmp_path, 1),
        tools={"list_repos": counting_list_repos(calls)},
    )
    out = run_turn(graph, "s1", "Show me his GitHub repos")
    assert len(calls) == 1
    assert out["tool_calls"] == 1
    assert limit_events(out) == [{"limit": 1, "tool_calls": 1}]
    skipped = [e.data for e in out["trace"] if e.kind == "tool" and e.data.get("skipped")]
    assert len(skipped) == 1
    assert LIMIT_NOTE.format(limit=1) in out["message"]


def test_t3_12_limit_of_one_across_two_model_turns(tmp_path: Path) -> None:
    calls: list[dict[str, Any]] = []
    model = FakeChatModel(
        script=[tool_reply("list_repos"), tool_reply("list_repos"), FakeReply(text="Done.")]
    )
    graph = make_graph(
        model,
        config_path=github_with_tools(tmp_path, 1),
        tools={"list_repos": counting_list_repos(calls)},
    )
    out = run_turn(graph, "s1", "Show me his GitHub repos")
    assert len(calls) == 1
    assert model.calls == 2  # one tool round, then the answer without tools
    assert limit_events(out) == [{"limit": 1, "tool_calls": 1}]


def test_an_agent_that_answers_without_tools_gets_no_note(tmp_path: Path) -> None:
    calls: list[dict[str, Any]] = []
    model = FakeChatModel(script=[tool_reply("list_repos"), FakeReply(text="Two repos.")])
    graph = make_graph(
        model,
        config_path=github_with_tools(tmp_path, 3),
        tools={"list_repos": counting_list_repos(calls)},
    )
    out = run_turn(graph, "s1", "Show me his GitHub repos")
    assert out["message"] == "Two repos."
    assert limit_events(out) == []
    assert model.bound_tools == ["list_repos"]
