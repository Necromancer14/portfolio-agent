"""Module 3 step 7 (T3.7): kill the process mid-run, resume the thread from the checkpoint."""

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

from app.graph.harness import DEFAULT_AGENTS_PATH

BACKEND = Path(__file__).resolve().parents[2]

# Runs in a child process: the github agent becomes a tool agent with a fake list_repos (the
# Module 5 name). In "crash" mode the process dies inside the 2nd tool call, mid-run.
CHILD = r'''
import json, os, sqlite3, sys
from pathlib import Path

from langchain_core.messages import SystemMessage
from langchain_core.tools import tool

from app.graph.state import make_checkpointer
from app.graph.supervisor import ROUTER_PROMPT_MARK, resume_turn, run_turn
from tests.fakes import FakeChatModel, FakeReply, make_graph

db, config_path, mode, attempts_file = sys.argv[1:5]
attempts = Path(attempts_file)


@tool
def list_repos() -> str:
    """List Maaz's public repositories."""
    n = (int(attempts.read_text()) if attempts.exists() else 0) + 1
    attempts.write_text(str(n))
    if mode == "crash" and n == 2:
        os._exit(3)  # killed mid-run: no cleanup, no final checkpoint
    return f"repos page {n}"


def tool_reply():
    return FakeReply(tool_calls=[{"name": "list_repos", "args": {}}])


if mode == "crash":
    script = [FakeReply(text=json.dumps({"route": "github"})), tool_reply(), tool_reply()]
else:  # what is left after the crash: the 3rd tool round and the after-limit answer
    script = [tool_reply(), FakeReply(text="He has two public repos.")]
model = FakeChatModel(script=script)
con = sqlite3.connect(db, check_same_thread=False)
graph = make_graph(model, config_path=config_path, tools={"list_repos": list_repos},
                   checkpointer=make_checkpointer(con))
if mode == "crash":
    run_turn(graph, "s1", "What has he published?")
    sys.exit(0)  # not reached
out = resume_turn(graph, "s1")
router_calls = sum(
    1 for m in model.inputs
    if isinstance(m[0], SystemMessage) and ROUTER_PROMPT_MARK in str(m[0].content)
)
print(json.dumps({
    "route": out["route"], "route_by": out["route_by"], "tool_calls": out["tool_calls"],
    "message": out["message"], "trace": [e.kind for e in out["trace"]],
    "model_calls": model.calls, "router_calls": router_calls,
}))
'''


def tools_config(tmp_path: Path) -> Path:
    data = yaml.safe_load(DEFAULT_AGENTS_PATH.read_text(encoding="utf-8"))
    prompt = tmp_path / "p.md"
    prompt.write_text("Answer with your tools.", encoding="utf-8")
    data["agents"]["github"].update(handler="tools", prompt=str(prompt), tools=["list_repos"])
    path = tmp_path / "agents.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def child(tmp_path: Path, mode: str) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "PYTHONPATH": str(BACKEND)}
    args = [str(tmp_path / "checkpoints.db"), str(tools_config(tmp_path)), mode,
            str(tmp_path / "attempts.txt")]
    return subprocess.run(
        [sys.executable, "-c", CHILD, *args],
        cwd=BACKEND, env=env, capture_output=True, text=True, timeout=120,
    )


def test_t3_7_a_killed_run_resumes_from_its_checkpoint(tmp_path: Path) -> None:
    """T3.7: kill the process mid-run, resume the thread -> the run continues from the
    checkpoint; guard state (the tool-call count) intact."""
    crashed = child(tmp_path, "crash")
    assert crashed.returncode == 3, crashed.stderr
    assert (tmp_path / "attempts.txt").read_text() == "2"  # died inside the 2nd tool call

    resumed = child(tmp_path, "resume")
    assert resumed.returncode == 0, resumed.stderr
    out: dict[str, Any] = json.loads(resumed.stdout.strip().splitlines()[-1])

    assert out["router_calls"] == 0  # routing was saved before the crash, not redone
    assert (out["route"], out["route_by"]) == ("github", "model")
    # Guard state survived: 1 call before the crash + the rerun 2nd + the 3rd = the limit of 3.
    # Had the count been lost, the agent would have been allowed 3 more calls.
    assert out["tool_calls"] == 3
    assert out["model_calls"] == 2
    assert out["message"].startswith("He has two public repos.")
    assert out["trace"].count("route") == 1
    assert out["trace"].count("limit") == 1
    assert out["trace"].count("tool") == 3
