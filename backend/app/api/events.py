"""The SSE events of POST /chat (Module 8). The frontend mirrors these in lib/types.ts and a
test keeps the two in sync through the JSON schema exported here. To rewrite
frontend/lib/events.schema.json: `python -m pytest tests/unit/test_event_schema.py
--update-event-schema` (or `python -m app.api.events`), from backend/."""

import json
import sys
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter


class _Wire(BaseModel):
    """Base of everything sent to the browser. Every field is always sent (a null stays null),
    so the exported schema lists them all as required."""

    model_config = ConfigDict(json_schema_serialization_defaults_required=True)


class RouteEvent(_Wire):
    event: Literal["route"] = "route"
    route: str  # an agent name from agents.yaml, or "refuse"
    by: Literal["rule", "model"]


class StepEvent(_Wire):
    event: Literal["step"] = "step"
    name: str
    # "review" is a step waiting for a human (amber in the UI; used from Module 7)
    status: Literal["running", "done", "failed", "review"]
    ms: int | None = None
    detail: str | None = None


class TokenEvent(_Wire):
    event: Literal["token"] = "token"
    text: str


class Citation(_Wire):
    n: int
    title: str
    url: str


class EvidenceItem(_Wire):
    text: str
    sources: list[int]  # Citation.n of the turn's citations event


class CitationsEvent(_Wire):
    event: Literal["citations"] = "citations"
    citations: list[Citation]
    # the answer sentence by sentence, each with its sources; empty for a fixed message
    claims: list[EvidenceItem]


class JobMatchRow(_Wire):
    requirement: str
    verdict: Literal["strong", "partial", "gap"]
    evidence: list[EvidenceItem]  # empty when verdict is "gap"


class JobMatchEvent(_Wire):
    """The job match as data, for the table (Module 8b). Sent before the tokens, which carry
    the same result as text for a client that does not know this event."""

    event: Literal["job_match"] = "job_match"
    role_title: str | None
    summary: str
    matches: list[JobMatchRow]


class FinalEvent(_Wire):
    event: Literal["final"] = "final"
    status: Literal["answered", "abstained", "refused", "unavailable"]
    tokens: int
    cost_usd: float
    ms: int


class ErrorEvent(_Wire):
    event: Literal["error"] = "error"
    code: str
    message: str


Event = Annotated[
    RouteEvent
    | StepEvent
    | TokenEvent
    | CitationsEvent
    | JobMatchEvent
    | FinalEvent
    | ErrorEvent,
    Field(discriminator="event"),
]
EVENT_ADAPTER: TypeAdapter[Event] = TypeAdapter(Event)

SCHEMA_PATH = Path(__file__).resolve().parents[3] / "frontend" / "lib" / "events.schema.json"


def schema_text() -> str:
    """The schema as committed: stable key order, two-space indent, trailing newline."""
    schema = EVENT_ADAPTER.json_schema(mode="serialization")
    return json.dumps(schema, indent=2, sort_keys=True) + "\n"


if __name__ == "__main__":
    SCHEMA_PATH.write_text(schema_text(), encoding="utf-8", newline="\n")
    sys.stdout.write(f"wrote {SCHEMA_PATH}\n")
