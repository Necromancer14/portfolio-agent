"""The SSE events of POST /chat (Module 8). The frontend mirrors these in lib/types.ts and a
test keeps the two in sync through the JSON schema exported here:
`python -m app.api.events` rewrites frontend/lib/events.schema.json."""

import json
import sys
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, Field, TypeAdapter


class RouteEvent(BaseModel):
    event: Literal["route"] = "route"
    route: str  # an agent name from agents.yaml, or "refuse"
    by: Literal["rule", "model"]


class StepEvent(BaseModel):
    event: Literal["step"] = "step"
    name: str
    # "review" is a step waiting for a human (amber in the UI; used from Module 7)
    status: Literal["running", "done", "failed", "review"]
    ms: int | None = None
    detail: str | None = None


class TokenEvent(BaseModel):
    event: Literal["token"] = "token"
    text: str


class Citation(BaseModel):
    n: int
    title: str
    url: str


class CitationsEvent(BaseModel):
    event: Literal["citations"] = "citations"
    citations: list[Citation]


class FinalEvent(BaseModel):
    event: Literal["final"] = "final"
    status: Literal["answered", "abstained", "refused", "unavailable"]
    tokens: int
    cost_usd: float
    ms: int


class ErrorEvent(BaseModel):
    event: Literal["error"] = "error"
    code: str
    message: str


Event = Annotated[
    RouteEvent | StepEvent | TokenEvent | CitationsEvent | FinalEvent | ErrorEvent,
    Field(discriminator="event"),
]
EVENT_ADAPTER: TypeAdapter[Event] = TypeAdapter(Event)

SCHEMA_PATH = Path(__file__).resolve().parents[3] / "frontend" / "lib" / "events.schema.json"


def schema_text() -> str:
    """The schema as committed: stable key order, two-space indent, trailing newline."""
    return json.dumps(EVENT_ADAPTER.json_schema(), indent=2, sort_keys=True) + "\n"


if __name__ == "__main__":
    SCHEMA_PATH.write_text(schema_text(), encoding="utf-8", newline="\n")
    sys.stdout.write(f"wrote {SCHEMA_PATH}\n")
