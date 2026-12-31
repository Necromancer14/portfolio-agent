"""T8.6 (backend half): the SSE event models and the committed JSON schema the frontend is
checked against must not drift. Regenerate with `python -m app.api.events`."""

import json

import pytest

from app.api.events import (
    EVENT_ADAPTER,
    SCHEMA_PATH,
    CitationsEvent,
    ErrorEvent,
    EvidenceItem,
    FinalEvent,
    JobMatchEvent,
    JobMatchRow,
    RouteEvent,
    StepEvent,
    TokenEvent,
    schema_text,
)


def test_t8_6_committed_schema_matches_the_pydantic_models(request: pytest.FixtureRequest) -> None:
    if request.config.getoption("--update-event-schema"):
        SCHEMA_PATH.write_text(schema_text(), encoding="utf-8", newline="\n")
    assert SCHEMA_PATH.is_file(), "run pytest with --update-event-schema"
    committed = SCHEMA_PATH.read_text(encoding="utf-8").replace("\r\n", "\n")
    assert committed == schema_text(), (
        "frontend/lib/events.schema.json is out of date with app/api/events.py. "
        "Regenerate it with `python -m pytest tests/unit/test_event_schema.py "
        "--update-event-schema` (from backend/) and update frontend/lib/types.ts to match."
    )


def test_every_field_is_required_in_the_schema() -> None:
    """The frontend always receives every field (a null stays null), so the schema says so."""
    schema = json.loads(schema_text())
    for name, definition in schema["$defs"].items():
        assert sorted(definition["required"]) == sorted(definition["properties"]), name


@pytest.mark.parametrize(
    "event",
    [
        RouteEvent(route="research", by="rule"),
        StepEvent(name="retrieve", status="done", ms=3),
        TokenEvent(text="hi"),
        CitationsEvent(citations=[], claims=[]),
        CitationsEvent(citations=[], claims=[EvidenceItem(text="Built X.", sources=[1])]),
        JobMatchEvent(role_title=None, summary="A fit.", matches=[
            JobMatchRow(requirement="Python", verdict="strong",
                        evidence=[EvidenceItem(text="Built X.", sources=[1])]),
            JobMatchRow(requirement="Voice", verdict="gap", evidence=[]),
        ]),
        FinalEvent(status="answered", tokens=1, cost_usd=0.0, ms=2),
        ErrorEvent(code="model_unavailable", message="Try again."),
    ],
)
def test_events_round_trip_through_the_union(event: object) -> None:
    dumped = event.model_dump()  # type: ignore[attr-defined]
    assert EVENT_ADAPTER.validate_python(dumped) == event
