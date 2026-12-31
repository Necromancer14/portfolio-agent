import { readFileSync } from "node:fs";
import { resolve } from "node:path";

import { expect, test } from "vitest";

import { EVENT_ENUMS, EVENT_FIELDS, EVENT_NAMES, OBJECT_FIELDS, VERDICTS } from "../lib/types";

// The schema is exported from the backend's Pydantic models (app/api/events.py).
type Property = { const?: string; enum?: string[] };
type Definition = { properties: Record<string, Property>; required: string[] };
const schema = JSON.parse(
  readFileSync(resolve(__dirname, "../lib/events.schema.json"), "utf-8"),
) as { $defs: Record<string, Definition> };

const REGENERATE =
  "Regenerate the schema (backend: python -m pytest tests/unit/test_event_schema.py " +
  "--update-event-schema) and update lib/types.ts.";

const byEvent = new Map<string, Definition>();
for (const [defName, def] of Object.entries(schema.$defs)) {
  const tag = def.properties.event?.const;
  if (tag) byEvent.set(tag, def);
  else expect(defName, `unexpected schema definition. ${REGENERATE}`).toBeOneOf(Object.keys(OBJECT_FIELDS));
}

// T8.6 (frontend half): lib/types.ts matches the generated schema; fails on drift either way.
test("T8.6 the same events exist on both sides", () => {
  expect([...byEvent.keys()].sort(), REGENERATE).toEqual([...EVENT_NAMES].sort());
});

test("T8.6 every event has the same fields on both sides", () => {
  for (const name of EVENT_NAMES) {
    const def = byEvent.get(name);
    expect(def, `${name}: missing in schema`).toBeDefined();
    expect(Object.keys(def!.properties).sort(), `${name}. ${REGENERATE}`).toEqual(
      Object.keys(EVENT_FIELDS[name]).sort(),
    );
    expect([...def!.required].sort(), `${name}: all fields are always sent`).toEqual(
      Object.keys(def!.properties).sort(),
    );
  }
});

test("T8.6 enum-valued fields have the same allowed values on both sides", () => {
  const enums = EVENT_ENUMS as Record<string, Record<string, readonly string[]>>;
  for (const name of EVENT_NAMES) {
    const def = byEvent.get(name)!;
    const inSchema = Object.fromEntries(
      Object.entries(def.properties)
        .filter(([field, prop]) => field !== "event" && prop.enum)
        .map(([field, prop]) => [field, [...prop.enum!].sort()]),
    );
    const inTypes = Object.fromEntries(
      Object.entries(enums[name] ?? {}).map(([field, values]) => [field, [...values].sort()]),
    );
    expect(inTypes, `${name}. ${REGENERATE}`).toEqual(inSchema);
  }
});

test("T8.6 the objects inside events have the same fields on both sides", () => {
  for (const [name, fields] of Object.entries(OBJECT_FIELDS)) {
    expect(Object.keys(schema.$defs[name].properties).sort(), `${name}. ${REGENERATE}`).toEqual(
      Object.keys(fields).sort(),
    );
  }
  expect(schema.$defs.JobMatchRow.properties.verdict.enum, REGENERATE).toEqual([...VERDICTS]);
});
