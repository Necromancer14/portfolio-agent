import type { Message } from "../lib/chat";
import type { Citation, Verdict } from "../lib/types";
import { Cites } from "./Answer";

export const VERDICT_LABEL: Record<Verdict, string> = { strong: "Strong", partial: "Partial", gap: "Gap" };
export const GAP_TEXT = "No evidence found in the public content.";

type Props = { match: NonNullable<Message["jobMatch"]>; citations: Citation[] };

// One row per requirement. On a phone the CSS stacks the cells of a row, and browsers drop table
// semantics when `display` changes, so the roles are written out.
export default function JobMatchTable({ match, citations }: Props) {
  return (
    <table className="job-match" role="table">
      <caption>{match.role_title ? `Job match: ${match.role_title}` : "Job match"}</caption>
      <thead role="rowgroup">
        <tr role="row">
          <th role="columnheader" scope="col">
            Requirement
          </th>
          <th role="columnheader" scope="col">
            Verdict
          </th>
          <th role="columnheader" scope="col">
            Evidence
          </th>
        </tr>
      </thead>
      <tbody role="rowgroup">
        {match.matches.map((row, i) => (
          <tr key={i} role="row">
            <th role="rowheader" scope="row">
              {row.requirement}
            </th>
            <td role="cell">
              <span className="verdict" data-testid="verdict" data-verdict={row.verdict}>
                {VERDICT_LABEL[row.verdict]}
              </span>
            </td>
            <td role="cell">
              {row.evidence.length === 0 && <p className="muted">{GAP_TEXT}</p>}
              {row.evidence.map((item, j) => (
                <p key={j}>
                  {item.text}
                  <Cites sources={item.sources} citations={citations} />
                </p>
              ))}
            </td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}
