import { stations, type Message } from "../lib/chat";

const QUESTION = [
  "Understanding your question",
  "Searching Maaz's portfolio and code",
  "Writing the answer",
  "Checking it against the sources",
];
const JOB = [
  "Receiving the job description",
  "Finding evidence for each requirement",
  "Judging each match",
  "Checking it against the sources",
];

type Props = { message: Message; isJob: boolean };

// The waiting line. When the request fails, the same line is cut where it stopped.
export default function Stations({ message, isJob }: Props) {
  const states = stations(message);
  return (
    <ol className="stations" aria-label="Progress">
      {(isJob ? JOB : QUESTION).map((label, i) => (
        <li key={label} data-state={states[i]}>
          {label}
        </li>
      ))}
    </ol>
  );
}
