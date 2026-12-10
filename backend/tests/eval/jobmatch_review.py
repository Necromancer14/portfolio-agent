"""T4.8 review sheet: written by the eval, filled in by Maaz, scored here.

    .venv/Scripts/python.exe -m tests.eval.jobmatch_review [path-to-tsv]

The sheet (tests/eval/jobmatch_review.tsv, gitignored) has one row per requirement with the
columns jd, requirement, verdict, evidence, agree. Maaz fills `agree` with y or n. This prints
the agreement percentage and the number of "strong" rows without a citation (must be 0); the exit
code is 1 when that count is above 0, when any row is unreviewed, or when agreement is under 90%.
"""

import csv
import sys
from dataclasses import dataclass
from pathlib import Path

REVIEW_PATH = Path(__file__).resolve().parent / "jobmatch_review.tsv"
COLUMNS = ["jd", "requirement", "verdict", "evidence", "agree"]
TARGET = 90.0
YES = {"y", "yes", "1"}
NO = {"n", "no", "0"}


def cell(text: str) -> str:
    """One TSV cell: tabs and line breaks become spaces."""
    return " ".join(text.split())


def evidence_summary(claims: list[tuple[str, list[str]]]) -> str:
    """'claim text [chunk-id, chunk-id] | next claim [id]'; empty when there is no evidence."""
    return cell(" | ".join(f"{text} [{', '.join(ids)}]" for text, ids in claims))


def write_review(rows: list[tuple[str, str, str, str]], path: Path = REVIEW_PATH) -> None:
    """Start the sheet over with `rows`: (jd id, requirement, verdict, evidence summary); the
    agree column starts empty."""
    path.unlink(missing_ok=True)
    append_review(rows, path)


def append_review(rows: list[tuple[str, str, str, str]], path: Path = REVIEW_PATH) -> None:
    """Add rows to the sheet (header first if the file is new), keeping what is there, so one
    job description's rows are saved the moment it finishes."""
    new = not path.is_file()
    with path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        if new:
            writer.writerow(COLUMNS)
        for jd, requirement, verdict, evidence in rows:
            writer.writerow([cell(jd), cell(requirement), verdict, evidence, ""])


def reviewed_jds(path: Path = REVIEW_PATH) -> set[str]:
    """The job description ids already in the sheet (finished runs, skipped on a rerun)."""
    if not path.is_file():
        return set()
    with path.open(encoding="utf-8", newline="") as f:
        return {row["jd"] for row in csv.DictReader(f, delimiter="\t")}


@dataclass(frozen=True)
class Score:
    rows: int
    reviewed: int
    agreed: int
    unreadable: int  # an agree cell that is neither yes nor no
    strong_without_citation: int

    @property
    def agreement(self) -> float:
        return 100.0 * self.agreed / self.reviewed if self.reviewed else 0.0

    @property
    def passed(self) -> bool:
        return (
            self.strong_without_citation == 0
            and self.reviewed == self.rows
            and self.unreadable == 0
            and self.agreement >= TARGET
        )


def score(path: Path = REVIEW_PATH) -> Score:
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    reviewed = agreed = unreadable = bare_strong = 0
    for row in rows:
        if row["verdict"] == "strong" and "[" not in (row["evidence"] or ""):
            bare_strong += 1
        answer = (row["agree"] or "").strip().casefold()
        if answer in YES:
            reviewed, agreed = reviewed + 1, agreed + 1
        elif answer in NO:
            reviewed += 1
        elif answer:
            unreadable += 1
    return Score(len(rows), reviewed, agreed, unreadable, bare_strong)


def main(argv: list[str]) -> int:
    path = Path(argv[1]) if len(argv) > 1 else REVIEW_PATH
    if not path.is_file():
        print(f"No review sheet at {path}. Run the T4.8 eval first.")
        return 1
    s = score(path)
    print(f"rows: {s.rows}, reviewed: {s.reviewed}, unreadable agree cells: {s.unreadable}")
    print(f"agreement: {s.agreement:.1f}% ({s.agreed}/{s.reviewed}), target {TARGET:.0f}%")
    print(f"strong without a citation: {s.strong_without_citation} (must be 0)")
    print("PASS" if s.passed else "NOT PASSED (see the counts above)")
    return 0 if s.passed else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
