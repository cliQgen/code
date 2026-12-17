from __future__ import annotations

import csv
from pathlib import Path

from lib.driver.output import ANSWER_DELIM, CSV_DELIM
from lib.qgen.types import ForecastQuestion


def load_seeds(seed_filepath: str | Path) -> list[ForecastQuestion]:
  """Load a seed CSV into a list of ForecastQuestion, in file order.

  The CSV is pipe-delimited with a header row and three columns:
    question | resolution_criteria | answers
  where `answers` is a `§§§`-joined list of answer strings. A row may leave
  `resolution_criteria` and `answers` empty to seed a cluster from a bare
  topic (e.g. `US Midterm Elections||`). A seed's 1-based position in this
  list is its seed number everywhere else (output CSV, manifest, logs).
  """
  path = Path(seed_filepath)
  questions: list[ForecastQuestion] = []
  with open(path, encoding="utf-8-sig") as f:
    reader = csv.DictReader(f, delimiter=CSV_DELIM, skipinitialspace=True)
    # Strip whitespace from header names (guards against hand-edited CSVs).
    reader.fieldnames = [name.strip() for name in reader.fieldnames or []]
    missing = [
      c for c in ("question", "resolution_criteria", "answers")
      if c not in reader.fieldnames
    ]
    if missing:
      raise ValueError(
        f"{path} is not a seed CSV: missing column(s) {', '.join(missing)} "
        f"(expected a pipe-delimited header 'question|resolution_criteria|answers')."
      )
    for row in reader:
      answers_cell = (row["answers"] or "").strip()
      answers = [a.strip() for a in answers_cell.split(ANSWER_DELIM) if a.strip()]
      questions.append(ForecastQuestion(
        question=(row["question"] or "").strip(),
        resolution_criteria=(row["resolution_criteria"] or "").strip(),
        answers=answers,
      ))
  return questions
