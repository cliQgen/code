"""The JSON record of one generate_questions.py run.

RunRecorder folds the run's event stream (lib/questions/runner.py) into one
JSON-ready object — the same stream the terminal output is rendered from, so
the record holds what was shown: each question's final text, validator and
judge results, whether it finished, and its "select best" flag. The CSV /
XLSX outputs only carry the finished questions' text; the
record is where everything else about the run is kept.

Record shape:

  {"kind": "run", "run": <log stamp>, "started", "finished",
   "mode": "question" | "topic", "seed": {question, resolution_criteria,
   answers}, "research": {<eight sections>, web_search_used} | null,
   "generated", "cancelled", "error",
   "questions": [{id, type, label, question, resolution_criteria, answers,
                  validators, judges, ok, selected}]}

generate_questions.py adds the run's settings and each question's mean
judge score.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from .runner import TOPIC_PREFIX


def _now() -> str:
  return datetime.now().isoformat(timespec="seconds")


def _question_fields(q: dict | None) -> dict[str, Any]:
  q = q or {}
  return {
    "question": q.get("question"),
    "resolution_criteria": q.get("resolution_criteria"),
    "answers": list(q.get("answers") or []),
  }


class RunRecorder:
  """Folds one run's event stream into its record.

  Feed it every event the run emits, in order, then call `finish`. Events
  before run_start, or for unknown slots, are ignored."""

  def __init__(self) -> None:
    self.record: dict[str, Any] | None = None
    self._by_id: dict[int, dict[str, Any]] = {}

  def _slot(self, data: dict) -> dict[str, Any] | None:
    try:
      return self._by_id.get(int(data.get("id")))  # type: ignore[arg-type]
    except (TypeError, ValueError):
      return None

  def event(self, name: str, data: dict | None) -> None:
    d = data or {}
    if name == "run_start":
      seed = d.get("seed") or {}
      topic = str(seed.get("question") or "").startswith(TOPIC_PREFIX)
      self.record = {
        "kind": "run", "run": d.get("run"), "started": _now(),
        "mode": "topic" if topic else "question", "seed": seed,
        "research": None,
        "questions": [], "generated": 0, "cancelled": False, "error": None,
      }
      self._by_id = {}
      for s in d.get("slots") or []:
        q = {
          "id": s.get("id"), "type": s.get("type"), "label": s.get("label"),
          **_question_fields(None),
          "validators": [], "judges": [],
          "ok": None, "selected": False,
        }
        self._by_id[q["id"]] = q
      return
    if self.record is None:
      return
    if name == "research_done":
      self.record["research"] = dict(d)
    elif name in ("generated", "repaired"):
      q = self._slot(d)
      if q is not None:
        q.update(_question_fields(d.get("question")))
    elif name in ("validated", "aborted"):
      q = self._slot(d)
      if q is not None:
        q["validators"] = list(d.get("validators") or [])
    elif name == "judged":
      q = self._slot(d)
      if q is not None:
        q["judges"] = list(d.get("judges") or [])
    elif name == "question_end":
      q = self._slot(d)
      if q is not None:
        q["ok"] = bool(d.get("ok"))
    elif name in ("run_complete", "run_cancelled"):
      self.record["cancelled"] = name == "run_cancelled"
      self.record["generated"] = int(d.get("generated") or 0)
      selected = set(d.get("selected") or [])
      for q in self._by_id.values():
        q["selected"] = q["id"] in selected
    elif name == "error":
      self.record["error"] = d.get("message") or "Pipeline error."

  def finish(self) -> dict[str, Any] | None:
    """The finished record, or None if the run never started. Only
    questions that settled (finished or dropped) are kept — a slot the run
    never reached, or was interrupted in the middle of, is left out."""
    if self.record is None:
      return None
    self.record["questions"] = [
      q for q in self._by_id.values() if q.get("ok") is not None and q.get("question")
    ]
    self.record["finished"] = _now()
    return self.record
