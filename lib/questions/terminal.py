"""Terminal rendering of a generate_questions.py run.

TerminalRenderer turns the run's event stream (lib/questions/runner.py)
into progress lines: the research step, then for each requested question
its generation, every validation / repair round, the judges' scores, and
the finished question itself.

Verbosity: 0 prints nothing (errors still go to stderr), 1 is the default
progress view, 2 adds the background research text and every validator and
judge explanation. Whatever the level, the complete exchange is in the
run's log file and its JSON record.
"""

from __future__ import annotations

import shutil
import sys
import textwrap
import time
from typing import Any, TextIO

from .runner import TOPIC_PREFIX

_RESEARCH_SECTIONS = (
  ("direct_issue_summary", "Direct issue summary"),
  ("rules_and_procedures", "Rules, procedures, and resolution mechanics"),
  ("key_facts", "Key facts and durable background conditions"),
  ("recent_developments", "Recent developments"),
  ("major_uncertainties", "Major uncertainties and live decision points"),
  ("data_and_indicators", "Data, indicators, and tracking sources"),
  ("historical_precedents", "Historical precedents and analogies"),
  ("adjacent_issue_spaces", "Adjacent issue spaces"),
)


def fmt_duration(seconds: float) -> str:
  s = int(round(seconds))
  if s < 60:
    return f"{s}s"
  m, s = divmod(s, 60)
  if m < 60:
    return f"{m}m{s:02d}s"
  h, m = divmod(m, 60)
  return f"{h}h{m:02d}m"


def _width() -> int:
  return max(60, min(100, shutil.get_terminal_size((100, 24)).columns))


def wrap(text: str, indent: str) -> str:
  """`text` wrapped to the terminal, every line indented; paragraph breaks
  are kept."""
  width = _width()
  out: list[str] = []
  for para in str(text).splitlines() or [""]:
    if not para.strip():
      out.append("")
      continue
    out.extend(textwrap.wrap(
      para, width=width, initial_indent=indent, subsequent_indent=indent,
      break_long_words=False, break_on_hyphens=False,
    ) or [indent])
  return "\n".join(out)


def format_question(q: dict[str, Any], indent: str = "  ") -> str:
  """A question's public fields as an indented block."""
  inner = indent + "  "
  lines = [f"{indent}Question:", wrap(q.get("question") or "", inner)]
  if (q.get("resolution_criteria") or "").strip():
    lines += [f"{indent}Resolution criteria:", wrap(q["resolution_criteria"], inner)]
  lines.append(f"{indent}Answers:")
  for a in q.get("answers") or []:
    lines.append(textwrap.fill(
      str(a), width=_width(), initial_indent=f"{inner}- ",
      subsequent_indent=f"{inner}  ", break_long_words=False, break_on_hyphens=False,
    ))
  return "\n".join(lines)


def mean_score(judges: list[dict[str, Any]]) -> float | None:
  scores = [j["score"] for j in judges if isinstance(j.get("score"), (int, float))]
  return sum(scores) / len(scores) if scores else None


class TerminalRenderer:
  """Prints a run's events as they arrive. Feed every event to `event`."""

  def __init__(self, out: TextIO | None = None, verbosity: int = 1) -> None:
    self._out = out if out is not None else sys.stdout
    self._verbosity = verbosity
    # In-progress hints ("generating...") are drawn on a line that the
    # stage's result then overwrites — only when writing to a terminal, so
    # piped / redirected output holds just the results.
    self._tty = bool(getattr(self._out, "isatty", lambda: False)())
    self._status_shown = False
    self._total = 0
    self._slots: dict[int, dict[str, Any]] = {}
    self._questions: dict[int, dict[str, Any]] = {}
    self._stage_t0 = time.monotonic()
    self._question_t0 = time.monotonic()

  # ---- low-level output ----

  def _clear_status(self) -> None:
    if self._status_shown:
      self._out.write("\r\033[K")
      self._status_shown = False

  def _line(self, text: str = "") -> None:
    if self._verbosity < 1:
      return
    self._clear_status()
    self._out.write(text + "\n")
    self._out.flush()

  def _status(self, text: str) -> None:
    """Start a stage: remember when, and show a transient hint on a tty."""
    self._stage_t0 = time.monotonic()
    if self._verbosity < 1 or not self._tty:
      return
    self._clear_status()
    self._out.write(text)
    self._out.flush()
    self._status_shown = True

  def _took(self) -> str:
    return fmt_duration(time.monotonic() - self._stage_t0)

  # ---- events ----

  def event(self, name: str, data: dict[str, Any] | None) -> None:
    d = data or {}
    handler = getattr(self, f"_on_{name}", None)
    if handler is not None:
      handler(d)

  def _on_run_start(self, d: dict) -> None:
    slots = d.get("slots") or []
    self._total = len(slots)
    self._slots = {s["id"]: s for s in slots}
    seed = d.get("seed") or {}
    question = str(seed.get("question") or "")
    self._line(f"Run {d.get('run')}")
    if question.startswith(TOPIC_PREFIX):
      self._line("Topic:")
      self._line(wrap(question[len(TOPIC_PREFIX):].strip(), "  "))
    else:
      self._line("Seed question:")
      self._line(format_question(seed))
    self._line("Generating " + ", ".join(s["label"] for s in slots) + ".")
    self._line()

  def _on_research_start(self, d: dict) -> None:
    self._status("Background research...")

  def _on_research_done(self, d: dict) -> None:
    search = "web search used" if d.get("web_search_used") else "NO web search used"
    self._line(f"Background research done ({self._took()}, {search}).")
    if self._verbosity >= 2:
      for key, title in _RESEARCH_SECTIONS:
        self._line(f"  {title}:")
        self._line(wrap(d.get(key) or "(none)", "    "))

  def _on_question_start(self, d: dict) -> None:
    self._question_t0 = time.monotonic()
    self._line()
    self._line(f"[{d['id'] + 1}/{self._total}] {d.get('label')}")

  def _on_generating(self, d: dict) -> None:
    self._status("  generating...")

  def _on_generated(self, d: dict) -> None:
    self._questions[d["id"]] = d.get("question") or {}
    self._line(f"  generated ({self._took()}):")
    self._line(wrap(self._questions[d["id"]].get("question") or "", "    "))

  def _on_validating(self, d: dict) -> None:
    self._status(f"  validating (round {d.get('attempt', 0) + 1})...")

  def _on_validated(self, d: dict) -> None:
    validators = d.get("validators") or []
    failed = [v for v in validators if not v.get("success")]
    passed = len(validators) - len(failed)
    line = (
      f"  validation {d.get('attempt', 0) + 1} ({self._took()}): "
      f"{passed}/{len(validators)} passed"
    )
    if failed and self._verbosity < 2:
      line += "; failed: " + ", ".join(v["name"] for v in failed)
    self._line(line)
    if self._verbosity >= 2:
      for v in validators:
        self._line(f"    [{'pass' if v.get('success') else 'FAIL'}] {v['name']}")
        self._line(wrap(v.get("explanation") or "", "        "))

  def _on_repairing(self, d: dict) -> None:
    self._status(f"  repairing (attempt {d.get('attempt', 0) + 1})...")

  def _on_repaired(self, d: dict) -> None:
    self._questions[d["id"]] = d.get("question") or {}
    self._line(f"  repair {d.get('attempt', 0) + 1} ({self._took()}):")
    self._line(wrap(self._questions[d["id"]].get("question") or "", "    "))

  def _on_aborted(self, d: dict) -> None:
    failed = [v["name"] for v in d.get("validators") or [] if not v.get("success")]
    self._line(
      "  DROPPED: validators still failing with no repair attempts left"
      + (f" ({', '.join(failed)})." if failed else ".")
    )

  def _on_judging(self, d: dict) -> None:
    self._status("  judging...")

  def _on_judged(self, d: dict) -> None:
    judges = d.get("judges") or []
    mean = mean_score(judges)
    head = f"  judged ({self._took()}): mean " + ("n/a" if mean is None else f"{mean:.2f}")
    if self._verbosity >= 2:
      self._line(head)
      for j in judges:
        self._line(f"    [{j.get('score')}] {j['name']}")
        self._line(wrap(j.get("explanation") or "", "        "))
    else:
      self._line(wrap(
        head + " - " + ", ".join(f"{j['name']} {j.get('score')}" for j in judges),
        "",
      ).replace("\n", "\n    "))

  def _on_question_end(self, d: dict) -> None:
    took = fmt_duration(time.monotonic() - self._question_t0)
    label = self._slots.get(d["id"], {}).get("label", "question")
    if d.get("ok"):
      self._line(f"  {label} finished in {took}:")
      self._line(format_question(self._questions.get(d["id"], {}), "    "))
    else:
      self._line(f"  {label} dropped after {took}.")

  def _on_error(self, d: dict) -> None:
    # Errors are shown at every verbosity, on stderr.
    self._clear_status()
    self._out.flush()
    print(f"ERROR: {d.get('message')}", file=sys.stderr, flush=True)

  def _on_run_complete(self, d: dict) -> None:
    self._clear_status()
    self._out.flush()

  def _on_run_cancelled(self, d: dict) -> None:
    self._clear_status()
    self._out.flush()
