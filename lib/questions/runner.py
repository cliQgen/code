from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from lib.config import AppConfig, load_config
from lib.config.overrides import AdvancedSettings, apply_advanced
from lib.driver import DriverResult, run_pipeline
from lib.driver.logging import Logger, claim_run
from lib.qgen import BackgroundResearch, ForecastQuestion, run_research
from lib.tokens import TokenUsage

__all__ = [
  "GeneratedQuestion",
  "RunOutcome",
  "RunRequest",
  "SELECT_MEAN_THRESHOLD",
  "TOPIC_PREFIX",
  "run",
  "topic_request",
  "validate_request",
]


# Generation order within a cluster: binomial slots first, then multinomial,
# then ordinal.
_QUESTION_TYPE_ORDER = ("binomial", "multinomial", "ordinal")

# An emit callback receives each progress event as a JSON-serializable
# payload. This module is the single place that translates pipeline objects
# into that plain data, keeping run_pipeline itself presentation-agnostic;
# generate_questions.py renders the events on the terminal
# (lib/questions/terminal.py) and folds them into the run's JSON record
# (lib/questions/record.py).
Emit = Callable[[str, dict[str, Any]], None]

# A topic run has no seed question, so one is synthesized from the topic:
# this prefix on the question, a placeholder resolution criteria, and
# YES / NO answers (see topic_request).
TOPIC_PREFIX = "TOPIC:"


@dataclass
class RunRequest:
  """One generation request: a seed question and how many to generate."""

  question: str
  resolution_criteria: str
  answers: list[str]
  # binomial / multinomial / ordinal -> how many to generate.
  counts: dict[str, int]
  advanced: AdvancedSettings | None = None


def topic_request(
  topic: str, counts: dict[str, int], advanced: AdvancedSettings | None = None
) -> RunRequest:
  """The request for generating from a bare topic instead of a seed
  question: the topic stands in as a synthetic seed."""
  return RunRequest(
    question=TOPIC_PREFIX + topic.strip(),
    resolution_criteria="None given",
    answers=["YES", "NO"],
    counts=counts,
    advanced=advanced,
  )


@dataclass
class GeneratedQuestion:
  """One question that made it through generation, validation and judging."""

  # Slot id: the question's position in the run's generation sequence.
  slot: int
  # binomial / multinomial / ordinal.
  qtype: str
  # "Binomial #2": numbered within its own type.
  label: str
  # The final question with its validator / judge results and the tokens
  # its own stages consumed (research is the run's, see RunOutcome).
  result: DriverResult
  # Mean of its judge scores (None if every judge errored).
  mean_score: float | None
  # "Select best" flag (see _select_best); settled when the run ends.
  selected: bool = False


@dataclass
class RunOutcome:
  """Everything one generation run produced."""

  # The run's log stamp (dMMDDYY_tHHMM, suffixed _2, _3... if another run
  # claimed the same minute); names its log and output files.
  stamp: str
  started: datetime
  log_path: Path
  seed: ForecastQuestion
  # The config the run used, with the request's overrides applied.
  cfg: AppConfig
  # How many questions were requested.
  requested: int
  questions: list[GeneratedQuestion] = field(default_factory=list)
  background_research: BackgroundResearch | None = None
  web_search_used: bool = False
  # Tokens the one shared background-research call consumed.
  research_usage: TokenUsage = field(default_factory=TokenUsage)
  # True when the run was interrupted (Ctrl-C); the questions finished
  # before that are kept.
  cancelled: bool = False
  # The error that ended the run early, if any.
  error: str | None = None


def validate_request(req: RunRequest) -> str | None:
  """Return a human-readable error if the request can't run, else None.

  A question and at least two answers are required, and at least one
  question must be requested.
  """
  if not req.question.strip():
    return "A question is required."
  if len([a for a in req.answers if a.strip()]) < 2:
    return "At least two answers are required."
  if sum(max(0, req.counts.get(t, 0)) for t in _QUESTION_TYPE_ORDER) <= 0:
    return "Select at least one question to generate (all question counts are zero)."
  return None


def _build_template(counts: dict[str, int]) -> list[str]:
  template: list[str] = []
  for qtype in _QUESTION_TYPE_ORDER:
    template.extend([qtype] * int(max(0, counts.get(qtype, 0))))
  return template


def _slot_label(template: list[str], i: int) -> str:
  """Human label for slot `i`, numbered within its own type.

  e.g. the second binomial slot is "Binomial #2", independent of where it
  sits in the overall sequence."""
  qtype = template[i]
  n = template[: i + 1].count(qtype)
  return f"{qtype.title()} #{n}"


def _question_dict(q: ForecastQuestion) -> dict[str, Any]:
  return {
    "question": q.question,
    "resolution_criteria": q.resolution_criteria,
    "answers": list(q.answers),
  }


def _validator_list(results: dict[str, Any]) -> list[dict[str, Any]]:
  return [
    {"name": name, "success": r.success, "explanation": r.explanation}
    for name, r in results.items()
  ]


def _judge_list(results: dict[str, Any]) -> list[dict[str, Any]]:
  return [
    {"name": name, "score": r.score, "explanation": r.explanation}
    for name, r in results.items()
  ]


# "Select best" keeps a question when its mean judge score clears this bar,
# or when it sits in the top half of the run (see _select_best). The
# select_best_threshold setting can override the bar per run.
SELECT_MEAN_THRESHOLD = 7.5


def _mean_judge_score(judge_results: dict[str, Any]) -> float | None:
  scores = [r.score for r in judge_results.values() if isinstance(r.score, (int, float))]
  return sum(scores) / len(scores) if scores else None


def _select_best(
  means: list[float | None], threshold: float = SELECT_MEAN_THRESHOLD
) -> list[bool]:
  """Flag the questions worth keeping: mean judge score >= threshold
  (default 7.5), or in the top half (rounding up) of the run by mean score.
  Questions whose judges all errored (mean None) rank below every scored
  question and can only make the cut via the top-half rule."""
  n = len(means)
  ranked = sorted(
    range(n),
    key=lambda i: means[i] if means[i] is not None else float("-inf"),
    reverse=True,
  )
  top_half = set(ranked[: math.ceil(n / 2)])
  return [
    (means[i] is not None and means[i] >= threshold) or i in top_half
    for i in range(n)
  ]


def _research_dict(research: BackgroundResearch, web_search_used: bool) -> dict[str, Any]:
  # Every research section is prose (str) — see BackgroundResearch. No
  # list() wrapping: list("text") would explode a string into characters.
  return {
    "direct_issue_summary": research.direct_issue_summary,
    "rules_and_procedures": research.rules_and_procedures,
    "key_facts": research.key_facts,
    "recent_developments": research.recent_developments,
    "major_uncertainties": research.major_uncertainties,
    "data_and_indicators": research.data_and_indicators,
    "historical_precedents": research.historical_precedents,
    "adjacent_issue_spaces": research.adjacent_issue_spaces,
    "web_search_used": web_search_used,
  }


def _serialize(name: str, payload: dict[str, Any]) -> dict[str, Any]:
  """Translate one run_pipeline event's native payload into plain data."""
  if name == "generated":
    # Background research is reported once for the whole run (see the
    # research_done event), so per-question we only surface the generated
    # question itself.
    resp = payload["resp"]
    return {"question": _question_dict(resp.forecast_question)}
  if name == "validating":
    return {"attempt": payload["attempt"]}
  if name == "validated":
    return {"attempt": payload["attempt"], "validators": _validator_list(payload["results"])}
  if name == "repairing":
    return {"attempt": payload["attempt"]}
  if name == "repaired":
    return {"attempt": payload["attempt"], "question": _question_dict(payload["question"])}
  if name == "aborted":
    return {"validators": _validator_list(payload["results"])}
  if name == "judged":
    return {"judges": _judge_list(payload["results"])}
  # "generating" and "judging" carry no payload.
  return {}


def run(req: RunRequest, emit: Emit, config_path: str) -> RunOutcome:
  """Run generation for one seed question, reporting progress via `emit`.

  Background research runs once, then each requested slot (binomial →
  multinomial → ordinal) goes through qgen → validate/repair → judge, with
  the running cluster threaded into each slot so qgen, repair, and the
  novelty judge all see "what's been generated so far". Each slot's
  pipeline-level events are forwarded with the slot id attached.

  Events, in order: run_start, research_start, research_done, then per slot
  question_start, generating, generated, (validating, validated, repairing,
  repaired)*, aborted | (judging, judged), question_end; an error event if
  the run dies; and finally run_complete or run_cancelled (same payload:
  how many questions were generated and which slot ids are "select best").

  Returns the run's outcome. A Ctrl-C (KeyboardInterrupt) or a pipeline
  error ends the run early rather than propagating: the outcome keeps every
  question finished before that point and records what happened in
  `cancelled` / `error`.
  """
  seed = ForecastQuestion(
    question=req.question.strip(),
    resolution_criteria=req.resolution_criteria.strip(),
    answers=[a.strip() for a in req.answers if a.strip()],
  )
  cfg = apply_advanced(load_config(config_path), req.advanced)
  template = _build_template(req.counts)
  select_threshold = (
    req.advanced.select_best_threshold
    if req.advanced is not None and req.advanced.select_best_threshold is not None
    else SELECT_MEAN_THRESHOLD
  )

  ts = datetime.now()
  stamp, log_path = claim_run(ts)
  logger = Logger(log_path, append=True)
  logger.log("===== generate_questions run =====")
  overrides = req.advanced.describe() if req.advanced else None
  if overrides:
    logger.log(f"Settings: {overrides}")

  outcome = RunOutcome(
    stamp=stamp, started=ts, log_path=log_path, seed=seed, cfg=cfg,
    requested=len(template),
  )

  emit("run_start", {
    # The run's log stamp; names its log and output files.
    "run": stamp,
    "seed": _question_dict(seed),
    "slots": [
      {"id": i, "type": t, "label": _slot_label(template, i)}
      for i, t in enumerate(template)
    ],
  })

  cluster: list[ForecastQuestion] = []
  try:
    # Background research depends only on the seed, so run it once for the
    # whole cluster and reuse it across every slot.
    emit("research_start", {})
    background_research, web_search_used = run_research(
      seed, cfg.research_model, usage=outcome.research_usage
    )
    outcome.background_research = background_research
    outcome.web_search_used = web_search_used
    logger.log(f"\nBackground research (web search used: {web_search_used}):")
    logger.log(str(background_research))
    emit("research_done", _research_dict(background_research, web_search_used))

    for i, qtype in enumerate(template):
      label = _slot_label(template, i)
      emit("question_start", {"id": i, "type": qtype, "label": label})

      # Forward each pipeline event with this slot's id attached. `_id`
      # binds the current i so the closure isn't captured by reference.
      def on_event(name: str, payload: dict[str, Any], _id: int = i) -> None:
        emit(name, {"id": _id, **_serialize(name, payload)})

      result = run_pipeline(
        question=seed,
        question_type=qtype,
        qgen_model=cfg.qgen_model,
        cluster=cluster,
        logger=logger,
        background_research=background_research,
        web_search_used=web_search_used,
        on_event=on_event,
        cfg=cfg,
      )
      if result is not None:
        cluster.append(result.question)
        outcome.questions.append(GeneratedQuestion(
          slot=i, qtype=qtype, label=label, result=result,
          mean_score=_mean_judge_score(result.judge_results),
        ))
      emit("question_end", {"id": i, "ok": result is not None})
  except KeyboardInterrupt:
    outcome.cancelled = True
    logger.log("\nRun interrupted by user; keeping work finished so far.")
  except Exception as exc:  # report it rather than losing the finished questions
    outcome.error = str(exc) or repr(exc)
    logger.log(f"ERROR: {exc!r}")
    emit("error", {"message": outcome.error})
  finally:
    selected = _select_best(
      [q.mean_score for q in outcome.questions], select_threshold
    )
    for q, sel in zip(outcome.questions, selected):
      q.selected = sel
    emit("run_cancelled" if outcome.cancelled else "run_complete", {
      "generated": len(outcome.questions),
      # Slot ids of the "select best" questions.
      "selected": [q.slot for q in outcome.questions if q.selected],
    })
    logger.close()
  return outcome
