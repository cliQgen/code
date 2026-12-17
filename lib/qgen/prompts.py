from __future__ import annotations

import os
from datetime import date
from functools import lru_cache
from pathlib import Path

from .types import BackgroundResearch, ForecastQuestion


# QGEN_PROMPTS_DIR (optional) points the generation/research prompt loader at
# an alternative prompts tree (same layout as prompts/). Used for scoped
# experiments such as a steered top-up; validators, repair, and judges keep
# loading from the repo prompts/ directory regardless.
PROMPTS_DIR = Path(
  os.environ.get("QGEN_PROMPTS_DIR")
  or Path(__file__).resolve().parent.parent.parent / "prompts"
)

# Folder under prompts/ that holds the qgen-stage prompts:
# background_research_tree_model.txt, and one prompt per question_type
# (binomial.txt / multinomial.txt / ordinal.txt).
_QGEN_PROMPT_DIR = "qgen"

_VALID_QUESTION_TYPES: set[str] = {"binomial", "multinomial", "ordinal"}


@lru_cache(maxsize=None)
def load_prompt_template(rel_path: str) -> str:
  return (PROMPTS_DIR / rel_path).read_text(encoding="utf-8")


def build_background_research_prompt(question: str) -> str:
  # Callers pass `str(forecast_question)` so the template sees the full
  # multi-line rendering (Question / Resolution criteria / Answer N).
  template = load_prompt_template(f"{_QGEN_PROMPT_DIR}/background_research_tree_model.txt")
  return template.format(question=question)


def build_question_generation_prompt(
  question: str,
  background_research: BackgroundResearch,
  question_type: str,
  cluster: list[ForecastQuestion],
  timezone: str = "PDT",
  today: date | None = None,
) -> str:
  if question_type not in _VALID_QUESTION_TYPES:
    raise ValueError(
      f"Unknown question_type '{question_type}'. "
      f"Expected one of: {', '.join(sorted(_VALID_QUESTION_TYPES))}"
    )
  template = load_prompt_template(f"{_QGEN_PROMPT_DIR}/{question_type}.txt")
  # `today_date` anchors the generator so it produces a question resolving
  # in the future; defaults to the current date (mirrors the resolver's
  # `(today or date.today()).isoformat()` convention). Only binomial.txt
  # references it today, but it is harmless for templates that don't.
  #
  # Surface all eight research sections to the generator. Every section is
  # prose (str) since the BackgroundResearch fields moved off list[str], so
  # they all pass through as-is; `_section` only substitutes "None" for an
  # empty section.
  return template.format(
    question=question,
    today_date=(today or date.today()).isoformat(),
    timezone=timezone,
    prior_questions=format_cluster_questions(cluster),
    direct_issue_summary=_section(background_research.direct_issue_summary),
    rules_and_procedures=_section(background_research.rules_and_procedures),
    key_facts=_section(background_research.key_facts),
    recent_developments=_section(background_research.recent_developments),
    major_uncertainties=_section(background_research.major_uncertainties),
    data_and_indicators=_section(background_research.data_and_indicators),
    historical_precedents=_section(background_research.historical_precedents),
    adjacent_issue_spaces=_section(background_research.adjacent_issue_spaces),
  )


def format_cluster_questions(cluster: list[ForecastQuestion]) -> str:
  # Used by both qgen and repair prompts to populate the
  # "Previously Generated Questions" section. Renders each prior question
  # as its full multi-line ForecastQuestion block, separated by rules so
  # the model can distinguish them.
  if not cluster:
    return "(No questions generated yet for this cluster.)"
  parts = []
  for i, q in enumerate(cluster, 1):
    parts.append(f"--- Prior question {i} ---\n{q}")
  return "\n\n".join(parts)


def _section(text: str) -> str:
  """A research section for prompt interpolation; "None" when empty.

  Sections are prose strings. (The old _format_bullets, from when these
  fields were list[str], iterated its argument — on a string that emits one
  bullet per character.)"""
  return text if text else "None"
