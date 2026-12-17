from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from lib.qgen.prompts import format_cluster_questions
from lib.qgen.types import ForecastQuestion
from lib.validator.types import ValidatorResult


PROMPTS_DIR = Path(__file__).resolve().parent.parent.parent / "prompts"

# Folder under prompts/ that holds one repair prompt per question_type.
_REPAIR_PROMPT_DIR = "repair"

_VALID_QUESTION_TYPES: set[str] = {"binomial", "multinomial", "ordinal"}


@lru_cache(maxsize=None)
def load_prompt_template(rel_path: str) -> str:
  return (PROMPTS_DIR / rel_path).read_text(encoding="utf-8")


def build_repair_prompt(
  question: ForecastQuestion,
  validation_results: dict[str, ValidatorResult],
  question_type: str,
  cluster: list[ForecastQuestion],
  timezone: str = "PDT",
) -> str:
  if question_type not in _VALID_QUESTION_TYPES:
    raise ValueError(
      f"Unknown question_type '{question_type}'. "
      f"Expected one of: {', '.join(sorted(_VALID_QUESTION_TYPES))}"
    )
  template = load_prompt_template(f"{_REPAIR_PROMPT_DIR}/{question_type}.txt")
  return template.format(
    question=str(question),
    check_results=_format_check_results(validation_results),
    timezone=timezone,
    # Share the prior-questions formatter with qgen so both prompts render
    # cluster context identically.
    prior_questions=format_cluster_questions(cluster),
  )


def _format_check_results(
  validation_results: dict[str, ValidatorResult],
) -> str:
  if not validation_results:
    return "- None"

  blocks: list[str] = []
  for name, result in validation_results.items():
    status = "PASS" if result.success else "FAIL"
    blocks.append(
      f"[{name}] {status}\nReasoning: {result.explanation}"
    )
  return "\n\n".join(blocks)
