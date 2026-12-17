from __future__ import annotations

from lib.qgen.models import Model
from lib.qgen.types import ForecastQuestion
from lib.tokens import TokenUsage
from lib.validator.types import ValidatorResult

from .prompts import build_repair_prompt
from .repair import execute_repair
from .types import RepairResp


def repair(
  forecast_question: ForecastQuestion,
  validation_results: dict[str, ValidatorResult],
  question_type: str,
  cluster: list[ForecastQuestion],
  model: Model,
  timezone: str = "PDT",
  usage: TokenUsage | None = None,
) -> RepairResp:
  # Step 1: Build the repair prompt from the question, the check results,
  # the question_type (selects the right prompts/repair/*.txt file), and
  # the cluster (previously generated questions for this seed — the
  # repaired question should remain substantially different from them).
  repair_prompt = build_repair_prompt(
    forecast_question, validation_results, question_type, cluster, timezone=timezone
  )

  # Step 2: Execute repair, dispatched by model type.
  check_names = list(validation_results.keys())
  content = execute_repair(repair_prompt, model, check_names, usage=usage)

  # Step 3: Assemble the public-facing response.
  repaired_question = ForecastQuestion(
    question=content.question,
    resolution_criteria=content.resolution_criteria,
    answers=content.answers,
  )

  return RepairResp(
    model=model.version,
    overall_plan=content.overall_plan,
    per_check_plan=content.per_check_plan,
    question=repaired_question,
  )
