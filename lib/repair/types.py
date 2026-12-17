from __future__ import annotations

from dataclasses import dataclass

from lib.qgen.types import ForecastQuestion


# Structured output of the repair stage.
#
# This is the semantic content returned by the model after it has seen
# a forecasting question and the results of each validator check.
# Like QGenContent, this is provider-agnostic.
@dataclass
class RepairContent:
  # Plan for the overall repair attempt.
  overall_plan: str

  # Map from validator check name to the plan for that check.
  #
  # If the check succeeded, the plan should ensure that the repaired
  # forecasting question still passes the check. If the check failed,
  # the plan should describe how the repaired question will address it.
  per_check_plan: dict[str, str]

  # The repaired forecasting question text. Should include the
  # resolution date.
  question: str

  # Resolution criteria for the repaired question. Like QGenContent's
  # resolution_criteria, this usually opens with a sentence or two of
  # background context situating the question (what it is about, why it
  # is timely, often with a source link or an "as of launch" baseline
  # value) before the precise resolution procedure; the repair preserves
  # this opening context when present and adds it when missing.
  resolution_criteria: str

  # Multiple-choice answer set for the repaired question. Must follow the
  # question-type constraints listed in Section 2 of the repair prompt:
  # binomial → exactly ["YES", "NO"]; multinomial → named options;
  # ordinal → contiguous bins.
  answers: list[str]


# Final application-level repair response.
@dataclass
class RepairResp:
  # Name of the model used to generate the repair (e.g. "gpt-5.4").
  model: str

  # Plan for the overall repair attempt.
  overall_plan: str

  # Map from validator check name to the plan for that check.
  per_check_plan: dict[str, str]

  # The repaired forecasting question artifact.
  question: ForecastQuestion

  def __str__(self) -> str:
    lines = [
      f"Model: {self.model}",
      "",
      f"Overall plan:\n{self.overall_plan}",
      "",
      "Per-check plan:",
    ]
    for check_name, plan in self.per_check_plan.items():
      lines.append(f"\n[{check_name}]")
      lines.append(plan)
    lines.append("")
    lines.append(str(self.question))
    return "\n".join(lines)
