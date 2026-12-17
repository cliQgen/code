from __future__ import annotations

from dataclasses import dataclass, field

from lib.judge.types import JudgeResult
from lib.qgen.types import ForecastQuestion
from lib.tokens import TokenConsumption
from lib.validator.types import ValidatorResult


@dataclass
class DriverResult:
  question: ForecastQuestion
  validator_results: dict[str, ValidatorResult]
  judge_results: dict[str, JudgeResult]
  token_consumption: TokenConsumption = field(default_factory=TokenConsumption)
