from __future__ import annotations

from dataclasses import dataclass

from pydantic import BaseModel, Field


@dataclass
class JudgeResult:
  score: int
  explanation: str


class JudgeResultModel(BaseModel):
  score: int = Field(description="Integer score assigned by the judge.")
  explanation: str = Field(description="Short explanation for the score.")