from __future__ import annotations

from typing import Any


def judge_result_schema() -> dict[str, Any]:
  """Raw JSON Schema for a judge result, shared across providers.

  The OpenAI judge provider uses the `JudgeResultModel` pydantic model with
  `responses.parse`, but the Claude and Gemini providers need a plain JSON
  Schema dict to wrap in their own structured-output formats (Anthropic
  tool `input_schema`, Gemini `response_schema`). This mirrors the
  validator stage's `validator_result_schema`.
  """
  return {
    "type": "object",
    "properties": {
      "score": {
        "type": "integer",
        "description": "Integer score assigned by the judge.",
      },
      "explanation": {
        "type": "string",
        "description": "Short explanation for the score.",
      },
    },
    "required": ["score", "explanation"],
    "additionalProperties": False,
  }
