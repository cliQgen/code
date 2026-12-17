from __future__ import annotations

import json
import os

from google import genai
from google.genai import types

from lib.qgen.gemini_schema import to_gemini_schema

from .schemas import judge_result_schema
from .types import JudgeResult


_SYSTEM = (
  "You are an expert forecasting-question judge. "
  "Return only the structured evaluation."
)


def _get_gemini_client() -> genai.Client:
  return genai.Client(api_key=os.environ["GEMINI_API_KEY"])


def gemini_judge(version: str, judge_name: str, prompt: str) -> JudgeResult:
  """Run a single judge prompt through Gemini and return its scored result.

  Reuses `to_gemini_schema` (the same adapter qgen uses) to strip the
  `additionalProperties` keyword Gemini's `response_schema` rejects."""
  client = _get_gemini_client()

  response = client.models.generate_content(
    model=version,
    contents=prompt,
    config=types.GenerateContentConfig(
      system_instruction=_SYSTEM,
      response_mime_type="application/json",
      response_schema=to_gemini_schema(judge_result_schema()),
    ),
  )

  data = json.loads(response.text)
  return JudgeResult(
    score=int(data["score"]),
    explanation=str(data["explanation"]),
  )
