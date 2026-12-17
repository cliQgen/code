from __future__ import annotations

import json
import os

from google import genai
from google.genai import types

from lib.qgen.gemini_schema import to_gemini_schema
from lib.qgen.model_params import gemini_config_kwargs
from lib.qgen.models import Model
from lib.tokens import TokenUsage

from .schemas import repair_content_schema
from .types import RepairContent


def _get_gemini_client() -> genai.Client:
  return genai.Client(api_key=os.environ["GEMINI_API_KEY"])


def gemini_repair(
  prompt: str,
  model: Model,
  check_names: list[str],
  usage: TokenUsage | None = None,
) -> RepairContent:
  client = _get_gemini_client()

  raw_schema = repair_content_schema(check_names)

  response = client.models.generate_content(
    model=model.version,
    contents=prompt,
    config=types.GenerateContentConfig(
      # Google Search grounding lets the repairer cite real source URLs.
      # Mirrors the research stage's search + response_schema pairing.
      tools=[types.Tool(google_search=types.GoogleSearch())],
      response_mime_type="application/json",
      response_schema=to_gemini_schema(raw_schema),
      **gemini_config_kwargs(model),
    ),
  )
  if usage is not None:
    usage.record_gemini(response)

  data = json.loads(response.text)
  return RepairContent(
    overall_plan=data["overall_plan"],
    per_check_plan=dict(data["per_check_plan"]),
    question=data["question"],
    resolution_criteria=data["resolution_criteria"],
    answers=list(data["answers"]),
  )
