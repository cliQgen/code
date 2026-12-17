from __future__ import annotations

import json
import os

from google import genai
from google.genai import types

from lib.tokens import TokenUsage

from .gemini_schema import to_gemini_schema
from .model_params import gemini_config_kwargs
from .models import Model
from .schemas import qgen_content_schema
from .types import QGenContent


def _get_gemini_client() -> genai.Client:
  return genai.Client(api_key=os.environ["GEMINI_API_KEY"])


def gemini_qgen(
  prompt: str, model: Model, usage: TokenUsage | None = None
) -> QGenContent:
  client = _get_gemini_client()

  raw_schema = qgen_content_schema()

  response = client.models.generate_content(
    model=model.version,
    contents=prompt,
    config=types.GenerateContentConfig(
      # Google Search grounding lets the generator cite real source URLs.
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
  return QGenContent(
    background_info=data["background_info"],
    reasoning=data["reasoning"],
    question=data["question"],
    resolution_criteria=data["resolution_criteria"],
    answers=list(data["answers"]),
  )
