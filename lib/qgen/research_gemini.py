from __future__ import annotations

import json
import os
from typing import Any

from google import genai
from google.genai import types

from lib.tokens import TokenUsage

from .gemini_schema import to_gemini_schema
from .model_params import gemini_config_kwargs
from .models import Model
from .schemas import background_research_schema
from .types import BackgroundResearch


def _get_gemini_client() -> genai.Client:
  return genai.Client(api_key=os.environ["GEMINI_API_KEY"])


def _parse_background_research(text: str) -> BackgroundResearch:
  data = json.loads(text)
  return BackgroundResearch(
    direct_issue_summary=data["direct_issue_summary"],
    rules_and_procedures=data["rules_and_procedures"],
    key_facts=data["key_facts"],
    recent_developments=data["recent_developments"],
    major_uncertainties=data["major_uncertainties"],
    data_and_indicators=data["data_and_indicators"],
    historical_precedents=data["historical_precedents"],
    adjacent_issue_spaces=data["adjacent_issue_spaces"],
  )


def gemini_background_research(
  prompt: str, model: Model, usage: TokenUsage | None = None
) -> tuple[BackgroundResearch, bool]:
  client = _get_gemini_client()

  raw_schema = background_research_schema()

  response = client.models.generate_content(
    model=model.version,
    contents=prompt,
    config=types.GenerateContentConfig(
      tools=[types.Tool(google_search=types.GoogleSearch())],
      response_mime_type="application/json",
      response_schema=to_gemini_schema(raw_schema),
      **gemini_config_kwargs(model),
    ),
  )
  if usage is not None:
    usage.record_gemini(response)

  text = response.text
  background_research = _parse_background_research(text)

  # Check if grounding metadata indicates web search was used
  web_search_used = False
  for candidate in response.candidates or []:
    metadata = getattr(candidate, "grounding_metadata", None)
    if metadata and getattr(metadata, "grounding_chunks", None):
      web_search_used = True
      break

  return background_research, web_search_used
