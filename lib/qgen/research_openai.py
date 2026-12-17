from __future__ import annotations

import json
import os
from typing import Any

from openai import OpenAI

from lib.tokens import TokenUsage

from .base import did_use_web_search
from .model_params import openai_kwargs
from .models import Model
from .schemas import background_research_schema
from .types import BackgroundResearch


def _get_openai_client() -> OpenAI:
  return OpenAI(api_key=os.environ["OPENAI_API_KEY"])


def _parse_background_research(response: Any) -> BackgroundResearch:
  data = json.loads(response.output_text.strip())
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


def chatgpt_background_research(
  prompt: str, model: Model, usage: TokenUsage | None = None
) -> tuple[BackgroundResearch, bool]:
  client = _get_openai_client()

  response = client.responses.create(
    model=model.version,
    input=prompt,
    tools=[{"type": "web_search"}],
    text={
      "format": {
        "type": "json_schema",
        "name": "background_research",
        "strict": True,
        "schema": background_research_schema(),
      },
    },
    **openai_kwargs(model),
  )
  if usage is not None:
    usage.record_openai(response)

  background_research = _parse_background_research(response)
  web_search_used = did_use_web_search(response)
  return background_research, web_search_used
