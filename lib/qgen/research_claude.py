from __future__ import annotations

import os
from typing import Any

import anthropic

from lib.tokens import TokenUsage

from .model_params import anthropic_kwargs
from .models import Model
from .schemas import background_research_schema
from .types import BackgroundResearch


def _get_anthropic_client() -> anthropic.Anthropic:
  return anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"], max_retries=5)


def _did_use_web_search(response: Any) -> bool:
  for block in response.content:
    if getattr(block, "type", None) == "server_tool_use" and getattr(block, "name", None) == "web_search":
      return True
  return False


def claude_background_research(
  prompt: str, model: Model, usage: TokenUsage | None = None
) -> tuple[BackgroundResearch, bool]:
  client = _get_anthropic_client()

  raw_schema = background_research_schema()

  response = client.messages.create(
    model=model.version,
    # The new background-research prompt asks for a detailed,
    # report-length output across eight sections, so allow ample room
    # (16384 unless the run overrides the cap).
    **anthropic_kwargs(model, default_max_tokens=16384),
    messages=[{"role": "user", "content": prompt}],
    tools=[
      {"type": "web_search_20250305", "name": "web_search"},
      {
        "name": "submit_research",
        "description": "Submit the structured background research results.",
        "input_schema": raw_schema,
      },
    ],
  )
  if usage is not None:
    usage.record_anthropic(response)

  # Extract structured data from the submit_research tool call
  research_data = None
  for block in response.content:
    if getattr(block, "type", None) == "tool_use" and block.name == "submit_research":
      research_data = block.input
      break

  if research_data is None:
    raise RuntimeError("Claude did not call submit_research tool")

  background_research = BackgroundResearch(
    direct_issue_summary=research_data["direct_issue_summary"],
    rules_and_procedures=research_data["rules_and_procedures"],
    key_facts=research_data["key_facts"],
    recent_developments=research_data["recent_developments"],
    major_uncertainties=research_data["major_uncertainties"],
    data_and_indicators=research_data["data_and_indicators"],
    historical_precedents=research_data["historical_precedents"],
    adjacent_issue_spaces=research_data["adjacent_issue_spaces"],
  )
  web_search_used = _did_use_web_search(response)
  return background_research, web_search_used
