from __future__ import annotations

from lib.tokens import TokenUsage

from .models import Model
from .open_provider import call_structured, get_open_client
from .schemas import qgen_content_schema
from .types import QGenContent


def open_qgen(
  prompt: str, model: Model, usage: TokenUsage | None = None
) -> QGenContent:
  """Question generation on an open-weights model behind an OpenAI-compatible
  endpoint (see open_provider.py for the host/env setup).

  Unlike the OpenAI/Claude/Gemini providers, no web_search tool is attached:
  the generator can only cite links carried in the background research, so
  expect the links validator to fail more often here and lean on the repair
  loop. The structured answer is a forced `submit_question` call, mirroring
  the Claude provider."""
  client = get_open_client()

  data = call_structured(
    client,
    model,
    prompt,
    tool_name="submit_question",
    tool_description="Submit the generated forecasting question.",
    schema=qgen_content_schema(),
    usage=usage,
  )
  return QGenContent(
    background_info=data["background_info"],
    reasoning=data["reasoning"],
    question=data["question"],
    resolution_criteria=data["resolution_criteria"],
    answers=list(data["answers"]),
  )
