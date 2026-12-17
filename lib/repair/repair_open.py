from __future__ import annotations

from lib.qgen.models import Model
from lib.qgen.open_provider import call_structured, get_open_client
from lib.tokens import TokenUsage

from .schemas import repair_content_schema
from .types import RepairContent


def open_repair(
  prompt: str,
  model: Model,
  check_names: list[str],
  usage: TokenUsage | None = None,
) -> RepairContent:
  """Repair on an open-weights model behind an OpenAI-compatible endpoint
  (see lib/qgen/open_provider.py). No web_search tool, same as generation:
  repaired links can only come from the prompt. The structured answer is a
  forced `submit_repair` call whose schema is built from the active check
  names, so the model returns exactly one plan per check."""
  client = get_open_client()

  data = call_structured(
    client,
    model,
    prompt,
    tool_name="submit_repair",
    tool_description="Submit the repaired forecasting question.",
    schema=repair_content_schema(check_names),
    usage=usage,
  )
  return RepairContent(
    overall_plan=data["overall_plan"],
    per_check_plan=dict(data["per_check_plan"]),
    question=data["question"],
    resolution_criteria=data["resolution_criteria"],
    answers=list(data["answers"]),
  )
