from __future__ import annotations

import os

import anthropic

from lib.qgen.model_params import anthropic_kwargs
from lib.qgen.models import Model
from lib.tokens import TokenUsage

from .schemas import repair_content_schema
from .types import RepairContent


def _get_anthropic_client() -> anthropic.Anthropic:
  return anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"], max_retries=5)


def claude_repair(
  prompt: str,
  model: Model,
  check_names: list[str],
  usage: TokenUsage | None = None,
) -> RepairContent:
  client = _get_anthropic_client()

  raw_schema = repair_content_schema(check_names)

  response = client.messages.create(
    model=model.version,
    # web_search can return large result blocks before the final tool call,
    # so allow ample room (matching the research stage) to avoid truncating
    # the response before submit_repair is reached.
    **anthropic_kwargs(model, default_max_tokens=16384),
    messages=[{"role": "user", "content": prompt}],
    # web_search lets the repairer ground its claims and cite real source
    # URLs. A forced tool_choice is incompatible with server-side tools (it
    # would stop the model from searching first), so tool_choice stays on
    # auto and we extract the submit_repair call from the response below.
    tools=[
      {"type": "web_search_20250305", "name": "web_search"},
      {
        "name": "submit_repair",
        "description": "Submit the repaired forecasting question.",
        "input_schema": raw_schema,
      },
    ],
  )
  if usage is not None:
    usage.record_anthropic(response)

  for block in response.content:
    if getattr(block, "type", None) == "tool_use" and block.name == "submit_repair":
      data = block.input
      return RepairContent(
        overall_plan=data["overall_plan"],
        per_check_plan=dict(data["per_check_plan"]),
        question=data["question"],
        resolution_criteria=data["resolution_criteria"],
        answers=list(data["answers"]),
      )

  raise RuntimeError("Claude did not call submit_repair tool")
