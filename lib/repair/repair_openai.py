from __future__ import annotations

import json
import os
from typing import Any

from openai import OpenAI

from lib.qgen.model_params import openai_kwargs
from lib.qgen.models import Model
from lib.tokens import TokenUsage

from .schemas import repair_content_schema
from .types import RepairContent


def _get_openai_client() -> OpenAI:
  return OpenAI(api_key=os.environ["OPENAI_API_KEY"])


def _parse_repair_content(response: Any) -> RepairContent:
  data = json.loads(response.output_text.strip())
  return RepairContent(
    overall_plan=data["overall_plan"],
    per_check_plan=dict(data["per_check_plan"]),
    question=data["question"],
    resolution_criteria=data["resolution_criteria"],
    answers=list(data["answers"]),
  )


def chatgpt_repair(
  prompt: str,
  model: Model,
  check_names: list[str],
  usage: TokenUsage | None = None,
) -> RepairContent:
  client = _get_openai_client()

  response = client.responses.create(
    model=model.version,
    input=prompt,
    # Let the repairer look up live facts and real source URLs so the
    # resolution criteria can cite genuine links rather than guessed ones.
    # The research stage uses the same web_search + json_schema pairing.
    tools=[{"type": "web_search"}],
    text={
      "format": {
        "type": "json_schema",
        "name": "repair_content",
        "strict": True,
        "schema": repair_content_schema(check_names),
      },
    },
    **openai_kwargs(model),
  )
  if usage is not None:
    usage.record_openai(response)

  return _parse_repair_content(response)
