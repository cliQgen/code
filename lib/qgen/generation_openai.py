from __future__ import annotations

import json
import os
from typing import Any

from openai import OpenAI

from lib.tokens import TokenUsage

from .model_params import openai_kwargs
from .models import Model
from .schemas import qgen_content_schema
from .types import QGenContent


def _get_openai_client() -> OpenAI:
  return OpenAI(api_key=os.environ["OPENAI_API_KEY"])


def _parse_qgen_content(response: Any) -> QGenContent:
  data = json.loads(response.output_text.strip())
  return QGenContent(
    background_info=data["background_info"],
    reasoning=data["reasoning"],
    question=data["question"],
    resolution_criteria=data["resolution_criteria"],
    answers=list(data["answers"]),
  )


def chatgpt_qgen(
  prompt: str, model: Model, usage: TokenUsage | None = None
) -> QGenContent:
  client = _get_openai_client()

  response = client.responses.create(
    model=model.version,
    input=prompt,
    # Let the generator look up live facts and real source URLs so the
    # resolution criteria can cite genuine links rather than guessed ones.
    # The research stage uses the same web_search + json_schema pairing.
    tools=[{"type": "web_search"}],
    text={
      "format": {
        "type": "json_schema",
        "name": "qgen_content",
        "strict": True,
        "schema": qgen_content_schema(),
      },
    },
    **openai_kwargs(model),
  )
  if usage is not None:
    usage.record_openai(response)

  return _parse_qgen_content(response)
