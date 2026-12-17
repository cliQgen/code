from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

from openai import OpenAI

from lib.qgen.model_params import openai_kwargs
from lib.qgen.models import Model, parse_model
from lib.qgen.types import ForecastQuestion
from lib.tokens import TokenUsage
from .prompts import construct_validator_prompts
from .schemas import validator_result_schema
from .types import ValidatorConfig, ValidatorResult, as_validator_spec


DEFAULT_MODEL = "gpt-5"


def _run_single_validator(
  client: OpenAI,
  model: Model,
  validator_name: str,
  prompt: str,
  websearch_allowed: bool = False,
) -> tuple[ValidatorResult, TokenUsage]:
  # Most validators judge from the question text alone and run tool-free.
  # The ones flagged `websearch_allowed` (e.g. link checking) need to open
  # pages, so they get the web_search tool — the same tool the research
  # stage uses, and it composes with strict structured output.
  extra: dict = openai_kwargs(model)
  if websearch_allowed:
    extra["tools"] = [{"type": "web_search"}]

  response = client.responses.create(
    model=model.version,
    instructions=(
      "You are a careful validator for forecasting questions. "
      "Return only a structured result matching the provided schema."
    ),
    input=[
      {
        "role": "user",
        "content": prompt,
      }
    ],
    text={
      "format": {
        "type": "json_schema",
        "name": f"{validator_name}_result",
        "strict": True,
        "schema": validator_result_schema(),
      }
    },
    **extra,
  )

  call_usage = TokenUsage()
  call_usage.record_openai(response)
  parsed = json.loads(response.output_text)
  return ValidatorResult(
    success=bool(parsed["success"]),
    explanation=str(parsed["explanation"]),
  ), call_usage


def validate(
  question: ForecastQuestion,
  validators: dict[str, ValidatorConfig],
  model: str | Model = DEFAULT_MODEL,
  max_workers: int | None = None,
  usage: TokenUsage | None = None,
) -> dict[str, ValidatorResult]:
  if not validators:
    return {}

  # Callers historically pass a bare version string; a full Model may carry
  # effort / max_output_tokens / speed overrides (the per-run settings).
  if isinstance(model, str):
    model = parse_model(model)

  # Stage 1: normalize config (string path or {prompt, websearch_allowed}
  # object) and construct prompts.
  specs = {name: as_validator_spec(config) for name, config in validators.items()}
  prompts = construct_validator_prompts(question, validators)

  # Stage 2: execute in parallel
  client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
  results: dict[str, ValidatorResult] = {}

  worker_count = max_workers if max_workers is not None else min(32, len(prompts))

  with ThreadPoolExecutor(max_workers=worker_count) as executor:
    future_to_name = {
      executor.submit(
        _run_single_validator, client, model, validator_name, prompt,
        specs[validator_name].websearch_allowed,
      ): validator_name
      for validator_name, prompt in prompts.items()
    }

    # Stage 3: gather results
    for future in as_completed(future_to_name):
      validator_name = future_to_name[future]
      try:
        result, call_usage = future.result()
        results[validator_name] = result
        if usage is not None:
          usage += call_usage
      except Exception as exc:
        results[validator_name] = ValidatorResult(
          success=False,
          explanation=(
            f"Validator execution failed with {type(exc).__name__}: {exc}"
          ),
        )

  return results