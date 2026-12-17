from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor, as_completed

from openai import OpenAI

from lib.qgen.model_params import openai_kwargs
from lib.qgen.models import Model, parse_model
from lib.qgen.types import ForecastQuestion
from lib.tokens import TokenUsage

from .prompts import construct_judge_prompts
from .types import JudgeResult, JudgeResultModel


def _run_single_judge(
  client: OpenAI,
  model: Model,
  judge_name: str,
  prompt: str,
) -> tuple[JudgeResult, TokenUsage]:
  response = client.responses.parse(
    model=model.version,
    input=[
      {
        "role": "system",
        "content": (
          "You are an expert forecasting-question judge. "
          "Return only the structured evaluation."
        ),
      },
      {
        "role": "user",
        "content": prompt,
      },
    ],
    text_format=JudgeResultModel,
    **openai_kwargs(model),
  )

  call_usage = TokenUsage()
  call_usage.record_openai(response)
  parsed = response.output_parsed
  if parsed is None:
    raise ValueError(f"Judge '{judge_name}' returned no parsed structured output.")

  return JudgeResult(
    score=parsed.score,
    explanation=parsed.explanation,
  ), call_usage


def openai_judge(version: str, judge_name: str, prompt: str) -> JudgeResult:
  """Run a single judge prompt through OpenAI and return its scored result.

  A thin, client-owning wrapper around `_run_single_judge` that matches the
  `(version, judge_name, prompt) -> JudgeResult` signature shared by the
  Claude and Gemini providers, so the multi-provider dispatcher can call all
  three uniformly."""
  client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
  result, _usage = _run_single_judge(client, parse_model(version), judge_name, prompt)
  return result


def judge(
  question: ForecastQuestion,
  judges: dict[str, str],
  seed_question: str,
  cluster: list[ForecastQuestion] | None = None,
  model: str | Model = "gpt-5.4",
  usage: TokenUsage | None = None,
) -> dict[str, JudgeResult]:
  if not judges:
    return {}

  # Callers historically pass a bare version string; a full Model may carry
  # effort / max_output_tokens / speed overrides (the per-run settings).
  if isinstance(model, str):
    model = parse_model(model)

  # `cluster` is optional so callers that don't have cluster context
  # (scoring a standalone question) can omit it.
  if cluster is None:
    cluster = []

  # Stage 1: construct prompts
  prompts = construct_judge_prompts(question, judges, seed_question, cluster)

  # Stage 2: execute in parallel
  client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
  results: dict[str, JudgeResult] = {}

  max_workers = min(16, max(1, len(prompts)))
  with ThreadPoolExecutor(max_workers=max_workers) as executor:
    future_to_judge = {
      executor.submit(_run_single_judge, client, model, judge_name, prompt): judge_name
      for judge_name, prompt in prompts.items()
    }

    # Stage 3: gather results
    for future in as_completed(future_to_judge):
      judge_name = future_to_judge[future]
      try:
        result, call_usage = future.result()
        results[judge_name] = result
        if usage is not None:
          usage += call_usage
      except Exception as exc:
        results[judge_name] = JudgeResult(
          score=-1,
          explanation=f"Judge execution error: {type(exc).__name__}: {exc}",
        )

  return results