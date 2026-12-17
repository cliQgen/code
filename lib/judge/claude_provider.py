from __future__ import annotations

import os

import anthropic

from .schemas import judge_result_schema
from .types import JudgeResult


_SYSTEM = (
  "You are an expert forecasting-question judge. "
  "Return only the structured evaluation."
)


def _get_anthropic_client() -> anthropic.Anthropic:
  return anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"], max_retries=5)


def claude_judge(version: str, judge_name: str, prompt: str) -> JudgeResult:
  """Run a single judge prompt through Claude and return its scored result.

  Unlike the qgen stage there is no web search here, so we can force the
  `submit_evaluation` tool with `tool_choice` to guarantee structured output
  (forced tool_choice is incompatible with server-side tools, but we use
  none)."""
  client = _get_anthropic_client()

  response = client.messages.create(
    model=version,
    max_tokens=2048,
    system=_SYSTEM,
    messages=[{"role": "user", "content": prompt}],
    tools=[
      {
        "name": "submit_evaluation",
        "description": "Submit the score and explanation for the forecasting question.",
        "input_schema": judge_result_schema(),
      }
    ],
    tool_choice={"type": "tool", "name": "submit_evaluation"},
  )

  for block in response.content:
    if getattr(block, "type", None) == "tool_use" and block.name == "submit_evaluation":
      data = block.input
      return JudgeResult(
        score=int(data["score"]),
        explanation=str(data["explanation"]),
      )

  raise RuntimeError(f"Claude did not call submit_evaluation tool for judge '{judge_name}'")
