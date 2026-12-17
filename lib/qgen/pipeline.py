from __future__ import annotations

from lib.tokens import TokenUsage

from .generation import execute_qgen
from .models import Model
from .prompts import build_background_research_prompt, build_question_generation_prompt
from .research import execute_background_research
from .types import BackgroundResearch, ForecastQuestion, QGenResp


def run_research(
  question: ForecastQuestion,
  research_model: Model,
  usage: TokenUsage | None = None,
) -> tuple[BackgroundResearch, bool]:
  """Run background research for a seed question.

  Hoisted out of `qgen()` so a caller generating a whole cluster from one
  seed can research once and reuse the result across every slot, instead of
  repeating the (identical, seed-derived) research per question. Returns the
  structured research plus whether the web-search tool was actually used.
  """
  research_prompt = build_background_research_prompt(str(question))
  return execute_background_research(research_prompt, research_model, usage=usage)


def qgen(
  question: ForecastQuestion,
  question_type: str,
  cluster: list[ForecastQuestion],
  background_research: BackgroundResearch,
  web_search_used: bool,
  qgen_model: Model,
  timezone: str = "PDT",
  usage: TokenUsage | None = None,
) -> QGenResp:

  # Background research is computed once per cluster by the caller (see
  # `run_research`) and passed in here, so generating N questions from one
  # seed runs research once rather than N times.

  # Step 1: Build question generation prompt for the requested type
  # (binomial / multinomial / ordinal). The per-type prompt enforces
  # answer-count and bin-vs-named-option rules. `cluster` is the list of
  # previously generated questions for this seed; the prompt's Section 3
  # asks the model to produce something substantially different from them.
  qgen_prompt = build_question_generation_prompt(
    str(question), background_research, question_type, cluster, timezone=timezone
  )

  # Step 2: Execute question generation
  content = execute_qgen(qgen_prompt, qgen_model, usage=usage)

  # Step 3: Assemble final response
  background_info = content.background_info
  if not web_search_used:
    background_info = (
      "[Warning: web search tool was enabled but not used]\n\n"
      f"{background_info}"
    )

  forecast_question = ForecastQuestion(
    question=content.question,
    resolution_criteria=content.resolution_criteria,
    answers=content.answers,
  )

  return QGenResp(
    model=qgen_model.version,
    web_search_used=web_search_used,
    background_info=background_info,
    reasoning=content.reasoning,
    forecast_question=forecast_question,
  )
