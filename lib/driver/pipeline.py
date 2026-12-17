from __future__ import annotations

from typing import Any, Callable

from lib.config.types import AppConfig
from lib.judge import judge
from lib.judge.render import format_judge_results
from lib.qgen import (
  BackgroundResearch,
  ForecastQuestion,
  QGenResp,
  parse_model,
  qgen,
  run_research,
)
from lib.qgen.models import Model
from lib.repair import repair
from lib.repair.render import format_repair_results
from lib.tokens import TokenConsumption
from lib.validator import validate
from lib.validator.render import format_validation_results

from .logging import Logger
from .types import DriverResult


# Optional progress probe. `run_pipeline` calls it at each stage boundary
# with a semantic event name and a small payload of native objects (no
# serialization — the caller decides how to render or transport them).
# Defaults to a no-op so batch callers (lib/batch/seed_runner.py) are
# unaffected.
OnEvent = Callable[[str, dict[str, Any]], None]


def _noop_event(name: str, payload: dict[str, Any]) -> None:
  pass


def run_pipeline(
  question: ForecastQuestion,
  question_type: str,
  qgen_model: str | Model,
  cluster: list[ForecastQuestion],
  logger: Logger,
  background_research: BackgroundResearch | None = None,
  web_search_used: bool = True,
  on_event: OnEvent = _noop_event,
  *,
  cfg: AppConfig,
) -> DriverResult | None:
  # `cluster` is the list of forecast questions already generated for this
  # seed (i.e. earlier slots in the current cluster). Every model-facing
  # stage that benefits from "make it different from these" context — qgen,
  # repair, and the novelty judge — receives this list. Validators do not,
  # since they only check intrinsic properties of the candidate.
  #
  # `background_research` is computed once per cluster by the caller and
  # passed in, so generating N questions from one seed runs research once.
  # If a caller omits it, we fall back to researching here (one call per
  # invocation) so the function still works standalone.
  #
  # Logger and its underlying log file are owned by the caller. Multiple
  # seeds handled by one process share one logger; since they run
  # sequentially, no concurrency guard is needed.
  #
  # `cfg` is the caller's loaded config with any per-run overrides applied
  # (models, repair attempts, timezone).
  #
  # `qgen_model` may be a bare version string or a full Model; callers pass
  # the Model so its per-run overrides (effort, token cap, speed) survive.
  parsed_qgen_model = (
    qgen_model if isinstance(qgen_model, Model) else parse_model(qgen_model)
  )
  tc = TokenConsumption()

  if background_research is None:
    background_research, web_search_used = run_research(
      question, cfg.research_model, usage=tc.research
    )
    logger.log(f"Background research (web search used: {web_search_used}):")
    logger.log(str(background_research))

  # Stage 1: Question generation
  on_event("generating", {})
  qgen_resp: QGenResp = qgen(
    question=question,
    question_type=question_type,
    cluster=cluster,
    background_research=background_research,
    web_search_used=web_search_used,
    qgen_model=parsed_qgen_model,
    timezone=cfg.timezone,
    usage=tc.qgen,
  )
  logger.log(str(qgen_resp))
  forecast_question: ForecastQuestion = qgen_resp.forecast_question
  on_event("generated", {"resp": qgen_resp})

  # Stage 2: Validation and repair loop
  validation_results: dict = {}
  for i in range(cfg.num_repair_attempts + 1):
    on_event("validating", {"attempt": i})
    validation_results = validate(
      forecast_question, cfg.validators, model=cfg.validator_model,
      usage=tc.validation,
    )
    logger.log(f"\n=== Validation {i} ===")
    logger.log(format_validation_results(validation_results))
    on_event("validated", {"attempt": i, "results": validation_results})

    if all(r.success for r in validation_results.values()):
      break

    # Skip repairing on the final iteration — there's no validation pass
    # left to verify the repair, so the repair would be wasted work.
    if i == cfg.num_repair_attempts:
      break

    on_event("repairing", {"attempt": i})
    repair_resp = repair(
      forecast_question,
      validation_results,
      question_type,
      cluster,
      parsed_qgen_model,
      timezone=cfg.timezone,
      usage=tc.repair,
    )
    logger.log(f"\n=== Repair {i} ===")
    logger.log(format_repair_results(repair_resp))
    forecast_question = repair_resp.question
    on_event("repaired", {"attempt": i, "question": forecast_question})

  if not all(r.success for r in validation_results.values()):
    logger.log("Could not repair question, aborting.")
    on_event("aborted", {"results": validation_results})
    return None

  # Stage 3: Judging. We pass the full `str(question)` rendering as the
  # seed — the resolution criteria and answer set are often essential for
  # judges (notably novelty) to make sense of the question. The novelty
  # judge additionally sees the cluster (seed + cluster forms its full
  # "prior questions" list).
  on_event("judging", {})
  judge_results = judge(
    forecast_question,
    cfg.judges,
    str(question),
    cluster,
    model=cfg.judge_model,
    usage=tc.judging,
  )
  logger.log(format_judge_results(judge_results))
  on_event("judged", {"results": judge_results})

  return DriverResult(
    question=forecast_question,
    validator_results=validation_results,
    judge_results=judge_results,
    token_consumption=tc,
  )
