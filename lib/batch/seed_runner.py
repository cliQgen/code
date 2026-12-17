"""Seed-level batch processing for generate_suite.py's workers.

`process_seed` runs one seed's full cluster: background research once, then
run_pipeline (qgen -> validate/repair -> judge) per cluster slot, retrying the
whole seed with exponential backoff when the provider rate-limits. A seed is
all-or-nothing: its enriched rows are returned only if the whole cluster
succeeds, so a mid-cluster retry never double-writes.

Callers observe progress through two hooks:
  emit(event, **data) — structured progress events (see below); callers decide
    how to transport them (generate_suite.py uses a multiprocessing queue).
  gate() — called at every safe suspension point (before research, before each
    cluster slot, and every second of a backoff sleep). A caller that wants to
    pause can block inside gate(); the default is a no-op.

Events emitted (all carry seed=<1-based seed number>):
  research_done  {cost}                  research finished (once per attempt)
  question_done  {qtype, ok, cost,       one cluster slot finished; ok=False
                  data}                  means validators never passed (its
                                         cost reads 0 — run_pipeline discards
                                         usage on abort, and data is absent);
                                         on success, data carries the full
                                         question + validator/judge results
  stalled        {wait_s, attempt}       rate-limited; backing off wait_s
  seed_retry     {}                      backoff over, re-running the seed
                                         (progress from the failed attempt is
                                         discarded; its spend was real)
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from typing import Callable

from lib.config.types import AppConfig
from lib.driver import DriverResult, run_pipeline
from lib.driver.logging import Logger
from lib.driver.output import ANSWER_DELIM
from lib.pricing import cost_usd
from lib.qgen import ForecastQuestion, run_research
from lib.textclean import clean_text
from lib.tokens import TokenUsage

QUESTION_TYPE_ORDER = ("binomial", "multinomial", "ordinal")

# Per-stage output columns, in pipeline order. Each tuple is
# (column prefix, TokenConsumption attribute, stage_models key).
_STAGE_SPECS = (
  ("background_research", "research", "research"),
  ("qgen", "qgen", "qgen"),
  ("validators", "validation", "validation"),
  ("repair", "repair", "repair"),
  ("judges", "judging", "judging"),
)
STAGE_COLUMNS = tuple(prefix for prefix, _attr, _mkey in _STAGE_SPECS)
# Column prefix -> the stage_models key naming the model that ran the stage
# (see stage_models_from), for pricing a stage's columns after the fact.
STAGE_MODEL_KEYS = {prefix: mkey for prefix, _attr, mkey in _STAGE_SPECS}

# Rate-limit / throttle handling: retry a seed up to this many times with
# exponential backoff before giving up and moving on.
_MAX_RL_RETRIES = 5
_RL_BACKOFF_BASE_S = 15  # 15s, 30s, 60s, 120s, 240s

Emit = Callable[..., None]
Gate = Callable[[], None]


def _noop_emit(event: str, **data) -> None:
  pass


def _noop_gate() -> None:
  pass


@dataclass
class SeedOutcome:
  """Result of processing one seed: its enriched rows plus run accounting.

  `cost` is the real USD spend across ALL attempts (a rate-limit retry
  discards progress but not the money already spent). On error, `rows` is
  empty and `error` holds the repr of the final exception; `billing_error`
  additionally flags the account being out of credits, which no retry and no
  other seed can get past (see `is_permanent_quota_error`).
  """

  rows: list[list] = field(default_factory=list)
  questions_ok: int = 0
  questions_failed: int = 0
  rate_limit_hits: int = 0
  cost: float = 0.0
  error: str | None = None
  billing_error: bool = False
  # An invalid/unknown model id: like billing, no other seed can get past it
  # (the setting applies to every seed), so the run should pause rather than
  # burn the queue (see is_invalid_model_error).
  config_error: bool = False


def build_template(counts: dict[str, int]) -> list[str]:
  """Expand per-type counts into the ordered list of cluster slot types.

  The order here is canonical (binomial, multinomial, ordinal) and is what
  callers use for cluster size / progress accounting; `process_seed` permutes
  it per seed before generating (see `shuffle_template`)."""
  template: list[str] = []
  for qtype in QUESTION_TYPE_ORDER:
    template.extend([qtype] * max(0, counts.get(qtype, 0)))
  return template


def shuffle_template(template: list[str]) -> list[str]:
  """Return a random permutation of a cluster's slot types.

  Cluster slots are generated in sequence and each question must be distinct
  from the ones already generated, so a fixed type order systematically
  handicaps whichever type sits last (with e.g. 3 binomials then 1 ordinal,
  the ordinal is always the one squeezed by three prior questions). A fresh
  permutation per seed spreads that positional cost evenly across types.

  Uses a fresh Random (seeded from OS entropy at construction) rather than the
  module-level RNG: generate_suite.py's workers are forked and inherit the
  parent's global RNG state, so they would otherwise all draw the same permutations in
  the same order."""
  slots = list(template)
  random.Random().shuffle(slots)
  return slots


def stage_models_from(cfg: AppConfig) -> dict[str, str]:
  """Which model version runs each pipeline stage (for pricing).

  A stage running at an OpenAI speed tier is keyed "<version>@<tier>"
  (@fast / @ultrafast) so its premium rates can be priced separately
  (cost_usd falls back to the base model's rates when no such entry exists
  in pricing.json)."""
  def key(m) -> str:
    return f"{m.version}@{m.fast}" if m.fast else m.version
  return {
    "research": key(cfg.research_model),
    "qgen": key(cfg.qgen_model),
    "repair": key(cfg.qgen_model),
    "validation": key(cfg.validator_model),
    "judging": key(cfg.judge_model),
  }


def question_payload(result: DriverResult, qtype: str) -> dict:
  """JSON-ready view of one finished question: the public-facing fields
  plus every validator/judge verdict."""
  q = result.question
  return {
    "qtype": qtype,
    "question": q.question,
    "resolution_criteria": q.resolution_criteria,
    "answers": list(q.answers),
    "validators": [
      {"name": n, "success": r.success, "explanation": r.explanation}
      for n, r in result.validator_results.items()
    ],
    "judges": [
      {"name": n, "score": r.score, "explanation": r.explanation}
      for n, r in result.judge_results.items()
    ],
  }


def question_cost(
  result: DriverResult, stage_models: dict[str, str], prices: dict[str, dict[str, float]]
) -> float:
  """USD spend of one question excluding the cluster-shared research."""
  tc = result.token_consumption
  return (
    cost_usd(tc.qgen, stage_models["qgen"], prices)
    + cost_usd(tc.validation, stage_models["validation"], prices)
    + cost_usd(tc.repair, stage_models["repair"], prices)
    + cost_usd(tc.judging, stage_models["judging"], prices)
  )


def enriched_header(validator_names: list[str], judge_names: list[str]) -> list[str]:
  """Column header for the enriched output: base fields, then per-validator
  pass/fail + explanation, then per-judge score + explanation."""
  base = [
    "seed_number", "seed_question", "seed_resolution_criteria", "seed_answers",
    "question", "resolution_criteria", "answers",
  ]
  val = [c for n in validator_names for c in (f"val_{n}", f"val_{n}_explanation")]
  judge = [c for n in judge_names for c in (f"judge_{n}_score", f"judge_{n}_explanation")]
  # Stage-major token + cost breakdown: each pipeline stage contributes a
  # contiguous group of its input split (uncached vs cached prompt-cache hits,
  # billed cheaper), its output split (reasoning vs response), and its USD cost
  # (priced by the model that ran it). uncached+cached = that stage's input;
  # reasoning+response = its output. Then grand roll-ups: question_* excludes the
  # cluster-shared research; total_* includes it.
  token_cost: list[str] = []
  for stage in STAGE_COLUMNS:
    token_cost += [
      f"{stage}_uncached_input", f"{stage}_cached_input",
      f"{stage}_reasoning_output", f"{stage}_response_output", f"{stage}_cost",
    ]
  token_cost += [
    "input_tokens", "output_tokens", "question_tokens", "total_tokens",
    "question_cost", "total_cost",
  ]
  return base + val + judge + token_cost


def enriched_row(
  seed_num: int,
  seed: ForecastQuestion,
  result: DriverResult,
  validator_names: list[str],
  judge_names: list[str],
  stage_models: dict[str, str],
  prices: dict[str, dict[str, float]],
) -> list:
  """Flatten one DriverResult (+ its seed) into a row matching enriched_header."""
  q = result.question
  row: list = [
    seed_num, seed.question, seed.resolution_criteria, ANSWER_DELIM.join(seed.answers),
    q.question, q.resolution_criteria, ANSWER_DELIM.join(q.answers),
  ]
  for n in validator_names:
    vr = result.validator_results.get(n)
    row += ["pass" if vr.success else "fail", vr.explanation] if vr else ["", ""]
  for n in judge_names:
    jr = result.judge_results.get(n)
    row += [jr.score, jr.explanation] if jr else ["", ""]
  tc = result.token_consumption
  # Stage-major: each stage emits its 4 token splits + its USD cost, matching
  # enriched_header's groups (background_research, qgen, validators, repair, judges).
  stage_cost: dict[str, float] = {}
  for prefix, attr, mkey in _STAGE_SPECS:
    u = getattr(tc, attr)
    c = cost_usd(u, stage_models[mkey], prices)
    stage_cost[prefix] = c
    row += [
      u.uncached_input_tokens, u.cached_input_tokens,
      u.reasoning_tokens, u.response_output_tokens, round(c, 6),
    ]
  question_cost_ = sum(stage_cost[s] for s in ("qgen", "validators", "repair", "judges"))
  total_cost = stage_cost["background_research"] + question_cost_
  row += [
    tc.input_total, tc.output_total, tc.question_total, tc.total,
    round(question_cost_, 6), round(total_cost, 6),
  ]
  # Text cells go out with plain ASCII punctuation (curly quotes/dashes/
  # nbsp flattened; see lib/textclean.py) so every CSV/XLSX built from these
  # rows matches what downstream cleaning would have produced anyway.
  return [clean_text(c) for c in row]


# Billing/quota exhaustion also arrives as HTTP 429 (and as the SDKs'
# RateLimitError), but no amount of backoff clears it — the account is out of
# money until a human tops it up. Matched by substring so a permanent failure
# isn't mistaken for throttling. Deliberately NOT matched: bare "quota
# exceeded" / "resource exhausted", which Gemini uses for ordinary per-minute
# throttling.
_PERMANENT_QUOTA_MARKERS = (
  "insufficient_quota",           # OpenAI error type: no credits / no active billing
  "credit_balance_exhausted",     # OpenAI error code
  "no credits remaining",         # OpenAI message text
  "credit balance is too low",    # Anthropic billing message
  "exceeded your current quota",  # OpenAI legacy billing message
  "billing_not_active",           # OpenAI: billing disabled for the org
)


def is_permanent_quota_error(exc: Exception) -> bool:
  """True for out-of-credits / billing-disabled failures, which are terminal:
  retrying only burns the backoff schedule when the real answer is 'this run
  cannot proceed'."""
  return any(m in str(exc).lower() for m in _PERMANENT_QUOTA_MARKERS)


# Provider phrasings for "that model id doesn't exist": OpenAI sends code
# model_not_found / "The requested model '<id>' does not exist", Anthropic a
# not_found_error naming the model, Gemini "is not found".
_INVALID_MODEL_MARKERS = (
  "model_not_found", "does not exist", "not_found_error", "not found",
)


def is_invalid_model_error(exc: Exception) -> bool:
  """True when the provider rejects the model id itself. Every seed shares the
  model settings, so the first such failure means the whole run is misconfigured
  — generate_suite.py stops instead of marching the queue into it."""
  text = str(exc).lower()
  return "model" in text and any(m in text for m in _INVALID_MODEL_MARKERS)


def _is_rate_limit(exc: Exception) -> bool:
  """Best-effort detection of provider rate-limit / throttle / overload errors.

  Provider-agnostic: matches by exception type name, an HTTP-429 status
  attribute, or telltale substrings (OpenAI 'rate limit', Anthropic 529
  'overloaded', generic 'too many requests'). Billing exhaustion is excluded —
  it shares the 429 status and RateLimitError type but is not transient."""
  if is_permanent_quota_error(exc):
    return False
  if "ratelimit" in type(exc).__name__.lower():
    return True
  for attr in ("status_code", "code", "status"):
    if getattr(exc, attr, None) in (429, "429", 529):
      return True
  text = str(exc).lower()
  return any(s in text for s in ("rate limit", "429", "too many requests", "overloaded", "529"))


def _backoff_sleep(wait_s: int, gate: Gate) -> None:
  """Sleep in 1s slices, honoring pause at each slice. A pause hit mid-backoff
  blocks inside gate(); the remaining backoff continues after resume."""
  for _ in range(wait_s):
    time.sleep(1)
    gate()


def process_seed(
  seed_num: int,
  seed: ForecastQuestion,
  template: list[str],
  cfg: AppConfig,
  logger: Logger,
  validator_names: list[str],
  judge_names: list[str],
  stage_models: dict[str, str],
  prices: dict[str, dict[str, float]],
  label: str = "",
  emit: Emit = _noop_emit,
  gate: Gate = _noop_gate,
  prior: list[ForecastQuestion] | None = None,
) -> SeedOutcome:
  """Run one seed's full cluster, retrying on rate limits. Never raises for
  per-seed failures: the caller reads `outcome.error`.

  `template` is the multiset of slot types to generate; the order it is passed
  in is not the order used — slots are permuted once per seed (and reused
  across rate-limit retries) so no question type is always generated last.

  `prior` is an optional list of questions that already exist for this seed
  (e.g. the slots that passed in an earlier run being topped up). They seed
  the cluster's "Previously Generated Questions" context so new slots
  diverge from them, but they are not re-validated or written out."""
  out = SeedOutcome()
  slots = shuffle_template(template)
  for attempt in range(_MAX_RL_RETRIES + 1):
    # Build this seed's cluster locally; rows are only assembled once the whole
    # seed succeeds, so a mid-cluster retry never double-writes. research_usage
    # is captured fresh per attempt so a rate-limit retry doesn't double-count.
    cluster: list[ForecastQuestion] = list(prior or [])
    seed_results: list[DriverResult] = []
    failed = 0
    research_usage = TokenUsage()
    try:
      gate()
      background_research, web_search_used = run_research(
        seed, cfg.research_model, usage=research_usage
      )
      research_cost = cost_usd(research_usage, stage_models["research"], prices)
      out.cost += research_cost
      emit("research_done", seed=seed_num, cost=research_cost)
      logger.log(f"Background research (web search used: {web_search_used}):")
      logger.log(str(background_research))
      if cluster:
        logger.log(f"[{label}] Seed {seed_num}: cluster pre-seeded with {len(cluster)} prior question(s)")
      for j, qtype in enumerate(slots, 1):
        gate()
        logger.log("")
        logger.log("-" * 34)
        logger.log(f"[{label}] Seed {seed_num}: qgen {j} [{qtype}]")
        result = run_pipeline(
          question=seed,
          question_type=qtype,
          # The full Model (not just .version) so per-run overrides riding on
          # it (effort, max_output_tokens) reach the generation stage.
          qgen_model=cfg.qgen_model,
          cluster=cluster,
          logger=logger,
          background_research=background_research,
          web_search_used=web_search_used,
          cfg=cfg,
        )
        if result is not None:
          cluster.append(result.question)
          seed_results.append(result)
          q_cost = question_cost(result, stage_models, prices)
          out.cost += q_cost
          emit(
            "question_done", seed=seed_num, qtype=qtype, ok=True, cost=q_cost,
            data=question_payload(result, qtype),
          )
        else:
          failed += 1
          emit("question_done", seed=seed_num, qtype=qtype, ok=False, cost=0.0)
      for res in seed_results:
        # Research is done once per seed but shared by the whole cluster, so
        # attribute it to each question's row (run_pipeline left it at zero
        # because background_research was passed in).
        res.token_consumption.research += research_usage
        out.rows.append(enriched_row(
          seed_num, seed, res, validator_names, judge_names, stage_models, prices,
        ))
      out.questions_ok = len(seed_results)
      out.questions_failed = failed
      return out
    except Exception as exc:
      if _is_rate_limit(exc) and attempt < _MAX_RL_RETRIES:
        out.rate_limit_hits += 1
        wait = _RL_BACKOFF_BASE_S * (2 ** attempt)
        logger.log(
          f"[{label}] RATE_LIMIT on seed {seed_num} "
          f"(attempt {attempt + 1}/{_MAX_RL_RETRIES}); backing off {wait}s: {exc!r}"
        )
        emit("stalled", seed=seed_num, wait_s=wait, attempt=attempt + 1)
        _backoff_sleep(wait, gate)
        emit("seed_retry", seed=seed_num)
        continue
      if is_permanent_quota_error(exc):
        # Not retried: every other seed will fail the same way until the
        # account is topped up. The flag lets generate_suite.py stop the
        # whole run instead of marching the rest of the queue into the same
        # wall.
        out.billing_error = True
        logger.log(
          f"[{label}] BILLING on seed {seed_num}: provider reports the account is "
          f"out of credits / billing is inactive. This is not a transient rate "
          f"limit — add credits and resume. {exc!r}"
        )
      elif is_invalid_model_error(exc):
        # Same logic as billing: the model setting applies to every seed, so
        # the run should stop on the first failure, not after the queue.
        out.config_error = True
        logger.log(
          f"[{label}] INVALID MODEL on seed {seed_num}: the provider rejected a "
          f"configured model id. Fix the model settings and resume. {exc!r}"
        )
      else:
        logger.log(f"[{label}] ERROR on seed {seed_num}: {exc!r}")
      out.rows = []
      out.questions_ok = 0
      out.questions_failed = 0
      out.error = repr(exc)
      return out
  return out  # unreachable; the final attempt always returns above
