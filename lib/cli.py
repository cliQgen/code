"""Command-line settings shared by generate_questions.py and generate_suite.py.

Both programs take the same per-stage model settings and the same cluster
composition, and resolve each one the same way: the command-line flag if
given, else the config file's value, else a documented fallback. The
resolved settings always name a concrete model and effort for every stage,
so what is printed at the start of a run is exactly what runs.

Config keys and their flags, per stage (research, qgen, validator, judge):

  {stage}_model              --{stage}-model ID                  (default gpt-5.6)
  {stage}_effort             --{stage}-effort LEVEL              (default medium)
  {stage}_fast               --{stage}-speed standard|fast|ultrafast
                                                                 (default standard)
  {stage}_max_output_tokens  --{stage}-max-output-tokens N       (default: none,
                                                                 the provider's limit)

plus num_repair_attempts / --repair-attempts (default 2) and the cluster
composition binomial, multinomial, ordinal / --binomial, --multinomial,
--ordinal.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Iterable

from lib.config.overrides import (
  AdvancedSettings,
  parse_advanced,
  stage_panel_defaults,
)
from lib.qgen.model_params import EFFORT_LEVELS, speed_error
from lib.qgen.models import ModelType, parse_model

STAGES = ("research", "qgen", "validator", "judge")
QUESTION_TYPES = ("binomial", "multinomial", "ordinal")
DEFAULT_REPAIR_ATTEMPTS = 2

_STAGE_HELP = {
  "research": "background research (needs web search, so no open-weights models)",
  "qgen": "question generation and repair (any provider, including open-weights)",
  "validator": "validation (OpenAI models only)",
  "judge": "judging (OpenAI models only)",
}
_SPEEDS = ("standard", "fast", "ultrafast")

# The environment variable(s) each provider's client reads its API key from
# (any one of them, where several are listed).
_API_KEY_VARS = {
  ModelType.CHATGPT: ("OPENAI_API_KEY",),
  ModelType.CLAUDE: ("ANTHROPIC_API_KEY",),
  ModelType.GEMINI: ("GEMINI_API_KEY",),
  ModelType.OPEN: ("OPENROUTER_API_KEY",),
}


def use_replacing_output() -> None:
  """Never let an unencodable character (model text is full of them) crash
  a print: on a terminal or pipe that isn't UTF-8, substitute it."""
  for stream in (sys.stdout, sys.stderr):
    try:
      stream.reconfigure(errors="replace")  # type: ignore[union-attr]
    except (AttributeError, ValueError):
      pass


def require_api_keys(model_ids: Iterable[str]) -> None:
  """SystemExit, naming what to set, if a model the run will call has no
  API key in the environment — before the run starts rather than partway
  through it."""
  missing: dict[str, list[str]] = {}
  for model_id in model_ids:
    names = _API_KEY_VARS[parse_model(model_id).type]
    if not any(os.environ.get(n) for n in names):
      users = missing.setdefault(" or ".join(names), [])
      if model_id not in users:
        users.append(model_id)
  if missing:
    raise SystemExit(
      "Missing API key environment variable(s):\n" + "\n".join(
        f"  {var}  (needed for {', '.join(users)})" for var, users in missing.items()
      )
    )


def load_raw_config(path: str | Path) -> dict[str, Any]:
  """The config file as a dict; SystemExit with a readable message if it is
  missing or isn't a JSON object."""
  p = Path(path)
  if not p.exists():
    raise SystemExit(f"No config file at {p}.")
  try:
    raw = json.loads(p.read_text(encoding="utf-8"))
  except json.JSONDecodeError as exc:
    raise SystemExit(f"Config {p} is not valid JSON: {exc}")
  if not isinstance(raw, dict):
    raise SystemExit(f"Config {p} must be a JSON object.")
  return raw


def add_count_arguments(parser: argparse.ArgumentParser, max_per_type: int) -> None:
  group = parser.add_argument_group(
    "questions per seed",
    f"How many questions of each type to generate from a seed (0-{max_per_type} "
    "each). Defaults come from the config's binomial / multinomial / ordinal keys.",
  )
  for qtype in QUESTION_TYPES:
    group.add_argument(f"--{qtype}", type=int, default=None, metavar="N")


def add_stage_arguments(parser: argparse.ArgumentParser) -> None:
  """--{stage}-model / -effort / -speed / -max-output-tokens for each of
  the four stages (one --help group per stage), plus --repair-attempts.
  Every flag overrides the matching config key."""
  for stage in STAGES:
    group = parser.add_argument_group(f"{stage} stage", _STAGE_HELP[stage])
    group.add_argument(
      f"--{stage}-model", default=None, metavar="ID",
      help="model id (gpt-*, claude-*, gemini-*, or an org/model slug)",
    )
    group.add_argument(
      f"--{stage}-effort", default=None, choices=EFFORT_LEVELS,
      help="reasoning effort",
    )
    group.add_argument(
      f"--{stage}-speed", default=None, choices=_SPEEDS,
      help="OpenAI service tier (fast and ultrafast are premium-priced)",
    )
    group.add_argument(
      f"--{stage}-max-output-tokens", default=None, type=int, metavar="N",
      help="cap on the stage's output tokens",
    )
  parser.add_argument(
    "--repair-attempts", type=int, default=None, metavar="N",
    help="how many times a question that fails validation is repaired and "
         "re-validated before it is dropped (config num_repair_attempts; "
         f"default {DEFAULT_REPAIR_ATTEMPTS})",
  )


def resolve_counts(
  raw_cfg: dict, args: argparse.Namespace, *, default: int, max_per_type: int
) -> dict[str, int]:
  """The cluster composition: each type's flag, else its config key, else
  `default`. Raises ValueError on a value outside 0..max_per_type."""
  counts: dict[str, int] = {}
  for qtype in QUESTION_TYPES:
    value = getattr(args, qtype)
    if value is None:
      value = raw_cfg.get(qtype)
    if value is None:
      value = default
    try:
      count = int(value)
    except (TypeError, ValueError) as exc:
      raise ValueError(f"The {qtype} count must be a whole number.") from exc
    if not 0 <= count <= max_per_type:
      raise ValueError(f"The {qtype} count must be between 0 and {max_per_type}.")
    counts[qtype] = count
  return counts


def count_flags_given(args: argparse.Namespace) -> list[str]:
  return [f"--{t}" for t in QUESTION_TYPES if getattr(args, t) is not None]


def resolve_settings(
  raw_cfg: dict,
  args: argparse.Namespace,
  *,
  prior: dict | None = None,
  select_best_threshold: float | None = None,
) -> AdvancedSettings:
  """Every stage's model settings plus the repair budget, fully resolved.

  Precedence, lowest to highest: the documented fallbacks, the config file,
  `prior` (the settings a run being resumed was started with, in
  AdvancedSettings.to_dict() form), then the command-line flags. Raises
  ValueError with a user-facing message on any invalid value (unknown model
  id or effort level, a non-OpenAI validator/judge model, a speed tier the
  model doesn't support, ...).
  """
  prior = prior or {}
  stages = stage_panel_defaults(raw_cfg)
  out: dict[str, Any] = {}
  for stage in STAGES:
    st = dict(stages[stage])
    prior_st = prior.get(stage)
    if isinstance(prior_st, dict) and prior_st:
      # A recorded stage is authoritative about all four of its fields: an
      # absent one means "off" / "no cap", not "whatever the config says".
      st = {
        "model": prior_st.get("model") or st["model"],
        "effort": prior_st.get("effort") or st["effort"],
        "fast": prior_st.get("fast"),
        "max_output_tokens": prior_st.get("max_output_tokens"),
      }
    model = getattr(args, f"{stage}_model")
    if model is not None:
      st["model"] = model
    effort = getattr(args, f"{stage}_effort")
    if effort is not None:
      st["effort"] = effort
    speed = getattr(args, f"{stage}_speed")
    if speed is not None:
      st["fast"] = None if speed == "standard" else speed
    elif model is not None and st["fast"] and speed_error(model, st["fast"]):
      # Switching models with a flag keeps the speed-up the new model can
      # still do, rather than failing on a tier inherited from the config:
      # none for a non-OpenAI model, "fast" where "ultrafast" isn't offered.
      st["fast"] = "fast" if model.startswith("gpt-") else None
    tokens = getattr(args, f"{stage}_max_output_tokens")
    if tokens is not None:
      st["max_output_tokens"] = tokens
    out[stage] = st

  repairs = args.repair_attempts
  if repairs is None:
    repairs = prior.get("num_repair_attempts")
  if repairs is None:
    repairs = raw_cfg.get("num_repair_attempts")
  if repairs is None:
    repairs = DEFAULT_REPAIR_ATTEMPTS
  out["num_repair_attempts"] = repairs
  if select_best_threshold is not None:
    out["select_best_threshold"] = select_best_threshold
  return parse_advanced(out)


def show_path(path: str | Path) -> str:
  """`path` for display: relative to the current directory when it is
  inside it, as given otherwise."""
  try:
    return str(Path(path).resolve().relative_to(Path.cwd().resolve()))
  except ValueError:
    return str(path)


def plan_row(label: str, value: object) -> str:
  """One aligned "label: value" line of a run's printed plan."""
  return f"  {label + ':':<21}{value}"


def describe_settings(adv: AdvancedSettings) -> list[str]:
  """One printable plan line per stage, plus the repair budget."""
  labels = {
    "research": "research", "qgen": "generation/repair",
    "validator": "validation", "judge": "judging",
  }
  lines = []
  for stage in STAGES:
    ov = getattr(adv, stage)
    extras = [f"effort {ov.effort}"]
    if ov.fast:
      extras.append(ov.fast)
    if ov.max_output_tokens is not None:
      extras.append(f"max {ov.max_output_tokens} output tokens")
    lines.append(plan_row(labels[stage], f"{ov.model} ({', '.join(extras)})"))
  lines.append(plan_row("repair attempts", adv.num_repair_attempts))
  return lines
