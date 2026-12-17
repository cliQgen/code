"""Per-run overrides of a config's model settings.

Shared by generate_questions.py and generate_suite.py: both resolve their
per-stage settings (config values, then command-line flags; see lib/cli.py)
into one AdvancedSettings object and overlay it on the loaded config.
generate_suite.py also records it in the run's manifest, so a resumed run
keeps the settings it was started with. Its dict form is one object:

  {
    "research":  {"model": ..., "effort": ..., "max_output_tokens": ...},
    "qgen":      {...},            # covers question generation AND repair
    "validator": {...},            # OpenAI-only stage
    "judge":     {...},            # OpenAI-only stage
    "num_repair_attempts": ...,
    "select_best_threshold": ...   # generate_questions.py only
  }

Every field is optional; absent / blank means "keep the config default".
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field

from lib.config.types import AppConfig
from lib.qgen.model_params import EFFORT_LEVELS, parse_speed, speed_error
from lib.qgen.models import Model, ModelType, parse_model


@dataclass
class StageOverride:
  """Advanced-settings overrides for one pipeline stage's model.

  All fields optional; None means "keep the config default". `fast` is the
  stage's OpenAI speed tier (None, "fast" or "ultrafast"; see
  lib/qgen/model_params.py), sent as service_tier."""

  model: str | None = None
  effort: str | None = None
  max_output_tokens: int | None = None
  fast: str | None = None

  def apply(self, base: Model) -> Model:
    m = parse_model(self.model) if self.model else base
    return dataclasses.replace(
      m, effort=self.effort, max_output_tokens=self.max_output_tokens,
      fast=self.fast,
    )


@dataclass
class AdvancedSettings:
  """Per-run overrides of the config's stage models and repair budget.

  `qgen` covers both question generation and repair (they share a model,
  mirroring config.json's single qgen_model)."""

  research: StageOverride = field(default_factory=StageOverride)
  qgen: StageOverride = field(default_factory=StageOverride)
  validator: StageOverride = field(default_factory=StageOverride)
  judge: StageOverride = field(default_factory=StageOverride)
  num_repair_attempts: int | None = None
  # Mean-judge-score bar for generate_questions.py's "select best" flag; not
  # used by generate_suite.py.
  select_best_threshold: float | None = None

  def describe(self) -> str | None:
    """Human-readable summary of the active overrides, for run logs."""
    parts: list[str] = []
    for stage in ("research", "qgen", "validator", "judge"):
      ov: StageOverride = getattr(self, stage)
      for fld in ("model", "effort", "max_output_tokens"):
        val = getattr(ov, fld)
        if val is not None:
          parts.append(f"{stage}.{fld}={val}")
      if ov.fast:
        parts.append(f"{stage}.fast={ov.fast}")
    if self.num_repair_attempts is not None:
      parts.append(f"num_repair_attempts={self.num_repair_attempts}")
    if self.select_best_threshold is not None:
      parts.append(f"select_best_threshold={self.select_best_threshold}")
    return ", ".join(parts) if parts else None

  def to_dict(self) -> dict:
    """Canonical wire/file form: only the fields that are actually set."""
    out: dict = {}
    for stage in ("research", "qgen", "validator", "judge"):
      ov: StageOverride = getattr(self, stage)
      stage_out = {
        fld: getattr(ov, fld)
        for fld in ("model", "effort", "max_output_tokens")
        if getattr(ov, fld) is not None
      }
      if ov.fast:
        stage_out["fast"] = ov.fast
      if stage_out:
        out[stage] = stage_out
    if self.num_repair_attempts is not None:
      out["num_repair_attempts"] = self.num_repair_attempts
    if self.select_best_threshold is not None:
      out["select_best_threshold"] = self.select_best_threshold
    return out


_STAGE_LABELS = {
  "research": "background research",
  "qgen": "generation/repair",
  "validator": "validation",
  "judge": "judging",
}


def parse_advanced(raw: object) -> AdvancedSettings:
  """Parse and validate an `advanced` overrides object.

  Raises ValueError with a user-facing message on any invalid value.
  Absent / blank fields mean "use the config default"."""
  adv = AdvancedSettings()
  if raw is None:
    return adv
  if not isinstance(raw, dict):
    raise ValueError("Advanced settings must be an object.")

  for stage, label in _STAGE_LABELS.items():
    stage_raw = raw.get(stage)
    if stage_raw is None:
      continue
    if not isinstance(stage_raw, dict):
      raise ValueError(f"Advanced settings for {label} must be an object.")
    ov: StageOverride = getattr(adv, stage)

    model_str = str(stage_raw.get("model") or "").strip()
    if model_str:
      try:
        model = parse_model(model_str)
      except ValueError as exc:
        raise ValueError(f"Invalid {label} model: {exc}") from exc
      # Validators and judges are OpenAI-only stages.
      if stage in ("validator", "judge") and model.type != ModelType.CHATGPT:
        raise ValueError(
          f"The {label} model must be an OpenAI model (gpt-*) for now."
        )
      # The open provider has no web search, which research depends on.
      if stage == "research" and model.type == ModelType.OPEN:
        raise ValueError(
          f"The {label} model cannot be an open-weights model (org/model "
          f"slug): research needs web search, which the open provider lacks."
        )
      ov.model = model_str

    effort = str(stage_raw.get("effort") or "").strip()
    if effort:
      if effort not in EFFORT_LEVELS:
        raise ValueError(
          f"Invalid {label} effort '{effort}'. "
          f"Expected one of: {', '.join(EFFORT_LEVELS)}."
        )
      ov.effort = effort

    tokens_raw = stage_raw.get("max_output_tokens")
    if tokens_raw not in (None, ""):
      try:
        tokens = int(tokens_raw)
      except (TypeError, ValueError) as exc:
        raise ValueError(f"The {label} token limit must be a whole number.") from exc
      if tokens < 1:
        raise ValueError(f"The {label} token limit must be at least 1.")
      ov.max_output_tokens = tokens

    try:
      speed = parse_speed(stage_raw.get("fast"))
    except ValueError as exc:
      raise ValueError(f"Invalid {label} speed: {exc}") from exc
    if speed is not None:
      # Speed tiers are OpenAI service tiers ("ultrafast" only on some
      # models); reject an unsupported combination rather than silently
      # ignoring the request.
      if ov.model:
        err = speed_error(ov.model, speed)
        if err:
          raise ValueError(f"The {label} model: {err}")
      ov.fast = speed

  repairs_raw = raw.get("num_repair_attempts")
  if repairs_raw not in (None, ""):
    try:
      repairs = int(repairs_raw)
    except (TypeError, ValueError) as exc:
      raise ValueError("Repair attempts must be a whole number.") from exc
    if repairs < 0:
      raise ValueError("Repair attempts must be 0 or more.")
    adv.num_repair_attempts = repairs

  threshold_raw = raw.get("select_best_threshold")
  if threshold_raw not in (None, ""):
    try:
      threshold = float(threshold_raw)
    except (TypeError, ValueError) as exc:
      raise ValueError("Select best threshold must be a number.") from exc
    if not 0 <= threshold <= 10:
      raise ValueError("Select best threshold must be between 0 and 10.")
    adv.select_best_threshold = threshold

  return adv


def stage_panel_defaults(
  raw_cfg: dict,
  *,
  default_model: str = "gpt-5.6",
  default_effort: str = "medium",
) -> dict[str, dict]:
  """Per-stage settings from a config's flat
  {stage}_model / {stage}_fast / {stage}_effort / {stage}_max_output_tokens
  keys (both programs' configs share this shape), with the
  documented fallbacks for absent keys: gpt-5.6 (-> gpt-5.6-sol) / speed off /
  medium effort / provider token limit. Validated through parse_advanced
  (model ids, effort levels, token caps, OpenAI-only stages) so a bad config
  fails at launch rather than when a run starts."""
  out: dict[str, dict] = {}
  for stage in _STAGE_LABELS:
    out[stage] = {
      "model": raw_cfg.get(f"{stage}_model") or default_model,
      "fast": parse_speed(raw_cfg.get(f"{stage}_fast")),
      "effort": raw_cfg.get(f"{stage}_effort") or default_effort,
      "max_output_tokens": raw_cfg.get(f"{stage}_max_output_tokens"),
    }
  parse_advanced(out)
  return out


def apply_advanced(cfg: AppConfig, adv: AdvancedSettings | None) -> AppConfig:
  """Overlay overrides onto a loaded config."""
  if adv is None:
    return cfg
  return dataclasses.replace(
    cfg,
    research_model=adv.research.apply(cfg.research_model),
    qgen_model=adv.qgen.apply(cfg.qgen_model),
    validator_model=adv.validator.apply(cfg.validator_model),
    judge_model=adv.judge.apply(cfg.judge_model),
    num_repair_attempts=(
      adv.num_repair_attempts
      if adv.num_repair_attempts is not None
      else cfg.num_repair_attempts
    ),
  )
