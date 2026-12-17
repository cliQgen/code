from __future__ import annotations

from typing import Any

from .models import Model

# Provider-agnostic effort levels for the {stage}_effort settings. Each
# provider maps them onto its own API knob below; levels a
# provider doesn't support clamp to the nearest one it does.
EFFORT_LEVELS = ("minimal", "low", "medium", "high", "xhigh", "max")

# OpenAI speed tiers (the Responses API `service_tier`), stored in
# Model.fast. "fast" (premium, up to 2.5x faster) was verified live on
# gpt-5.6 2026-08-12; "ultrafast" only on gpt-6-astra (2026-11-09 — gpt-5.6,
# gpt-5.6-luna and gpt-5.4 answer 400 "Invalid service_tier argument").
SPEED_TIERS = ("fast", "ultrafast")
ULTRAFAST_MODELS = frozenset({"gpt-6-astra"})


def parse_speed(raw: object) -> str | None:
  """Normalize a speed setting from a config or the wire: true / "fast" ->
  "fast", "ultrafast" -> "ultrafast", false / None / "" / "off" -> None
  (standard tier). Raises ValueError on anything else."""
  if raw is None or raw is False or raw == "" or raw == "off":
    return None
  if raw is True:
    return "fast"
  if isinstance(raw, str) and raw in SPEED_TIERS:
    return raw
  raise ValueError(
    f"Invalid speed {raw!r}; expected off, {' or '.join(SPEED_TIERS)}."
  )


def speed_error(model_str: str, speed: str | None) -> str | None:
  """Why `model_str` can't run at `speed`, or None if it can."""
  if speed is None:
    return None
  if not model_str.startswith("gpt-"):
    return f"{speed} mode is OpenAI-only; {model_str} does not support it."
  if speed == "ultrafast" and model_str not in ULTRAFAST_MODELS:
    return (
      f"ultrafast mode is only available on {', '.join(sorted(ULTRAFAST_MODELS))}, "
      f"not {model_str}."
    )
  return None


def openai_kwargs(model: Model) -> dict[str, Any]:
  """Extra client.responses.create kwargs for an OpenAI call.

  Effort maps to the Responses API `reasoning.effort` (minimal/low/medium/
  high); xhigh and max clamp to high. The token cap maps to
  `max_output_tokens`.
  """
  extra: dict[str, Any] = {}
  if model.effort is not None:
    effort = "high" if model.effort in ("xhigh", "max") else model.effort
    extra["reasoning"] = {"effort": effort}
  if model.max_output_tokens is not None:
    extra["max_output_tokens"] = model.max_output_tokens
  if model.fast:
    # OpenAI speed tier ("fast" / "ultrafast", see SPEED_TIERS):
    # premium-priced, faster responses.
    extra["service_tier"] = model.fast
  return extra


def anthropic_kwargs(model: Model, default_max_tokens: int) -> dict[str, Any]:
  """Extra client.messages.create kwargs for an Anthropic call.

  Anthropic requires max_tokens on every request, so this always returns it
  (the override if set, else the caller's historical default). Effort maps
  to `output_config.effort` (low/medium/high/xhigh/max on current Claude
  models); minimal clamps to low.
  """
  extra: dict[str, Any] = {
    "max_tokens": model.max_output_tokens
    if model.max_output_tokens is not None
    else default_max_tokens,
  }
  if model.effort is not None:
    effort = "low" if model.effort == "minimal" else model.effort
    extra["output_config"] = {"effort": effort}
  return extra


# Gemini 2.x maps effort onto a thinking-token budget.
_GEMINI_THINKING_BUDGET = {
  "minimal": 0,
  "low": 2048,
  "medium": 8192,
  "high": 24576,
  "xhigh": 32768,
  "max": 32768,
}


def gemini_config_kwargs(model: Model) -> dict[str, Any]:
  """Extra types.GenerateContentConfig kwargs for a Gemini call.

  Gemini 3 models take a discrete `thinking_level`; earlier (2.x) models
  take a numeric `thinking_budget`. The token cap maps to
  `max_output_tokens` on both.
  """
  from google.genai import types

  extra: dict[str, Any] = {}
  if model.effort is not None:
    if model.version.startswith("gemini-3"):
      level = "low" if model.effort in ("minimal", "low") else "high"
      extra["thinking_config"] = types.ThinkingConfig(thinking_level=level)
    else:
      extra["thinking_config"] = types.ThinkingConfig(
        thinking_budget=_GEMINI_THINKING_BUDGET[model.effort]
      )
  if model.max_output_tokens is not None:
    extra["max_output_tokens"] = model.max_output_tokens
  return extra


def open_kwargs(model: Model) -> dict[str, Any]:
  """Extra client.chat.completions.create kwargs for an open-weights model
  behind an OpenAI-compatible endpoint (OpenRouter by default).

  Effort maps onto OpenRouter's unified `reasoning.effort`, whose ladder
  (minimal/low/medium/high/xhigh/max) matches EFFORT_LEVELS exactly; it goes
  in `extra_body` because the OpenAI SDK doesn't know the field, and is only
  sent when set so hosts that don't understand it (vLLM, Tinker) aren't
  bothered by default. The token cap maps to Chat Completions `max_tokens`.
  `fast` is an OpenAI service tier and is ignored here.
  """
  extra: dict[str, Any] = {}
  if model.effort is not None:
    extra["extra_body"] = {"reasoning": {"effort": model.effort}}
  if model.max_output_tokens is not None:
    extra["max_tokens"] = model.max_output_tokens
  return extra
