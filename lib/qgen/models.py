from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class ModelType(Enum):
  CHATGPT = "chatgpt"
  CLAUDE = "claude"
  GEMINI = "gemini"
  # Open-weights models (Inkling, Qwen, Muse/Llama, GLM, ...) served behind
  # an OpenAI-compatible Chat Completions endpoint — OpenRouter by default
  # (see lib/qgen/open_provider.py). Generation and repair only: the
  # provider has no web search, so research/validation/judging can't use it.
  OPEN = "open"


@dataclass(frozen=True)
class Model:
  type: ModelType
  version: str
  # Optional per-run overrides (the {stage}_effort / _max_output_tokens /
  # _fast settings; None means "use the provider's default"). `effort` is a
  # provider-agnostic
  # reasoning-effort level; each provider maps it to its own API knob (see
  # lib/qgen/model_params.py). `max_output_tokens` caps the response size.
  # `fast` is an OpenAI speed tier sent as service_tier: None (standard),
  # "fast" (premium, up to 2.5x faster) or "ultrafast" (gpt-6-astra only;
  # see lib/qgen/model_params.py). Ignored by other providers.
  effort: str | None = None
  max_output_tokens: int | None = None
  fast: str | None = None

  def __str__(self) -> str:
    return self.version


_PREFIX_TO_MODEL_TYPE: dict[str, ModelType] = {
  "gpt-": ModelType.CHATGPT,
  "claude-": ModelType.CLAUDE,
  "gemini-": ModelType.GEMINI,
}


def parse_model(model_str: str) -> Model:
  for prefix, model_type in _PREFIX_TO_MODEL_TYPE.items():
    if model_str.startswith(prefix):
      return Model(type=model_type, version=model_str)
  # Open-weights models go by their host's org/model slug ("z-ai/glm-5.3",
  # "thinkingmachines/inkling"). A slash can't collide with the prefixes
  # above, and a fine-tuned checkpoint id ("myorg/qgen-inkling-v1") routes
  # the same way with no code change.
  if "/" in model_str:
    return Model(type=ModelType.OPEN, version=model_str)
  raise ValueError(
    f"Unknown model '{model_str}'. "
    f"Expected a model starting with one of: {', '.join(_PREFIX_TO_MODEL_TYPE.keys())}, "
    f"or an org/model slug for an open-weights model."
  )
