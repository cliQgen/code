from __future__ import annotations

from typing import Callable

from lib.tokens import TokenUsage

from .generation_claude import claude_qgen
from .generation_gemini import gemini_qgen
from .generation_open import open_qgen
from .generation_openai import chatgpt_qgen
from .models import Model, ModelType
from .types import QGenContent

_GENERATION_REGISTRY: dict[ModelType, Callable[..., QGenContent]] = {
  ModelType.CHATGPT: chatgpt_qgen,
  ModelType.CLAUDE: claude_qgen,
  ModelType.GEMINI: gemini_qgen,
  ModelType.OPEN: open_qgen,
}


def execute_qgen(
  qgen_prompt: str, model: Model, usage: TokenUsage | None = None
) -> QGenContent:
  provider_fn = _GENERATION_REGISTRY.get(model.type)
  if provider_fn is None:
    raise ValueError(f"No generation provider registered for model type: {model.type}")
  return provider_fn(qgen_prompt, model, usage=usage)
