from __future__ import annotations

from typing import Callable

from lib.qgen.models import Model, ModelType
from lib.tokens import TokenUsage

from .repair_claude import claude_repair
from .repair_gemini import gemini_repair
from .repair_open import open_repair
from .repair_openai import chatgpt_repair
from .types import RepairContent


_REPAIR_REGISTRY: dict[ModelType, Callable[..., RepairContent]] = {
  ModelType.CHATGPT: chatgpt_repair,
  ModelType.CLAUDE: claude_repair,
  ModelType.GEMINI: gemini_repair,
  ModelType.OPEN: open_repair,
}


def execute_repair(
  repair_prompt: str,
  model: Model,
  check_names: list[str],
  usage: TokenUsage | None = None,
) -> RepairContent:
  provider_fn = _REPAIR_REGISTRY.get(model.type)
  if provider_fn is None:
    raise ValueError(f"No repair provider registered for model type: {model.type}")
  return provider_fn(repair_prompt, model, check_names, usage=usage)
