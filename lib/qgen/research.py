from __future__ import annotations

from typing import Callable

from lib.tokens import TokenUsage

from .models import Model, ModelType
from .research_claude import claude_background_research
from .research_gemini import gemini_background_research
from .research_openai import chatgpt_background_research
from .types import BackgroundResearch

_RESEARCH_REGISTRY: dict[ModelType, Callable[..., tuple[BackgroundResearch, bool]]] = {
  ModelType.CHATGPT: chatgpt_background_research,
  ModelType.CLAUDE: claude_background_research,
  ModelType.GEMINI: gemini_background_research,
}


def execute_background_research(
  research_prompt: str, model: Model, usage: TokenUsage | None = None
) -> tuple[BackgroundResearch, bool]:
  provider_fn = _RESEARCH_REGISTRY.get(model.type)
  if provider_fn is None:
    raise ValueError(f"No research provider registered for model type: {model.type}")
  return provider_fn(research_prompt, model, usage=usage)
