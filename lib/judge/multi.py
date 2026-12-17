from __future__ import annotations

from typing import Callable

from lib.qgen.models import Model, ModelType

from .claude_provider import claude_judge
from .gemini_provider import gemini_judge
from .openai_provider import openai_judge
from .types import JudgeResult


# Registry dispatch by ModelType, mirroring lib/qgen/generation.py. Each
# provider exposes the same `(version, judge_name, prompt) -> JudgeResult`
# signature so a single judge prompt can be scored by any provider.
_JUDGE_REGISTRY: dict[ModelType, Callable[[str, str, str], JudgeResult]] = {
  ModelType.CHATGPT: openai_judge,
  ModelType.CLAUDE: claude_judge,
  ModelType.GEMINI: gemini_judge,
}


def run_judge_call(model: Model, judge_name: str, prompt: str) -> JudgeResult:
  provider_fn = _JUDGE_REGISTRY.get(model.type)
  if provider_fn is None:
    raise ValueError(f"No judge provider registered for model type: {model.type}")
  return provider_fn(model.version, judge_name, prompt)
