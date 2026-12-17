from __future__ import annotations

from pathlib import Path

from lib.qgen.types import ForecastQuestion

from .types import ValidatorConfig, as_validator_spec


def _repo_root() -> Path:
  return Path(__file__).resolve().parents[2]


def load_prompt(prompt_filepath: str) -> str:
  path = _repo_root() / prompt_filepath
  return path.read_text(encoding="utf-8")


def construct_validator_prompts(
  question: ForecastQuestion,
  validators: dict[str, ValidatorConfig],
) -> dict[str, str]:
  prompts: dict[str, str] = {}
  for validator_name, config in validators.items():
    spec = as_validator_spec(config)
    template = load_prompt(spec.prompt)
    prompts[validator_name] = template.format(
      question=question,
    )
  return prompts