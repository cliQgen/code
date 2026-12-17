from __future__ import annotations

from dataclasses import dataclass
from typing import Union


@dataclass
class ValidatorResult:
  success: bool
  explanation: str


@dataclass(frozen=True)
class ValidatorSpec:
  """How a single validator should run.

  `prompt` is the path to its prompt template. `websearch_allowed` marks
  the validators that must browse the web to do their job (e.g. checking
  that links resolve and say what the question claims) — those calls get
  the OpenAI web_search tool; the rest run tool-free.
  """

  prompt: str
  websearch_allowed: bool = False


# A validator's config value may be written either as a bare prompt-path
# string (web search off) or as a {"prompt": ..., "websearch_allowed": ...}
# object. `as_validator_spec` normalizes both — and an already-built spec —
# into a ValidatorSpec, so callers never have to branch on the raw shape.
ValidatorConfig = Union[str, dict, ValidatorSpec]


def as_validator_spec(value: ValidatorConfig) -> ValidatorSpec:
  if isinstance(value, ValidatorSpec):
    return value
  if isinstance(value, str):
    return ValidatorSpec(prompt=value)
  if isinstance(value, dict):
    prompt = value.get("prompt")
    if not isinstance(prompt, str) or not prompt:
      raise ValueError(
        "validator config object must have a non-empty string 'prompt' field; "
        f"got {value!r}"
      )
    return ValidatorSpec(
      prompt=prompt,
      websearch_allowed=bool(value.get("websearch_allowed", False)),
    )
  raise ValueError(
    "validator config must be a prompt-path string or a "
    "{'prompt': ..., 'websearch_allowed': ...} object; "
    f"got {type(value).__name__}: {value!r}"
  )
