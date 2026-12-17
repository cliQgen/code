from __future__ import annotations

import json
from pathlib import Path

from lib.qgen.models import ModelType, parse_model
from lib.validator.types import ValidatorSpec, as_validator_spec

from .types import AppConfig


# Stage model when a config omits the field ("gpt-5.6" routes to gpt-5.6-sol,
# and is the id config/pricing.json knows).
_DEFAULT_MODEL_ID = "gpt-5.6"


def _model_field(raw: dict, key: str) -> str:
  """A `*_model` config value, defaulting to gpt-5.6 when the key is absent
  (or null). A present-but-wrong value is still an error."""
  value = raw.get(key)
  if value is None:
    return _DEFAULT_MODEL_ID
  if not isinstance(value, str) or not value:
    raise ValueError(f"config.json field '{key}' must be a non-empty string.")
  return value


def _validate_name_to_path_dict(raw: object, field_name: str) -> dict[str, str]:
  if not isinstance(raw, dict):
    raise ValueError(f"config.json field '{field_name}' must be a dictionary.")

  out: dict[str, str] = {}
  for key, value in raw.items():
    if not isinstance(key, str):
      raise ValueError(f"All {field_name} names in config.json must be strings.")
    if not isinstance(value, str):
      raise ValueError(
        f"Path for '{key}' in config.json field '{field_name}' must be a string."
      )
    out[key] = value

  return out


def _parse_validators(raw: object) -> dict[str, ValidatorSpec]:
  """Parse the `validators` config block into name -> ValidatorSpec.

  Each value may be a bare prompt-path string (web search off) or a
  {"prompt": ..., "websearch_allowed": ...} object; both normalize via
  `as_validator_spec`.
  """
  if not isinstance(raw, dict):
    raise ValueError("config.json field 'validators' must be a dictionary.")

  out: dict[str, ValidatorSpec] = {}
  for key, value in raw.items():
    if not isinstance(key, str):
      raise ValueError("All validator names in config.json must be strings.")
    try:
      out[key] = as_validator_spec(value)
    except ValueError as exc:
      raise ValueError(f"Invalid config for validator '{key}': {exc}") from exc

  return out


def load_config(config_path: str | Path) -> AppConfig:
  path = Path(config_path)

  with path.open("r", encoding="utf-8") as f:
    raw = json.load(f)
  if not isinstance(raw, dict):
    raise ValueError(f"{path} must contain a JSON object.")

  # Only generate_suite.py reads seeds from a file (and it checks that one is
  # set); generate_questions.py takes its seed from the command line.
  question_file = raw.get("question_file") or ""
  if not isinstance(question_file, str):
    raise ValueError("config.json field 'question_file' must be a string.")

  output_dir = raw.get("output_dir", "output")
  if not isinstance(output_dir, str) or not output_dir:
    raise ValueError("config.json field 'output_dir' must be a non-empty string.")

  # Time zone label injected into every qgen/repair prompt so generated
  # questions state all dates/times in one consistent zone. Defaults to PDT.
  timezone = raw.get("timezone", "PDT")
  if not isinstance(timezone, str) or not timezone:
    raise ValueError("config.json field 'timezone' must be a non-empty string.")

  research_model = parse_model(_model_field(raw, "research_model"))
  qgen_model = parse_model(_model_field(raw, "qgen_model"))
  validator_model = parse_model(_model_field(raw, "validator_model"))
  judge_model = parse_model(_model_field(raw, "judge_model"))

  if research_model.type == ModelType.OPEN:
    raise ValueError(
      "research_model cannot be an open-weights model (org/model slug): the "
      "research stage needs web search, which the open provider lacks."
    )
  if validator_model.type != ModelType.CHATGPT:
    raise ValueError("validator_model currently only supports ChatGPT models.")
  if judge_model.type != ModelType.CHATGPT:
    raise ValueError("judge_model currently only supports ChatGPT models.")

  num_repair_attempts = raw.get("num_repair_attempts", 0)
  if not isinstance(num_repair_attempts, int) or isinstance(num_repair_attempts, bool):
    raise ValueError("config.json field 'num_repair_attempts' must be an integer.")
  if num_repair_attempts < 0:
    raise ValueError("config.json field 'num_repair_attempts' must be >= 0.")

  validators = _parse_validators(raw.get("validators", {}))
  judges = _validate_name_to_path_dict(raw.get("judges", {}), "judges")

  return AppConfig(
    question_file=question_file,
    output_dir=output_dir,
    timezone=timezone,
    research_model=research_model,
    qgen_model=qgen_model,
    validator_model=validator_model,
    judge_model=judge_model,
    num_repair_attempts=num_repair_attempts,
    validators=validators,
    judges=judges,
  )