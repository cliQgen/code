from __future__ import annotations

from typing import Any


def to_gemini_schema(schema: Any) -> Any:
  """Adapt a raw JSON Schema dict for Gemini's ``response_schema``.

  Gemini's structured-output schema is a restricted OpenAPI subset that
  rejects the ``additionalProperties`` keyword with a 400 INVALID_ARGUMENT,
  whereas the OpenAI and Claude APIs require/accept it. The raw schemas in
  the ``schemas.py`` modules are shared across all three providers, so this
  helper returns a copy with ``additionalProperties`` stripped recursively,
  leaving everything else untouched.
  """
  if isinstance(schema, dict):
    return {
      key: to_gemini_schema(value)
      for key, value in schema.items()
      if key != "additionalProperties"
    }
  if isinstance(schema, list):
    return [to_gemini_schema(item) for item in schema]
  return schema
