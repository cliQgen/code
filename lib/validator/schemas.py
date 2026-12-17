from __future__ import annotations

from typing import Any


def validator_result_schema() -> dict[str, Any]:
  return {
    "type": "object",
    "properties": {
      "success": {
        "type": "boolean",
        "description": "True if the candidate question passes the validator check."
      },
      "explanation": {
        "type": "string",
        "description": "A brief explanation of why the question passed or failed."
      },
    },
    "required": ["success", "explanation"],
    "additionalProperties": False,
  }
