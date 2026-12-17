from __future__ import annotations

from typing import Any


def repair_content_schema(check_names: list[str]) -> dict[str, Any]:
  per_check_properties = {
    name: {"type": "string"} for name in check_names
  }

  return {
    "type": "object",
    "properties": {
      "overall_plan": {
        "type": "string",
      },
      "per_check_plan": {
        "type": "object",
        "description": (
          "Map from validator check name to the plan for that check. "
          "Must include exactly one entry per check."
        ),
        "properties": per_check_properties,
        "required": list(check_names),
        "additionalProperties": False,
      },
      "question": {
        "type": "string",
      },
      "resolution_criteria": {
        "type": "string",
      },
      "answers": {
        "type": "array",
        "items": {"type": "string"},
        "description": (
          "The repaired multiple-choice answer set. Binomial questions "
          "use ['YES', 'NO']; multinomial/ordinal questions use any "
          "list of mutually exclusive answers."
        ),
      },
    },
    "required": [
      "overall_plan",
      "per_check_plan",
      "question",
      "resolution_criteria",
      "answers",
    ],
    "additionalProperties": False,
  }
