from __future__ import annotations

from typing import Any


def background_research_schema() -> dict[str, Any]:
  # One property per core section of the background-research prompt
  # (prompts/qgen/background_research_tree_model.txt). The two narrative
  # sections are strings; the six enumerable sections are arrays of
  # self-contained items. The prompt itself carries the detailed per-section guidance, so
  # the schema only fixes the shape.
  return {
    "type": "object",
    "properties": {
      # Section 1 — narrative summary of the seed question's topic.
      "direct_issue_summary": {
        "type": "string",
      },
      # Section 2 — procedural background / resolution mechanics.
      "rules_and_procedures": {
        "type": "string",
      },
      # Section 3 — key facts and durable background conditions.
      "key_facts": {
        "type": "string",
      },
      # Section 4 — recent developments (each with date / link / why).
      "recent_developments": {
        "type": "string",
      },
      # Section 5 — major uncertainties and live decision points.
      "major_uncertainties": {
        "type": "string",
      },
      # Section 6 — data, indicators, and tracking sources.
      "data_and_indicators": {
        "type": "string",
      },
      # Section 7 — historical precedents and analogies.
      "historical_precedents": {
        "type": "string",
      },
      # Section 8 — adjacent issue spaces.
      "adjacent_issue_spaces": {
        "type": "string",
      },
    },
    "required": [
      "direct_issue_summary",
      "rules_and_procedures",
      "key_facts",
      "recent_developments",
      "major_uncertainties",
      "data_and_indicators",
      "historical_precedents",
      "adjacent_issue_spaces",
    ],
    "additionalProperties": False,
  }


def qgen_content_schema() -> dict[str, Any]:
  # Matches the new ForecastQuestion shape:
  #   question / resolution_criteria / answers (list of strings).
  # Binomial questions return answers == ["YES", "NO"]; multinomial and
  # ordinal questions return any list of mutually exclusive answers
  # (the per-type prompt enforces the count and the bin/named-option
  # distinction).
  return {
    "type": "object",
    "properties": {
      "background_info": {
        "type": "string",
      },
      "reasoning": {
        "type": "string",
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
          "The multiple-choice answer set. Binomial questions use "
          "['YES', 'NO']; multinomial/ordinal questions use any list "
          "of mutually exclusive answers."
        ),
      },
    },
    "required": [
      "background_info",
      "reasoning",
      "question",
      "resolution_criteria",
      "answers",
    ],
    "additionalProperties": False,
  }
