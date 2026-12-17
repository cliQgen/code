from __future__ import annotations

from typing import Any


def did_use_web_search(response: Any) -> bool:
  for item in getattr(response, "output", []):
    if getattr(item, "type", None) == "web_search_call":
      return True
  return False