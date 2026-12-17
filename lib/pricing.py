"""Token -> USD cost computation from a config-driven price table.

Prices live in config/pricing.json as USD per 1,000,000 tokens, keyed by model
version string, e.g. {"gpt-5.4": {"input": 2.50, "output": 15.00}}. There is no
official provider API for per-token prices, so the table is maintained manually
(or refreshed from LiteLLM's community price map via sync_prices.py).

`cost_usd` prices one stage's TokenUsage at its model's rates. Unknown models
cost 0.0 (and `missing_models` lets callers warn about that rather than silently
under-reporting).
"""

from __future__ import annotations

import json
from pathlib import Path

from lib.tokens import TokenUsage

_DEFAULT_PRICING_PATH = Path(__file__).resolve().parents[1] / "config" / "pricing.json"

# Prices are quoted per this many tokens.
_PER = 1_000_000


def load_prices(path: str | Path | None = None) -> dict[str, dict[str, float]]:
  """Load the price table, dropping comment keys (those starting with '_')."""
  p = Path(path) if path is not None else _DEFAULT_PRICING_PATH
  if not p.exists():
    return {}
  data = json.loads(p.read_text(encoding="utf-8"))
  return {k: v for k, v in data.items() if not k.startswith("_")}


def cost_usd(usage: TokenUsage, model: str, prices: dict[str, dict[str, float]]) -> float:
  """USD cost of `usage` at `model`'s rates. 0.0 if model unknown.

  Cached input tokens are billed at the optional `cached_input` rate (defaults
  to the normal input rate if not set). Reasoning tokens are already part of
  `output_tokens`, so they're billed at the output rate with everything else —
  no separate term.
  """
  rate = prices.get(model)
  if not rate and "@" in model:
    # OpenAI speed-tier usage ("<model>@fast" / "@ultrafast") without its own
    # premium entry: bill at the base model's standard rates rather than $0
    # (undercounts the premium until a tier entry is added to pricing.json).
    rate = prices.get(model.split("@", 1)[0])
  if not rate:
    return 0.0
  input_rate = rate.get("input", 0.0)
  cached_rate = rate.get("cached_input", input_rate)
  output_rate = rate.get("output", 0.0)
  return (
    usage.uncached_input_tokens / _PER * input_rate
    + usage.cached_input_tokens / _PER * cached_rate
    + usage.output_tokens / _PER * output_rate
  )


def missing_models(models: list[str], prices: dict[str, dict[str, float]]) -> list[str]:
  """Which of `models` have no price entry (so their cost will read 0)."""
  seen: list[str] = []
  for m in models:
    if m and m not in prices and m not in seen:
      seen.append(m)
  return seen
