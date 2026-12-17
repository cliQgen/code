"""Refresh config/pricing.json from LiteLLM's community price map.

generate_suite.py (always) and generate_questions.py (with --token-report)
turn token counts into USD using config/pricing.json. No provider offers an
official per-token pricing API, so this pulls LiteLLM's community-maintained
price map (updated at model launch) and writes USD-per-1M rates into
config/pricing.json for the models this project uses: every stage model
named in config/generate_questions.json and config/generate_suite.json, plus
any model already in pricing.json. Models not found in the map are reported
and left unchanged for you to set manually. Speed-tier entries such as
"gpt-5.6@fast" are not in the map and are always left as they are.

Usage:
  python sync_prices.py                             # models from the configs + pricing.json
  python sync_prices.py gpt-5.4 claude-sonnet-4-6   # update only these
  python sync_prices.py --config config/my_suite.json
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
_PRICING_PATH = _ROOT / "config" / "pricing.json"
_DEFAULT_CONFIGS = (
  _ROOT / "config" / "generate_questions.json",
  _ROOT / "config" / "generate_suite.json",
)
_STAGES = ("research", "qgen", "validator", "judge")
_LITELLM_URL = (
  "https://raw.githubusercontent.com/BerriAI/litellm/main/"
  "model_prices_and_context_window.json"
)
_PER = 1_000_000  # prices are stored per 1,000,000 tokens


def fetch_price_map(url: str) -> dict:
  with urllib.request.urlopen(url, timeout=30) as resp:  # noqa: S310 (trusted URL)
    return json.loads(resp.read().decode("utf-8"))


def to_per_million(entry: dict) -> dict[str, float] | None:
  """Convert a LiteLLM model entry (per-token $) to per-1M input/output rates."""
  if not isinstance(entry, dict) or "input_cost_per_token" not in entry:
    return None
  out = {
    "input": round(entry["input_cost_per_token"] * _PER, 6),
    "output": round(entry.get("output_cost_per_token", 0.0) * _PER, 6),
  }
  # Prompt-cache hits, billed cheaper than fresh input. Written between the
  # two so the JSON reads input / cached_input / output; omitted when the map
  # has no rate, which lib/pricing.py treats as "bill cached at input rate".
  cached = entry.get("cache_read_input_token_cost")
  if cached is not None:
    out = {
      "input": out["input"],
      "cached_input": round(cached * _PER, 6),
      "output": out["output"],
    }
  return out


def config_models(paths: list[Path]) -> set[str]:
  """Every {stage}_model named by the given config files."""
  models: set[str] = set()
  for path in paths:
    raw = json.loads(path.read_text(encoding="utf-8"))
    for stage in _STAGES:
      value = raw.get(f"{stage}_model")
      if isinstance(value, str) and value:
        models.add(value)
  return models


def main() -> None:
  ap = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
  )
  ap.add_argument("models", nargs="*", help="specific model versions to update")
  ap.add_argument(
    "--config", action="append", default=None, metavar="PATH",
    help="config file to read stage models from; repeat for several "
         "(default: config/generate_questions.json and config/generate_suite.json)",
  )
  ap.add_argument("--url", default=_LITELLM_URL, help="price-map JSON URL")
  args = ap.parse_args()

  existing = (
    json.loads(_PRICING_PATH.read_text(encoding="utf-8"))
    if _PRICING_PATH.exists() else {}
  )

  if args.models:
    models = args.models
  else:
    if args.config:
      configs = [Path(p) for p in args.config]
      absent = [str(p) for p in configs if not p.exists()]
      if absent:
        raise SystemExit(f"No config file at {', '.join(absent)}.")
    else:
      configs = [p for p in _DEFAULT_CONFIGS if p.exists()]
    models = sorted({
      *config_models(configs),
      # Comment keys ("_...") and speed-tier entries ("<model>@fast") aren't
      # model ids the price map knows.
      *(k for k in existing if not k.startswith("_") and "@" not in k),
    })

  print(f"Fetching price map: {args.url}")
  price_map = fetch_price_map(args.url)

  updated: list[str] = []
  missing: list[str] = []
  for model in models:
    entry = price_map.get(model)
    if entry is None and "/" in model:
      # Open-weights models are named by their OpenRouter org/model slug;
      # LiteLLM's map files those under an "openrouter/" prefix.
      entry = price_map.get(f"openrouter/{model}")
    rate = to_per_million(entry or {})
    if rate is None:
      missing.append(model)
      continue
    existing[model] = rate
    updated.append(f"{model} (in ${rate['input']}/M, out ${rate['output']}/M)")

  _PRICING_PATH.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")

  print(f"Updated {len(updated)} model(s) in {_PRICING_PATH}:")
  for line in updated:
    print(f"  - {line}")
  if missing:
    print(f"\nNot found in the price map (left unchanged): {missing}", file=sys.stderr)
    print("  Set these manually in config/pricing.json.", file=sys.stderr)


if __name__ == "__main__":
  main()
