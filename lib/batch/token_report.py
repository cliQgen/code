"""Token/cost report over enriched output rows (the --token-report flag).

Reads the per-stage token breakdown (uncached_input / cached_input /
reasoning_output / response_output for background_research, qgen,
validators, repair, judges) and the per-stage cost columns, aggregates them
into per-question averages, and splits cost into input vs output so you can
see whether shrinking prompts would help.

Background research runs once per seed and is shared by that seed's whole
cluster, but the enriched rows repeat its full token/cost figures on every
question of the cluster. The report counts it once per seed, so the
per-question research figure is amortized across the cluster and the totals
are what was actually spent on the rows shown.

What the rows cannot show: questions that were dropped because their
validators never passed (the pipeline discards their usage) and seeds that
were retried after a rate limit (only the final attempt is written out).
"""

from __future__ import annotations

from .seed_runner import STAGE_COLUMNS, STAGE_MODEL_KEYS

_TYPES = ("uncached_input", "cached_input", "reasoning_output", "response_output")
_RESEARCH = "background_research"
_PER = 1_000_000  # prices are quoted per this many tokens


def _num(value: object) -> float:
  try:
    return float(value)  # type: ignore[arg-type]
  except (TypeError, ValueError):
    return 0.0


def _rate(model: str, prices: dict[str, dict[str, float]]) -> dict[str, float] | None:
  """`model`'s price entry, with lib.pricing.cost_usd's fallback from a
  speed-tier key ("<model>@fast") to the base model."""
  rate = prices.get(model)
  if not rate and "@" in model:
    rate = prices.get(model.split("@", 1)[0])
  return rate or None


def token_report(
  header: list[str],
  rows: list[list],
  stage_models: dict[str, str],
  prices: dict[str, dict[str, float]],
  title: str = "",
) -> str:
  """The report as printable text.

  `header` / `rows` are enriched output (lib.batch.enriched_header /
  enriched_row, or a generate_suite.py CSV read back). `stage_models` maps
  each pipeline stage to the model that ran it (lib.batch.stage_models_from)
  and `prices` is the config/pricing.json table; together they give each
  stage's input/output rates for the cost split.
  """
  missing = [f"{s}_{t}" for s in STAGE_COLUMNS for t in _TYPES if f"{s}_{t}" not in header]
  if missing:
    return (
      "No token report: the rows carry no per-stage token columns "
      f"(missing {missing[0]}, ...)."
    )
  n = len(rows)
  if n == 0:
    return "No token report: no questions."
  idx = {c: i for i, c in enumerate(header)}

  def cell(row: list, col: str) -> float:
    i = idx.get(col)
    return _num(row[i]) if i is not None and i < len(row) else 0.0

  # Research is repeated on every row of its seed's cluster: keep one row
  # per seed for it. Without a seed_number column every row stands alone.
  seed_col = idx.get("seed_number")
  if seed_col is None:
    research_rows = rows
  else:
    seen: set[str] = set()
    research_rows = []
    for row in rows:
      key = str(row[seed_col]) if seed_col < len(row) else ""
      if key not in seen:
        seen.add(key)
        research_rows.append(row)
  n_seeds = len(research_rows)

  def total(stage: str, suffix: str) -> float:
    source = research_rows if stage == _RESEARCH else rows
    return sum(cell(r, f"{stage}_{suffix}") for r in source)

  tokens = {s: {t: total(s, t) for t in _TYPES} for s in STAGE_COLUMNS}
  cost = {s: total(s, "cost") for s in STAGE_COLUMNS}
  in_tot = sum(tokens[s]["uncached_input"] + tokens[s]["cached_input"] for s in STAGE_COLUMNS)
  out_tot = sum(tokens[s]["reasoning_output"] + tokens[s]["response_output"] for s in STAGE_COLUMNS)
  cached = sum(tokens[s]["cached_input"] for s in STAGE_COLUMNS)
  reasoning = sum(tokens[s]["reasoning_output"] for s in STAGE_COLUMNS)
  total_cost = sum(cost.values())

  # Input/output cost split, each stage priced at its own model's rates.
  input_cost = output_cost = 0.0
  unpriced: list[str] = []
  for s in STAGE_COLUMNS:
    model = stage_models.get(STAGE_MODEL_KEYS[s], "")
    rate = _rate(model, prices)
    if rate is None:
      if model and model not in unpriced and any(tokens[s].values()):
        unpriced.append(model)
      continue
    in_rate = rate.get("input", 0.0)
    cached_rate = rate.get("cached_input", in_rate)
    out_rate = rate.get("output", 0.0)
    input_cost += (
      tokens[s]["uncached_input"] * in_rate + tokens[s]["cached_input"] * cached_rate
    ) / _PER
    output_cost += (
      tokens[s]["reasoning_output"] + tokens[s]["response_output"]
    ) * out_rate / _PER

  seeds = f"{n_seeds} seed{'s' if n_seeds != 1 else ''}"
  questions = f"{n} question{'s' if n != 1 else ''}"
  lines = [
    f"== Token/cost report{': ' + title if title else ''} "
    f"({questions} from {seeds}, average per question) ==",
    "",
  ]
  hdr = (
    f"{'stage':<20}{'uncached_in':>13}{'cached_in':>11}{'reasoning':>11}"
    f"{'response':>10}{'cost':>10}"
  )
  rule = "-" * len(hdr)
  lines += [hdr, rule]
  for s in STAGE_COLUMNS:
    c = tokens[s]
    lines.append(
      f"{s:<20}{c['uncached_input'] / n:>13,.0f}{c['cached_input'] / n:>11,.0f}"
      f"{c['reasoning_output'] / n:>11,.0f}{c['response_output'] / n:>10,.0f}"
      f"{'$' + format(cost[s] / n, '.4f'):>10}"
    )
  lines += [
    rule,
    f"{'total':<20}{(in_tot - cached) / n:>13,.0f}{cached / n:>11,.0f}"
    f"{reasoning / n:>11,.0f}{(out_tot - reasoning) / n:>10,.0f}"
    f"{'$' + format(total_cost / n, '.4f'):>10}",
  ]

  pct_cached = 100 * cached / in_tot if in_tot else 0
  pct_reason = 100 * reasoning / out_tot if out_tot else 0
  lines += [
    "",
    "per question (avg):",
    f"  input tokens:  {in_tot / n:>10,.0f}  ({pct_cached:.0f}% cached - billed cheaper)",
    f"  output tokens: {out_tot / n:>10,.0f}  ({pct_reason:.0f}% reasoning)",
    f"  cost:          {'$' + format(total_cost / n, '.4f'):>10}  "
    f"(${total_cost:,.2f} in total)",
  ]

  split = input_cost + output_cost
  if split > 0:
    pi = 100 * input_cost / split
    po = 100 * output_cost / split
    lines += [
      "",
      "cost split (each stage at its model's current rates in config/pricing.json):",
      f"  input  cost: ${input_cost / n:.4f}/q  ({pi:.0f}%)",
      f"  output cost: ${output_cost / n:.4f}/q  ({po:.0f}%)",
      "",
      "verdict: shrinking input prompts would cut roughly the input share "
      f"(~{pi:.0f}% of cost). Output/reasoning (~{po:.0f}%) is unaffected by "
      "prompt size.",
    ]
  if unpriced:
    lines += [
      "",
      f"(no price for {', '.join(unpriced)} in config/pricing.json - "
      f"{'its' if len(unpriced) == 1 else 'their'} stages are missing from the "
      "cost split; add the model or run sync_prices.py)",
    ]
  lines += [
    "",
    "Background research runs once per seed and is shared by that seed's",
    "questions, so its tokens and cost are spread across them above. Dropped",
    "questions (validators never passed) and retried seeds are not in the",
    "rows, so their spend is not counted here.",
  ]
  return "\n".join(lines)
