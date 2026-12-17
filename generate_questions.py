"""Generate forecasting questions from one seed question, or from one topic.

Give it a seed question (--question, with its --answer options and optional
--criteria) or a bare --topic, and say how many binomial / multinomial /
ordinal questions to generate. It runs background research on the seed
once, then takes each requested question through generation ->
validation/repair -> judging, printing each step as it happens. A question
whose validators still fail after the last repair attempt is dropped.

Outputs, named by the run's stamp (dMMDDYY_tHHMM):

  <output_dir>/qgen_<stamp>.csv    the finished questions: pipe-delimited
                                   question | resolution_criteria | answers
                                   (answers joined with §§§)
  <output_dir>/qgen_<stamp>.xlsx   the same rows as a spreadsheet
  <output_dir>/qgen_<stamp>.json   the full record of the run: the seed, the
                                   background research, and every question
                                   (dropped ones too) with its validator
                                   verdicts and judge scores
  logs/qgen_log_<stamp>.txt        the complete model exchange

Settings come from the config file (--config, default
config/generate_questions.json) and can be overridden by flags; see the
README for every config key.

Ctrl-C stops the run and still writes the questions finished so far.

Examples:
  python generate_questions.py --topic "US-China semiconductor export controls" --binomial 3
  python generate_questions.py --question "Will the Fed cut rates before 1 July 2027?" \\
      --criteria "Resolves on the FOMC's published target range." \\
      --answer Yes --answer No --binomial 2 --multinomial 1 --ordinal 1
  python generate_questions.py --topic "Arctic sea ice" --ordinal 4 --select-best
  python generate_questions.py --topic "AI regulation" --binomial 2 \\
      --qgen-model claude-opus-5 --qgen-effort high --token-report
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from lib import cli
from lib.batch import enriched_header, enriched_row, stage_models_from
from lib.batch.token_report import token_report
from lib.config import load_config
from lib.config.overrides import apply_advanced
from lib.pricing import load_prices, missing_models
from lib.questions import (
  SELECT_MEAN_THRESHOLD,
  RunOutcome,
  RunRequest,
  run as run_generation,
  topic_request,
  validate_request,
)
from lib.questions.export import export_stem, questions_csv, questions_xlsx
from lib.questions.record import RunRecorder
from lib.questions.terminal import (
  TerminalRenderer,
  fmt_duration,
  mean_score,
)

_DEFAULT_CONFIG = "config/generate_questions.json"
# Per-type ceiling on how many questions one seed is asked for.
_MAX_COUNT_PER_TYPE = 6

EXIT_OK = 0
EXIT_FAILED = 1  # the run died, or no question survived validation
EXIT_INTERRUPTED = 130


def parse_args(argv=None) -> argparse.Namespace:
  parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
  )
  seed = parser.add_argument_group(
    "seed", "What to generate from: exactly one of --question or --topic."
  )
  mode = seed.add_mutually_exclusive_group(required=True)
  mode.add_argument("--question", metavar="TEXT", help="a seed forecasting question")
  mode.add_argument(
    "--topic", metavar="TEXT",
    help="a topic to generate questions about, in place of a seed question",
  )
  seed.add_argument(
    "--criteria", default=None, metavar="TEXT",
    help="the seed question's resolution criteria / background (optional)",
  )
  seed.add_argument(
    "--answer", action="append", default=None, metavar="TEXT",
    help="one of the seed question's answer options; repeat for each "
         "(at least two)",
  )
  parser.add_argument(
    "--config", default=_DEFAULT_CONFIG, metavar="PATH",
    help=f"config JSON (default {_DEFAULT_CONFIG})",
  )
  parser.add_argument(
    "--output-dir", default=None, metavar="DIR",
    help="where the output files go (overrides the config's output_dir)",
  )
  parser.add_argument(
    "--select-best", action=argparse.BooleanOptionalAction, default=None,
    help="write only the best questions to the .csv / .xlsx: those whose "
         "mean judge score reaches the threshold, or that are in the top "
         "half of the run (config select_best; default off)",
  )
  parser.add_argument(
    "--select-best-threshold", type=float, default=None, metavar="SCORE",
    help="mean judge score (0-10) that makes a question a best one "
         f"(config select_best_threshold; default {SELECT_MEAN_THRESHOLD})",
  )
  parser.add_argument(
    "--token-report", action="store_true",
    help="print a per-stage token/cost report when the run ends",
  )
  verbosity = parser.add_mutually_exclusive_group()
  verbosity.add_argument(
    "-v", "--verbose", action="store_true",
    help="also print the background research and every validator / judge "
         "explanation",
  )
  verbosity.add_argument(
    "-q", "--quiet", action="store_true",
    help="print only the final summary",
  )
  cli.add_count_arguments(parser, _MAX_COUNT_PER_TYPE)
  cli.add_stage_arguments(parser)
  return parser.parse_args(argv)


def _threshold(raw_cfg: dict, args: argparse.Namespace) -> float:
  raw = args.select_best_threshold
  if raw is None:
    raw = raw_cfg.get("select_best_threshold")
  if raw is None:
    return SELECT_MEAN_THRESHOLD
  try:
    threshold = float(raw)
  except (TypeError, ValueError) as exc:
    raise ValueError("Select best threshold must be a number.") from exc
  if not 0 <= threshold <= 10:
    raise ValueError("Select best threshold must be between 0 and 10.")
  return threshold


def run(args: argparse.Namespace) -> int:
  # ---- settings: everything is validated before anything is spent ----
  config_path = Path(args.config)
  raw_cfg = cli.load_raw_config(config_path)
  try:
    base_cfg = load_config(config_path)
    counts = cli.resolve_counts(
      raw_cfg, args, default=0, max_per_type=_MAX_COUNT_PER_TYPE,
    )
    settings = cli.resolve_settings(
      raw_cfg, args, select_best_threshold=_threshold(raw_cfg, args),
    )
  except ValueError as exc:
    raise SystemExit(f"Invalid settings: {exc}")
  select_best = (
    bool(raw_cfg.get("select_best")) if args.select_best is None else args.select_best
  )

  if args.topic is not None:
    if args.criteria is not None or args.answer:
      raise SystemExit("--criteria and --answer describe a --question, not a --topic.")
    if not args.topic.strip():
      raise SystemExit("A topic is required.")
    req = topic_request(args.topic, counts, settings)
  else:
    req = RunRequest(
      question=args.question,
      resolution_criteria=args.criteria or "",
      answers=list(args.answer or []),
      counts=counts,
      advanced=settings,
    )
  err = validate_request(req)
  if err:
    raise SystemExit(err.replace(
      "Select at least one question to generate (all question counts are zero).",
      "Nothing to generate: pass --binomial N, --multinomial N and/or "
      "--ordinal N (or set them in the config).",
    ))
  cli.require_api_keys([getattr(settings, s).model for s in cli.STAGES])

  verbosity = 0 if args.quiet else 2 if args.verbose else 1
  if verbosity:
    print(f"generate_questions ({config_path})")
    print(cli.plan_row(
      "questions", ", ".join(f"{counts[t]} {t}" for t in cli.QUESTION_TYPES)
    ))
    for line in cli.describe_settings(settings):
      print(line)
    print(cli.plan_row(
      "select best",
      f"{'on' if select_best else 'off'} (threshold {settings.select_best_threshold})",
    ))
    print(flush=True)
  if args.token_report:
    absent = missing_models(
      list(stage_models_from(apply_advanced(base_cfg, settings)).values()),
      load_prices(),
    )
    if absent:
      print(f"WARNING: no price entry for {absent}; their cost will read $0. "
            f"Add them to config/pricing.json or run: python sync_prices.py")

  # ---- generate ----
  recorder = RunRecorder()
  renderer = TerminalRenderer(verbosity=verbosity)

  def emit(name: str, data: dict) -> None:
    recorder.event(name, data)
    renderer.event(name, data)

  t0 = time.monotonic()
  outcome = run_generation(req, emit, str(config_path))
  questions = outcome.questions
  exported = [q for q in questions if q.selected] if select_best else list(questions)
  interrupted = outcome.cancelled

  # ---- outputs ----
  out_dir = Path(args.output_dir or outcome.cfg.output_dir)
  out_dir.mkdir(parents=True, exist_ok=True)
  stem = export_stem(outcome.stamp)
  written: list[Path] = []
  if exported:
    entries = [q.result.question for q in exported]
    for suffix, build in ((".csv", questions_csv), (".xlsx", questions_xlsx)):
      path = out_dir / f"{stem}{suffix}"
      path.write_bytes(build(entries))
      written.append(path)

  record = recorder.finish() or {}
  record["config"] = str(config_path)
  record["settings"] = {
    **settings.to_dict(),
    "counts": counts,
    "select_best": select_best,
    "timezone": outcome.cfg.timezone,
  }
  record["requested"] = outcome.requested
  if interrupted:
    record["cancelled"] = True
  for q in record.get("questions") or []:
    q["mean_judge_score"] = mean_score(q.get("judges") or [])
  record["outputs"] = [str(p) for p in written]
  record["log"] = cli.show_path(outcome.log_path)
  record_path = out_dir / f"{stem}.json"
  record_path.write_text(
    json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
  )
  written.append(record_path)

  # ---- summary ----
  took = fmt_duration(time.monotonic() - t0)
  dropped = sum(1 for q in record.get("questions") or [] if q.get("ok") is False)
  counts_text = (
    f"{len(questions)} of {outcome.requested} requested question"
    f"{'s' if outcome.requested != 1 else ''}"
    + (f" ({dropped} dropped by validation)" if dropped else "")
  )
  print()
  if interrupted:
    print(f"Interrupted after {took}: generated {counts_text}.")
  elif outcome.error:
    print(f"Run failed after {took} ({outcome.error}): generated {counts_text}.")
  else:
    print(f"Generated {counts_text} in {took}.")
  for q in questions:
    mean = "n/a" if q.mean_score is None else f"{q.mean_score:.2f}"
    best = "  best" if select_best and q.selected else ""
    print(f"  {q.label:<16}mean judge score {mean}{best}")
  if select_best and questions:
    print(f"Select best is on: the .csv / .xlsx hold the {len(exported)} best of "
          f"{len(questions)} (mean judge score >= {settings.select_best_threshold}, "
          f"or top half of the run); the .json has all of them.")
  for path in written:
    print(f"Wrote {path}")
  print(f"Log: {cli.show_path(outcome.log_path)}")

  if args.token_report and questions:
    cfg = outcome.cfg
    validator_names = list(cfg.validators.keys())
    judge_names = list(cfg.judges.keys())
    stage_models = stage_models_from(cfg)
    prices = load_prices()
    rows = []
    for q in questions:
      # The run's one research call is shared by all its questions; put it
      # on each row the way generate_suite.py's rows carry it (the report
      # counts it once).
      q.result.token_consumption.research += outcome.research_usage
      rows.append(enriched_row(
        1, outcome.seed, q.result, validator_names, judge_names, stage_models, prices,
      ))
    print()
    print(token_report(
      enriched_header(validator_names, judge_names), rows, stage_models, prices,
      title=f"run {outcome.stamp}",
    ))

  if interrupted:
    # Model calls that were in flight when Ctrl-C landed are still running
    # on worker threads; don't make the user wait for them.
    try:
      sys.stdout.flush()
      sys.stderr.flush()
    except OSError:
      pass  # the reader of a pipe went away with the same Ctrl-C
    os._exit(EXIT_INTERRUPTED)
  if outcome.error or not questions:
    return EXIT_FAILED
  return EXIT_OK


def main(argv=None) -> None:
  cli.use_replacing_output()
  sys.exit(run(parse_args(argv)))


if __name__ == "__main__":
  main()
