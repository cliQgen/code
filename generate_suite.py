"""Generate a suite of forecasting questions from a file of seeds.

Runs every seed in a seed CSV through a pool of worker processes. Each
worker pulls seeds from a shared queue and runs the full pipeline on each
one: background research once, then a cluster of binomial / multinomial /
ordinal questions through generation -> validation/repair -> judging. All
workers' rows land in ONE output CSV, appended a seed at a time, carrying
every validator verdict, judge score, and per-stage token and cost figure.
When the run ends, a styled .xlsx (questions + tokens sheets), a Qualtrics
rating sheet (_qualtrics.xlsx) and a token breakout (_tokens.csv) are
written beside it.

Settings come from the config file (--config, default
config/generate_suite.json) and can be overridden by flags; see the README
for every config key. The resolved plan is printed first and the run only
starts once you confirm it (--yes skips the question, --dry-run stops after
the plan).

Stopping and resuming: the first Ctrl-C lets every worker finish the seed
it is on and then stops; a second Ctrl-C stops immediately. Either way the
seeds already written to the CSV are safe, and --resume <stamp> continues
the run: it re-queues every seed that isn't recorded as done (including
ones that errored) and appends to the same CSV. A run that hits an error no
seed can get past (the account is out of credits, or a provider rejects a
configured model id) stops itself the same way.

Examples:
  python generate_suite.py --dry-run
  python generate_suite.py --workers 3
  python generate_suite.py --seeds data/my_seeds.csv --workers 8 --token-report --yes
  python generate_suite.py --binomial 3 --multinomial 0 --ordinal 1 --qgen-model claude-opus-5
  python generate_suite.py --resume d073026_t0716
  python generate_suite.py --token-report output/suite_d073026_t0716.csv
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import multiprocessing
import os
import signal
import sys
import time
from datetime import datetime
from pathlib import Path
from queue import Empty

from lib import cli
from lib.batch import build_template, enriched_header, load_seeds, stage_models_from
from lib.batch.token_report import token_report
from lib.batch.xlsx import export_xlsx_bundle, read_output_csv
from lib.config import load_config
from lib.config.overrides import apply_advanced
from lib.driver.output import CSV_DELIM
from lib.pricing import load_prices, missing_models
from lib.suite import SuiteState, worker_main

_PROJECT_ROOT = Path(__file__).resolve().parent
_LOGS_DIR = _PROJECT_ROOT / "logs"
_DEFAULT_CONFIG = "config/generate_suite.json"

# Fallbacks when the config omits a field: cluster counts 2/2/2 and 16
# workers (the model-setting fallbacks live in lib/cli.py).
_DEFAULT_COUNT = 2
_DEFAULT_WORKERS = 16
_MAX_WORKERS = 64
# Per-type ceiling for a cluster: generous, while still catching a
# fat-fingered "20".
_MAX_COUNT_PER_TYPE = 9

_MANIFEST_FLUSH_S = 15  # also rewrite the manifest at least this often
_DEAD_GRACE_S = 5  # how long a vanished worker may stay unaccounted before
                   # the liveness sweep declares it dead (lets a clean exit's
                   # final queued events arrive first)
_STALL_WARNING_EVERY_S = 600  # repeat the all-workers-rate-limited warning
                              # at most this often

EXIT_OK = 0
EXIT_INCOMPLETE = 1  # stopped early, or finished with failed seeds
EXIT_INTERRUPTED = 130


def _stamp(ts: datetime) -> str:
  return f"d{ts.strftime('%m%d%y')}_t{ts.strftime('%H%M')}"


def _manifest_path(stamp: str) -> Path:
  return _LOGS_DIR / f"suite_manifest_{stamp}.json"


def _find_manifest(ref: str) -> Path:
  """The manifest a --resume value names: a path to one, or a run stamp."""
  if ref.endswith(".json"):
    path = Path(ref)
  else:
    path = _manifest_path(ref)
  if not path.exists():
    raise SystemExit(f"No manifest at {path}; nothing to resume.")
  return path


def _prior_settings(prior: dict, manifest_path: Path) -> tuple[dict | None, str | None]:
  """The model settings and prompt timezone the run being resumed was
  started with: recorded in the manifest itself, or — for a manifest that
  keeps them in a sibling *_overrides_* file instead — read from there."""
  settings = prior.get("settings")
  timezone = prior.get("timezone")
  if settings is None:
    sibling = manifest_path.with_name(
      manifest_path.name.replace("_manifest_", "_overrides_")
    )
    try:
      raw = json.loads(sibling.read_text(encoding="utf-8"))
    except (OSError, ValueError):
      raw = None
    if isinstance(raw, dict):
      settings = raw
      timezone = timezone or raw.get("timezone")
  if not isinstance(settings, dict):
    settings = None
  if not (isinstance(timezone, str) and timezone.strip()):
    timezone = None
  return settings, timezone.strip() if timezone else None


def _still_running(prior: dict) -> int | None:
  """The pid of the process still working on a run, per its manifest (which
  names its writer while a session is live), or None. Resuming a run that is
  still going would generate — and pay for — its unfinished seeds twice."""
  pid = prior.get("pid")
  if not isinstance(pid, int) or pid == os.getpid() or os.name != "posix":
    return None
  try:
    os.kill(pid, 0)  # signal 0: existence check only
  except ProcessLookupError:
    return None
  except PermissionError:
    return pid  # exists, but belongs to another user
  return pid


def _parse_n_workers(raw: object) -> int:
  try:
    n = int(raw)  # type: ignore[arg-type]
  except (TypeError, ValueError) as exc:
    raise ValueError("The number of workers must be a whole number.") from exc
  if not 1 <= n <= _MAX_WORKERS:
    raise ValueError(f"The number of workers must be between 1 and {_MAX_WORKERS}.")
  return n


def _write_json(path: Path, data: dict) -> None:
  tmp = path.with_suffix(".json.tmp")
  tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
  tmp.replace(path)  # atomic, so a reader never sees a half-written file


def _append_rows(path: Path, rows: list[list]) -> None:
  with open(path, "a", newline="", encoding="utf-8") as f:
    csv.writer(f, delimiter=CSV_DELIM).writerows(rows)


def _csv_header(path: Path) -> list[str] | None:
  with open(path, encoding="utf-8-sig", newline="") as f:
    return next(csv.reader(f, delimiter=CSV_DELIM), None)


def _clock() -> str:
  return datetime.now().strftime("%H:%M:%S")


def parse_args(argv=None) -> argparse.Namespace:
  parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
  )
  parser.add_argument(
    "--config", default=None, metavar="PATH",
    help=f"config JSON (default {_DEFAULT_CONFIG}; with --resume, the config "
         "the run was started with)",
  )
  parser.add_argument(
    "--seeds", default=None, metavar="CSV",
    help="seed CSV, pipe-delimited question|resolution_criteria|answers "
         "(overrides the config's question_file)",
  )
  parser.add_argument(
    "--workers", type=int, default=None, metavar="N",
    help=f"worker pool size, 1-{_MAX_WORKERS} (config n_workers; default "
         f"{_DEFAULT_WORKERS})",
  )
  parser.add_argument(
    "--timezone", default=None, metavar="LABEL",
    help="time zone generated questions state their dates in, e.g. PDT "
         "(overrides the config's timezone)",
  )
  parser.add_argument(
    "--output-dir", default=None, metavar="DIR",
    help="where the output CSV goes (overrides the config's output_dir; "
         "ignored with --resume, which appends to the run's existing CSV)",
  )
  parser.add_argument(
    "--resume", default=None, metavar="STAMP",
    help="continue an earlier run: its stamp (e.g. d073026_t0716) or the "
         "path to its manifest JSON",
  )
  parser.add_argument(
    "--dry-run", action="store_true",
    help="validate the settings, print what would run, and exit",
  )
  parser.add_argument(
    "-y", "--yes", action="store_true",
    help="start without asking for confirmation (needed when not run from "
         "a terminal)",
  )
  parser.add_argument(
    "--token-report", nargs="?", const=True, default=None, metavar="CSV",
    help="print a per-stage token/cost report when the run ends. Given the "
         "path of an existing output CSV, print the report for it and exit "
         "without generating anything",
  )
  parser.add_argument(
    "-q", "--quiet", action="store_true",
    help="don't print a line per finished seed",
  )
  cli.add_count_arguments(parser, _MAX_COUNT_PER_TYPE)
  cli.add_stage_arguments(parser)
  return parser.parse_args(argv)


def _print_token_report(csv_path: Path, stage_models: dict, prices: dict) -> None:
  header, rows = read_output_csv(csv_path)
  print()
  print(token_report(header, rows, stage_models, prices, title=csv_path.name))


def run(args: argparse.Namespace) -> int:
  # ---- which run: a fresh one, or the continuation of an earlier one ----
  prior: dict | None = None
  manifest_path: Path | None = None
  if args.resume:
    manifest_path = _find_manifest(str(args.resume))
    prior = json.loads(manifest_path.read_text(encoding="utf-8"))
  config_path = Path(
    args.config or (prior or {}).get("config_path") or _DEFAULT_CONFIG
  )
  raw_cfg = cli.load_raw_config(config_path)
  if prior is None and raw_cfg.get("resume"):
    # A config may name the run to continue, like --resume.
    manifest_path = _find_manifest(str(raw_cfg["resume"]))
    prior = json.loads(manifest_path.read_text(encoding="utf-8"))
  try:
    base_cfg = load_config(config_path)
  except ValueError as exc:
    raise SystemExit(f"Invalid config {config_path}: {exc}")

  # ---- settings: fallbacks < config < the resumed run's own < flags ----
  prior_settings, prior_tz = (
    _prior_settings(prior, manifest_path) if prior is not None else (None, None)
  )
  try:
    settings = cli.resolve_settings(raw_cfg, args, prior=prior_settings)
    if prior is not None:
      # A resumed run keeps its original composition: its earlier seeds were
      # generated with it, and the run's totals are counted against it.
      counts = {t: int(prior["counts"].get(t, 0)) for t in cli.QUESTION_TYPES}
      asked = {
        t: getattr(args, t) for t in cli.QUESTION_TYPES if getattr(args, t) is not None
      }
      if any(counts[t] != v for t, v in asked.items()):
        raise ValueError(
          "the questions per seed are fixed once a run has started; this run "
          f"uses {counts}. Drop {', '.join(cli.count_flags_given(args))}."
        )
    else:
      counts = cli.resolve_counts(
        raw_cfg, args, default=_DEFAULT_COUNT, max_per_type=_MAX_COUNT_PER_TYPE,
      )
      if sum(counts.values()) < 1:
        raise ValueError("at least one question per seed is needed.")
    workers_raw = args.workers
    if workers_raw is None and prior is not None:
      workers_raw = prior.get("n_workers")
    if workers_raw is None:
      workers_raw = raw_cfg.get("n_workers")
    n_workers = _parse_n_workers(_DEFAULT_WORKERS if workers_raw is None else workers_raw)
    timezone = (args.timezone or prior_tz or base_cfg.timezone).strip()
    if not timezone:
      raise ValueError("the timezone must be a non-empty label (e.g. PDT).")
  except ValueError as exc:
    raise SystemExit(f"Invalid settings: {exc}")

  cfg = dataclasses.replace(apply_advanced(base_cfg, settings), timezone=timezone)
  validator_names = list(cfg.validators.keys())
  judge_names = list(cfg.judges.keys())
  prices = load_prices()
  stage_models = stage_models_from(cfg)

  # ---- report-only mode: an existing CSV, nothing generated ----
  if isinstance(args.token_report, str):
    report_csv = Path(args.token_report)
    if not report_csv.exists():
      raise SystemExit(f"No output CSV at {report_csv}.")
    _print_token_report(report_csv, stage_models, prices)
    return EXIT_OK

  # ---- seeds ----
  question_file = args.seeds or (prior or {}).get("question_file") or cfg.question_file
  if not question_file:
    raise SystemExit(
      f"No seed file: set question_file in {config_path} or pass --seeds."
    )
  try:
    seeds = load_seeds(question_file)
  except (OSError, ValueError) as exc:
    raise SystemExit(f"Cannot read the seed file {question_file}: {exc}")
  if not seeds:
    raise SystemExit(f"The seed file {question_file} has no seeds.")
  if prior is not None:
    running = _still_running(prior)
    if running is not None and not args.dry_run:
      raise SystemExit(
        f"Run {prior.get('stamp')} is still in progress (process {running}); "
        f"resuming it now would generate its unfinished seeds twice. Stop "
        f"that process first (Ctrl-C lets it finish the seeds in flight)."
      )
    # Seed numbers key the manifest and the CSV, so the seed file must not
    # have changed shape under a resumed run.
    if prior.get("question_file") != question_file or prior.get("seeds_total") != len(seeds):
      raise SystemExit(
        f"The run being resumed was built from {prior.get('question_file')} "
        f"({prior.get('seeds_total')} seeds) but this would use "
        f"{question_file} ({len(seeds)} seeds). Refusing to resume."
      )

  # ---- run identity and files ----
  ts = datetime.now()
  session_stamp = _stamp(ts)
  if prior is not None:
    run_stamp = prior["stamp"]
    output_csv = Path(prior["output_csv"])
  else:
    out_dir = Path(args.output_dir or cfg.output_dir)
    # Stamps are minute-granular: never share files with a run that claimed
    # the same minute.
    run_stamp, n = session_stamp, 1
    while (
      _manifest_path(run_stamp).exists()
      or (out_dir / f"suite_{run_stamp}.csv").exists()
    ):
      n += 1
      run_stamp = f"{session_stamp}_{n}"
    manifest_path = _manifest_path(run_stamp)
    output_csv = out_dir / f"suite_{run_stamp}.csv"
  assert manifest_path is not None
  # Worker logs are per session (a resume starts fresh ones): never reuse a
  # stamp that another session's logs already carry.
  log_base = run_stamp if prior is None else session_stamp
  log_stamp, n = log_base, 1
  while (_LOGS_DIR / f"suite_log_{log_stamp}_w01.txt").exists():
    n += 1
    log_stamp = f"{log_base}_{n}"

  header = enriched_header(validator_names, judge_names)
  if output_csv.exists():
    existing = _csv_header(output_csv)
    if existing is not None and existing != header:
      raise SystemExit(
        f"{output_csv} was written with a different set of validators / "
        f"judges than {config_path} now configures, so new rows would not "
        f"line up with its columns. Resume with the run's original config."
      )
  elif prior is not None and any(
    v.get("status") == "done" for v in prior.get("seeds", {}).values()
  ):
    raise SystemExit(
      f"The run's output CSV {output_csv} is missing, but its manifest "
      f"records finished seeds. Restore the CSV before resuming."
    )

  # Everything not recorded as done gets (re-)queued — errored seeds
  # included, so resuming after an outage retries its casualties.
  done = {
    int(k) for k, v in (prior or {}).get("seeds", {}).items()
    if v.get("status") == "done"
  }
  pending_idx = [i for i in range(len(seeds)) if (i + 1) not in done]
  template = build_template(counts)
  n_fork = min(n_workers, len(pending_idx))

  # ---- the plan ----
  composition = ", ".join(f"{counts[t]} {t}" for t in cli.QUESTION_TYPES)
  print(f"Suite run {run_stamp}" + (" (resumed)" if prior is not None else ""))
  print(cli.plan_row("config", config_path))
  print(cli.plan_row(
    "seeds", f"{question_file} ({len(seeds)} seeds, {len(pending_idx)} to run)"
  ))
  print(cli.plan_row(
    "questions per seed",
    f"{composition} (up to {len(pending_idx) * len(template)} this session)",
  ))
  print(cli.plan_row("workers", n_workers))
  print(cli.plan_row("timezone", timezone))
  for line in cli.describe_settings(settings):
    print(line)
  print(cli.plan_row("output", output_csv))
  print(cli.plan_row("manifest", cli.show_path(manifest_path)))
  print(cli.plan_row(
    "worker logs",
    cli.show_path(_LOGS_DIR / f"suite_log_{log_stamp}_wNN.txt"),
  ))
  absent = missing_models(list(stage_models.values()), prices)
  if absent:
    print(f"WARNING: no price entry for {absent}; their spend will read $0. "
          f"Add them to config/pricing.json or run: python sync_prices.py")
  cli.require_api_keys(getattr(settings, s).model for s in cli.STAGES)
  if args.dry_run:
    print("Dry run: nothing was started.")
    return EXIT_OK
  # A suite is a long, paid run: like a Start button, nothing begins until
  # the plan above has been looked at.
  if pending_idx and not args.yes:
    if not sys.stdin.isatty():
      raise SystemExit(
        "Not started: pass --yes to start a run without the confirmation "
        "question (there is no terminal to ask on)."
      )
    try:
      answer = input("Start this run? [y/N] ").strip().lower()
    except (EOFError, KeyboardInterrupt):
      answer = ""
    if answer not in ("y", "yes"):
      print("Not started.")
      return EXIT_OK

  # ---- output CSV (one file for the whole run, header written once) ----
  if not output_csv.exists():
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
      csv.writer(f, delimiter=CSV_DELIM).writerow(header)
  _LOGS_DIR.mkdir(parents=True, exist_ok=True)

  state = SuiteState(
    stamp=run_stamp,
    topics=[s.question for s in seeds],
    counts=counts,
    n_workers=n_workers,
    output_csv=str(output_csv),
    config_path=str(config_path),
    question_file=question_file,
    prior_manifest=prior,
  )

  def write_manifest(live: bool = True) -> None:
    # The settings ride along so that --resume continues with the models
    # the run was started with, whatever the config says by then. "pid"
    # names this process while the session is live (see _still_running).
    _write_json(manifest_path, {
      **state.to_manifest(),
      "settings": settings.to_dict(),
      "timezone": timezone,
      "pid": os.getpid() if live else None,
    })

  write_manifest()

  # ---- Ctrl-C: first = finish in-flight seeds then stop, second = stop now ----
  # A flag-setting handler (rather than KeyboardInterrupt) so an interrupt
  # can never land in the middle of a CSV append or a manifest write.
  interrupts = {"n": 0}

  def on_sigint(signum, frame) -> None:
    interrupts["n"] += 1

  previous_handler = signal.signal(signal.SIGINT, on_sigint)

  # ---- worker pool ----
  # fork where the platform has it: cheap, and workers reload everything
  # they use anyway.
  method = "fork" if "fork" in multiprocessing.get_all_start_methods() else "spawn"
  ctx = multiprocessing.get_context(method)
  task_q = ctx.Queue()
  event_q = ctx.Queue()
  stop_evt = ctx.Event()  # set = take no more seeds
  procs: dict[int, multiprocessing.Process] = {}
  for wid in range(1, n_fork + 1):
    p = ctx.Process(
      target=worker_main,
      args=(wid, str(config_path), seeds, counts, settings.to_dict(), timezone,
            task_q, event_q, stop_evt,
            _LOGS_DIR / f"suite_log_{log_stamp}_w{wid:02d}.txt"),
      daemon=True,  # a dying parent must not leave orphan workers spending money
      name=f"suite-w{wid:02d}",
    )
    p.start()
    procs[wid] = p
  for i in pending_idx:
    task_q.put(i)
  for _ in range(n_fork):
    task_q.put(None)  # one shutdown sentinel per worker
  if n_fork:
    print(f"{_clock()} {n_fork} worker{'s' if n_fork != 1 else ''} started; "
          f"Ctrl-C once to stop after the seeds in flight, twice to stop now.",
          flush=True)
  else:
    print("Every seed of this run is already finished; nothing to generate.")

  # ---- event loop: fold worker events until every worker is accounted for ----
  # One set, not separate finished/dead sets: a worker whose final events
  # race its process exit could otherwise be counted twice (dead by the
  # liveness sweep, then finished by its late-arriving event), ending the
  # loop with another worker unaccounted and its events undrained.
  accounted: set[int] = set()
  dead_since: dict[int, float] = {}  # wid -> when the sweep first saw it gone
  last_manifest = time.time()
  stop_reason: str | None = None  # "interrupt" | "billing" | "config"
  hard_stop = False
  last_stall_warning = 0.0

  def progress(msg: str) -> None:
    if not args.quiet:
      print(f"{_clock()} {msg}", flush=True)

  def fold(ev: dict) -> None:
    nonlocal last_manifest
    state.apply(ev)
    name = ev.get("event")
    seed = ev.get("seed")
    if name == "seed_done":
      _append_rows(output_csv, ev["rows"])
    if name in ("seed_done", "seed_error"):
      write_manifest()
      last_manifest = time.time()
      snap = state.stats()
      tag = f"[{snap['terminal']}/{snap['topics_total']}]"
      if name == "seed_done":
        dropped = int(ev.get("questions_failed", 0))
        progress(
          f"{tag} seed {seed} done: {ev.get('questions_ok', 0)}/{len(template)} "
          f"questions" + (f" ({dropped} dropped)" if dropped else "")
          + f", ${float(ev.get('cost', 0.0)):.2f} (run total ${snap['spend']:.2f})"
        )
      else:
        progress(f"{tag} seed {seed} FAILED: {str(ev.get('msg', ''))[:300]}")
    elif name == "stalled":
      progress(
        f"seed {seed} is rate-limited; backing off {ev.get('wait_s')}s "
        f"(attempt {ev.get('attempt')})"
      )
    elif name in ("worker_finished", "worker_crashed"):
      accounted.add(ev["worker"])
      if name == "worker_crashed":
        progress(f"worker {ev['worker']} crashed: {str(ev.get('msg', ''))[:300]}")

  def request_stop(reason: str) -> None:
    nonlocal stop_reason
    if stop_reason is None:
      stop_reason = reason
      stop_evt.set()

  while len(accounted) < n_fork:
    try:
      ev = event_q.get(timeout=1.0)
    except Empty:
      ev = None
    if ev is not None:
      fold(ev)

    if interrupts["n"] >= 2:
      hard_stop = True
      break
    if interrupts["n"] == 1 and stop_reason != "interrupt":
      # An interrupt outranks an earlier automatic stop as the reported
      # reason (the exit status follows it).
      stop_reason = None
      request_stop("interrupt")
      print(f"{_clock()} Stopping: workers will finish the seeds they are on, "
            f"then exit. Ctrl-C again to stop now.", flush=True)

    # Liveness sweep: a worker killed hard (OOM, kill -9) never emits
    # worker_crashed; mark it dead and its in-flight seed as an error. The
    # grace period lets a cleanly-exiting worker's final events (already in
    # the queue when the process disappears) arrive and account it first.
    now = time.time()
    for wid, p in procs.items():
      if wid in accounted or p.is_alive():
        continue
      if now - dead_since.setdefault(wid, now) >= _DEAD_GRACE_S:
        lost = state.mark_worker_dead(wid)
        accounted.add(wid)
        write_manifest()
        last_manifest = time.time()
        progress(
          f"worker {wid} died" + (f"; seed {lost} marked failed" if lost else "")
        )

    # One seed failing for lack of credits means every other seed will too,
    # so stop the run on the FIRST such error instead of burning the queue.
    billing = state.take_billing_error()
    if billing is not None and stop_reason is None:
      request_stop("billing")
      print(f"{_clock()} STOPPING: the provider reports no credits / inactive "
            f"billing ({billing[:300]}). No further seeds will be started.",
            flush=True)

    # Same logic for an invalid model id: it applies to every seed.
    config_err = state.take_config_error()
    if config_err is not None and stop_reason is None:
      request_stop("config")
      print(f"{_clock()} STOPPING: a provider rejected a configured model id "
            f"({config_err[:300]}). No further seeds will be started.",
            flush=True)

    # Every active worker rate-limited at once: the provider is down, or the
    # pool is too big for the account's rate limit. Workers keep backing off
    # on their own, so just say so (now and then, not on every retry).
    if state.all_stalled() and now - last_stall_warning >= _STALL_WARNING_EVERY_S:
      last_stall_warning = now
      print(f"{_clock()} WARNING: every active worker is rate-limited (a "
            f"provider outage, or too many workers for the account's rate "
            f"limit). Workers keep retrying with backoff; a seed that runs "
            f"out of retries is marked failed and is retried by --resume. "
            f"Ctrl-C to stop now and resume later.", flush=True)

    if time.time() - last_manifest > _MANIFEST_FLUSH_S:
      write_manifest()
      last_manifest = time.time()

  if hard_stop:
    for p in procs.values():
      if p.is_alive():
        p.terminate()
  else:
    # The loop can end with a final flurry still in flight (a worker's last
    # events race its process exit); drain the queue so the manifest
    # doesn't miss anything.
    while True:
      try:
        fold(event_q.get(timeout=0.5))
      except Empty:
        break
  for p in procs.values():
    p.join(timeout=5)
  # Seeds left on the task queue (a stop, or workers that died) must not
  # keep this process from exiting while their feeder thread waits for a
  # reader.
  task_q.cancel_join_thread()
  signal.signal(signal.SIGINT, previous_handler)
  write_manifest(live=False)

  # ---- summary ----
  snap = state.stats()
  unrun = snap["topics_total"] - snap["terminal"]
  totals = (
    f"{snap['questions']}/{snap['questions_target']} questions, "
    f"{snap['topics_done']}/{snap['topics_total']} seeds "
    f"({snap['errors']} failed), ${snap['spend']:.2f} -> {output_csv}"
  )
  resume_cmd = f"python generate_suite.py --resume {run_stamp}"
  if manifest_path != _manifest_path(run_stamp):
    resume_cmd = f"python generate_suite.py --resume {cli.show_path(manifest_path)}"
  print()
  if hard_stop or (unrun and stop_reason == "interrupt"):
    print(f"Interrupted: {totals}")
    if hard_stop:
      print("Seeds that were in flight will be re-run from scratch on resume.")
    status = EXIT_INTERRUPTED
  elif stop_reason == "billing":
    print(f"Stopped (out of credits): {totals}")
    print("Add credits with the provider, then resume.")
    status = EXIT_INCOMPLETE
  elif stop_reason == "config":
    print(f"Stopped (invalid model id): {totals}")
    print("Fix the model with a --STAGE-model flag (or in the config), then resume.")
    status = EXIT_INCOMPLETE
  elif unrun:
    print(f"Stopped (worker processes died with {unrun} seeds not run): {totals}")
    status = EXIT_INCOMPLETE
  else:
    print(f"Run complete: {totals}")
    status = EXIT_OK if snap["errors"] == 0 else EXIT_INCOMPLETE
  if snap["rate_limit_hits"]:
    print(f"Rate-limit backoffs this session: {snap['rate_limit_hits']}")
  if unrun or snap["errors"]:
    print(f"Run the remaining / failed seeds with: {resume_cmd}")

  # The spreadsheet artifacts for whatever is in the CSV so far: a styled
  # XLSX (questions + tokens sheets), the Qualtrics rating sheet, and the
  # token-breakout CSV. Rewritten by a later --resume.
  for path in export_xlsx_bundle(output_csv):
    print(f"Wrote {path}")
  if args.token_report:
    _print_token_report(output_csv, stage_models, prices)
  return status


def main(argv=None) -> None:
  cli.use_replacing_output()
  sys.exit(run(parse_args(argv)))


if __name__ == "__main__":
  main()
