"""generate_suite.py worker process: pull seeds off the task queue, run each cluster.

Each worker is a separate OS process (started by generate_suite.py). It
loads its own copy of the config, pulls 0-based seed indices from the shared
task queue until it sees the None sentinel, and reports everything the
parent needs — progress, stalls, enriched CSV rows — as dict events on the
shared event queue. Every event carries this worker's id; process_seed's
events pass through the same `emit` so they gain the id too.

The run's settings (per-stage models, repair budget, prompt timezone,
cluster composition) are resolved once by the parent and handed in, so every
worker and every seed of a session runs with the same ones.

Stopping is cooperative: when the parent sets `stop_evt` (first Ctrl-C, or
an error no seed can get past), a worker finishes the seed it is on and
then exits instead of taking another. Workers ignore SIGINT themselves — a
terminal Ctrl-C reaches the whole process group, and the parent decides
what it means.
"""

from __future__ import annotations

import dataclasses
import signal
from pathlib import Path

from lib.batch import build_template, process_seed, stage_models_from
from lib.config import load_config
from lib.config.overrides import apply_advanced, parse_advanced
from lib.driver.logging import Logger
from lib.pricing import load_prices
from lib.qgen.types import ForecastQuestion


def worker_main(
  worker_id: int,
  config_path: str,
  seeds: list[ForecastQuestion],
  counts: dict[str, int],
  settings: dict,
  timezone: str,
  task_q,
  event_q,
  stop_evt,
  log_path: Path,
) -> None:
  """Run seeds until the queue is drained or the parent asks to stop.

  `seeds` is the parent's loaded seed list (task-queue items index into
  it). `settings` is the run's resolved AdvancedSettings in to_dict() form
  and `timezone` its prompt timezone label; `counts` is the cluster
  composition."""
  signal.signal(signal.SIGINT, signal.SIG_IGN)

  cfg = apply_advanced(load_config(config_path), parse_advanced(settings))
  cfg = dataclasses.replace(cfg, timezone=timezone)
  prices = load_prices()
  validator_names = list(cfg.validators.keys())
  judge_names = list(cfg.judges.keys())
  stage_models = stage_models_from(cfg)
  template = build_template(counts)
  label = f"w{worker_id:02d}"
  logger = Logger(log_path)
  logger.log(f"[{label}] Model settings: {parse_advanced(settings).describe()}")
  logger.log(f"[{label}] Timezone: {timezone}; cluster: {template}")

  def emit(event: str, **data) -> None:
    event_q.put({"event": event, "worker": worker_id, **data})

  current_seed: int | None = None
  try:
    while True:
      idx = task_q.get()
      if idx is None or stop_evt.is_set():
        emit("worker_finished")
        break
      seed = seeds[idx]
      current_seed = idx + 1  # 1-based, matching seed_number in the CSV
      emit("seed_started", seed=current_seed)
      logger.log("")
      logger.log("=" * 34)
      logger.log(f"[{label}] Seed {current_seed}")
      logger.log("=" * 34)
      outcome = process_seed(
        current_seed, seed, template, cfg, logger,
        validator_names, judge_names, stage_models, prices,
        label=label, emit=emit,
      )
      if outcome.error is not None:
        emit(
          "seed_error", seed=current_seed, msg=outcome.error,
          cost=outcome.cost, rate_limit_hits=outcome.rate_limit_hits,
          # Out of credits / invalid model id: not this seed's problem but
          # the whole run's, so the parent stops the run rather than letting
          # the queue drain into it.
          billing=outcome.billing_error,
          config=outcome.config_error,
        )
        if outcome.billing_error or outcome.config_error:
          # Don't race the parent's stop signal into another doomed seed.
          emit("worker_finished")
          break
      else:
        emit(
          "seed_done", seed=current_seed, rows=outcome.rows,
          questions_ok=outcome.questions_ok,
          questions_failed=outcome.questions_failed,
          cost=outcome.cost, rate_limit_hits=outcome.rate_limit_hits,
        )
      current_seed = None
  except Exception as exc:
    # process_seed contains per-seed failures, so reaching here means an
    # infrastructure error (queue gone, ...). Tell the parent which seed
    # died with us, then let the process exit nonzero.
    emit("worker_crashed", seed=current_seed, msg=repr(exc))
    raise
  finally:
    logger.close()
