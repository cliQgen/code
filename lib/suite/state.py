"""Run state for generate_suite.py: worker events in, totals and manifest out.

SuiteState folds the structured events emitted by worker processes (via the
event queue) into what the parent needs: per-seed progress, per-worker
status (for spotting dead workers and provider-wide stalls), and run totals.
It lives in the parent process and is only touched from its event loop.

It also produces the run manifest (`to_manifest`) that makes a stopped run
resumable: which seeds reached a terminal state (done/error), plus the spend
accumulated so far. generate_suite.py --resume feeds a prior manifest back
in via `prior_manifest`, which pre-marks finished seeds and carries the
spend total forward.
"""

from __future__ import annotations

from datetime import datetime

# Worker statuses:
#   idle     waiting for a seed (pre-first-seed or between seeds)
#   running  processing a seed
#   stalled  in rate-limit backoff
#   finished task queue drained (or stop requested), worker exited cleanly
#   dead     process died without finishing (crash / kill)


class SuiteState:
  def __init__(
    self,
    *,
    stamp: str,
    topics: list[str],
    counts: dict[str, int],
    n_workers: int,
    output_csv: str,
    config_path: str,
    question_file: str,
    prior_manifest: dict | None = None,
  ) -> None:
    self._stamp = stamp
    self._counts = dict(counts)
    self._cluster_size = sum(max(0, int(v)) for v in counts.values())
    self._n_workers = n_workers
    self._output_csv = output_csv
    self._config_path = config_path
    self._question_file = question_file

    self._topics = [
      {"name": name, "status": "pending", "qs": 0, "failed": 0}
      for name in topics
    ]
    self._workers = {
      wid: {"status": "idle", "seed": None, "stall_attempt": 0}
      for wid in range(1, n_workers + 1)
    }

    # One-shot latches: set by a seed_error carrying billing=True (out of
    # credits) or config=True (invalid model id), consumed by the parent's
    # event loop when it stops the run.
    self._pending_billing: str | None = None
    self._pending_config: str | None = None
    self._spend = 0.0
    self._rate_limit_hits = 0
    # Terminal per-seed records for the manifest: seed_num -> entry dict.
    self._seed_records: dict[int, dict] = {}

    if prior_manifest:
      self._spend = float(prior_manifest.get("total_spend", 0.0))
      for key, entry in prior_manifest.get("seeds", {}).items():
        seed_num = int(key)
        if not 1 <= seed_num <= len(self._topics):
          continue
        if entry.get("status") == "done":
          # Completed seeds stay completed; errored seeds are re-queued by
          # the caller, so they revert to pending (their record is dropped —
          # this session will produce a fresh terminal record for them).
          self._seed_records[seed_num] = dict(entry)
          topic = self._topics[seed_num - 1]
          topic["status"] = "finished"
          topic["qs"] = int(entry.get("questions_ok", 0))
          topic["failed"] = int(entry.get("questions_failed", 0))

  # ---- event folding ----

  def apply(self, ev: dict) -> None:
    name = ev.get("event")
    worker = self._workers.get(ev.get("worker"))
    topic = None
    seed = ev.get("seed")
    if seed is not None and 1 <= seed <= len(self._topics):
      topic = self._topics[seed - 1]

    if name == "seed_started" and worker is not None:
      worker.update(status="running", seed=seed, stall_attempt=0)
      if topic is not None:
        topic.update(status="running", qs=0, failed=0)
    elif name == "research_done":
      self._spend += float(ev.get("cost", 0.0))
    elif name == "question_done":
      self._spend += float(ev.get("cost", 0.0))
      if topic is not None:
        topic["qs" if ev.get("ok") else "failed"] += 1
    elif name == "stalled":
      self._rate_limit_hits += 1
      if worker is not None:
        worker.update(status="stalled", stall_attempt=int(ev.get("attempt", 1)))
      if topic is not None:
        topic["status"] = "stalled"
    elif name == "seed_retry":
      # The failed attempt's progress is discarded (spend already counted).
      if worker is not None:
        worker["status"] = "running"
      if topic is not None:
        topic.update(status="running", qs=0, failed=0)
    elif name == "seed_done":
      if topic is not None:
        topic.update(
          status="finished",
          qs=int(ev.get("questions_ok", 0)),
          failed=int(ev.get("questions_failed", 0)),
        )
      if seed is not None:
        self._seed_records[seed] = {
          "status": "done",
          "questions_ok": int(ev.get("questions_ok", 0)),
          "questions_failed": int(ev.get("questions_failed", 0)),
          "cost": round(float(ev.get("cost", 0.0)), 6),
        }
      if worker is not None:
        worker.update(status="idle", seed=None, stall_attempt=0)
    elif name == "seed_error":
      self._record_seed_error(seed, topic, str(ev.get("msg", "")))
      if ev.get("billing"):
        self._pending_billing = f"seed {seed}: {ev.get('msg', '')}"
      if ev.get("config"):
        self._pending_config = f"seed {seed}: {ev.get('msg', '')}"
      if worker is not None:
        worker.update(status="idle", seed=None, stall_attempt=0)
    elif name == "worker_finished" and worker is not None:
      worker.update(status="finished", seed=None)
    elif name == "worker_crashed" and worker is not None:
      self._record_seed_error(
        worker["seed"],
        self._topics[worker["seed"] - 1] if worker["seed"] else None,
        f"worker crashed: {ev.get('msg', '')}",
      )
      worker.update(status="dead", seed=None)

  def _record_seed_error(self, seed: int | None, topic: dict | None, msg: str) -> None:
    if topic is not None:
      topic["status"] = "error"
    if seed is not None:
      self._seed_records[seed] = {"status": "error", "msg": msg}

  # ---- parent-driven transitions ----

  def mark_worker_dead(self, worker_id: int) -> int | None:
    """Process found not alive without a clean finish (parent liveness
    check). Returns the seed it was holding, if any."""
    worker = self._workers.get(worker_id)
    if worker is None or worker["status"] in ("finished", "dead"):
      return None
    seed = worker["seed"]
    self._record_seed_error(
      seed, self._topics[seed - 1] if seed else None, "worker process died",
    )
    worker.update(status="dead", seed=None)
    return seed

  def take_billing_error(self) -> str | None:
    """Pop the pending out-of-credits error, if one arrived since the last
    call. Returns None otherwise; polled by the parent's event loop."""
    msg, self._pending_billing = self._pending_billing, None
    return msg

  def take_config_error(self) -> str | None:
    """Pop the pending invalid-model error (same latch semantics as
    take_billing_error)."""
    msg, self._pending_config = self._pending_config, None
    return msg

  def all_stalled(self) -> bool:
    """True when every worker that holds a seed is in rate-limit backoff and
    at least one of them has already failed a retry (attempt >= 2). That
    pattern means the provider is down or the pool is too big for the
    account's rate limit, not a sporadic 429."""
    active = [w for w in self._workers.values() if w["status"] in ("running", "stalled")]
    stalled = [w for w in active if w["status"] == "stalled"]
    return (
      bool(active)
      and len(stalled) == len(active)
      and any(w["stall_attempt"] >= 2 for w in stalled)
    )

  # ---- outputs ----

  def topic(self, seed_num: int) -> dict:
    """A copy of one seed's progress: {name, status, qs, failed}."""
    return dict(self._topics[seed_num - 1])

  def stats(self) -> dict:
    """Run totals. `terminal` counts seeds that are finished or errored."""
    done = sum(1 for t in self._topics if t["status"] == "finished")
    errors = sum(1 for t in self._topics if t["status"] == "error")
    return {
      "topics_done": done,
      "topics_total": len(self._topics),
      "errors": errors,
      "terminal": done + errors,
      "questions": sum(t["qs"] for t in self._topics if t["status"] == "finished"),
      "questions_failed": sum(
        t["failed"] for t in self._topics if t["status"] == "finished"
      ),
      "questions_target": len(self._topics) * self._cluster_size,
      "spend": round(self._spend, 4),
      "rate_limit_hits": self._rate_limit_hits,
    }

  def to_manifest(self) -> dict:
    """Resumable run record, written atomically by generate_suite.py. A seed
    appears under "seeds" only once terminal; --resume re-queues everything
    else (including errors, so an outage's casualties get retried)."""
    return {
      "stamp": self._stamp,
      "updated": datetime.now().isoformat(timespec="seconds"),
      "config_path": self._config_path,
      "question_file": self._question_file,
      "counts": dict(self._counts),
      "cluster_size": self._cluster_size,
      "n_workers": self._n_workers,
      "seeds_total": len(self._topics),
      "output_csv": self._output_csv,
      # "finished" means a resume would have nothing to do. Errors don't
      # count: --resume re-queues them.
      "finished": all(t["status"] == "finished" for t in self._topics),
      "total_spend": round(self._spend, 6),
      "seeds": {str(k): v for k, v in sorted(self._seed_records.items())},
    }
