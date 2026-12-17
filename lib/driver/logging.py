from __future__ import annotations

from datetime import datetime
from pathlib import Path


_LOGS_DIR = Path(__file__).resolve().parents[2] / "logs"


def log_stamp(ts: datetime) -> str:
  """The dMMDDYY_tHHMM stamp that names a run's log and output files."""
  return f"d{ts.strftime('%m%d%y')}_t{ts.strftime('%H%M')}"


def claim_run(ts: datetime) -> tuple[str, Path]:
  """Reserve a run stamp and its log file (logs/qgen_log_<stamp>.txt).

  Stamps are minute-granular, so two generate_questions.py runs started in
  the same minute would otherwise share — and overwrite — one log and one
  set of output files. The log file is created exclusively, which makes the
  claim atomic across processes: the first run gets the plain stamp, later
  ones get <stamp>_2, <stamp>_3, ... Open the returned path with
  Logger(path, append=True)."""
  _LOGS_DIR.mkdir(parents=True, exist_ok=True)
  base = log_stamp(ts)
  n = 1
  while True:
    stamp = base if n == 1 else f"{base}_{n}"
    path = _LOGS_DIR / f"qgen_log_{stamp}.txt"
    try:
      path.open("x", encoding="utf-8").close()
      return stamp, path
    except FileExistsError:
      n += 1


class Logger:
  # Opens with buffering=1 (line-buffered) and additionally flushes after
  # every write, so `tail -f` on the log file reflects progress in real
  # time during long runs.
  def __init__(self, log_path: Path, append: bool = False) -> None:
    self._f = open(log_path, "a" if append else "w", encoding="utf-8", buffering=1)

  def log(self, msg: str = "") -> None:
    self._f.write(msg + "\n")
    self._f.flush()

  def close(self) -> None:
    self._f.close()

  def __enter__(self) -> "Logger":
    return self

  def __exit__(self, exc_type, exc, tb) -> None:
    self.close()
