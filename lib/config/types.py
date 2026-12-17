from __future__ import annotations

from dataclasses import dataclass

from lib.qgen.models import Model
from lib.validator.types import ValidatorSpec


@dataclass(frozen=True)
class AppConfig:
  # CSV of seed forecasting questions for generate_suite.py (read via
  # lib.batch.seeds.load_seeds; see the README for the format). Empty when
  # the config doesn't name one — generate_questions.py takes its seed from
  # the command line instead.
  question_file: str

  # Directory where the generated-question CSV is written.
  output_dir: str

  # Time zone that generated questions must express all dates, times, and
  # day boundaries in. Threaded into every qgen/repair prompt as the
  # `{timezone}` placeholder; a human-readable label (e.g. "PDT"), not a
  # tz-database key.
  timezone: str

  research_model: Model
  qgen_model: Model
  validator_model: Model
  judge_model: Model
  num_repair_attempts: int
  # Each validator is either a bare prompt-path string or a
  # {prompt, websearch_allowed} object; load_config normalizes both into a
  # ValidatorSpec. Judges remain plain name -> prompt-path strings.
  validators: dict[str, ValidatorSpec]
  judges: dict[str, str]
