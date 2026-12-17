from __future__ import annotations

from pathlib import Path

from lib.qgen.types import ForecastQuestion


def _repo_root() -> Path:
  return Path(__file__).resolve().parents[2]


def load_judge_prompt(prompt_path: str) -> str:
  path = _repo_root() / prompt_path
  return path.read_text(encoding="utf-8")


def construct_judge_prompts(
  question: ForecastQuestion,
  judges: dict[str, str],
  seed_question: str,
  cluster: list[ForecastQuestion],
) -> dict[str, str]:
  # We pre-compute every placeholder up front and substitute them all into
  # each template in a single str.format() call. Templates that don't
  # reference a placeholder simply ignore the extra keyword — so
  # single-question judges (clear_and_simple, neutrality, ...) work
  # unchanged even though only `incrementally_insightful` uses
  # `{prior_questions}` (the seed plus the rest of the cluster).
  prior_questions = _format_seed_plus_cluster(seed_question, cluster)

  # The judge prompts embed a literal JSON example in their "Output Format"
  # section; those braces are escaped as `{{` / `}}` in the .txt files so
  # str.format() emits literal `{` / `}` and only fills the named
  # placeholders below. Formatting all placeholders in one pass (rather
  # than chained .replace()s) also prevents a substituted value that
  # happens to contain a brace or a `{placeholder}`-like substring from
  # corrupting a later substitution.
  prompts: dict[str, str] = {}
  for judge_name, prompt_path in judges.items():
    template = load_judge_prompt(prompt_path)
    prompts[judge_name] = template.format(
      criteria_name=judge_name,
      question=str(question),
      base_question=seed_question,
      prior_questions=prior_questions,
    )
  return prompts


def _format_seed_plus_cluster(
  seed_question: str,
  cluster: list[ForecastQuestion],
) -> str:
  # Used by the incrementally_insightful judge. Renders the seed first
  # (item 1), then the prior cluster questions (items 2, 3, ...). Always
  # includes the seed so the first question in each cluster has something
  # to compare to.
  parts: list[str] = []
  if seed_question.strip():
    parts.append(f"--- Question 1 (seed) ---\n{seed_question}")
  start = 2 if seed_question.strip() else 1
  for i, q in enumerate(cluster, start):
    parts.append(f"--- Question {i} ---\n{q}")
  if not parts:
    return "(No prior questions.)"
  return "\n\n".join(parts)
