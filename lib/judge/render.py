from __future__ import annotations

from .types import JudgeResult


def format_judge_results(
  judge_results: dict[str, JudgeResult],
) -> str:
  lines: list[str] = ["Judge results:"]

  for judge_name, result in judge_results.items():
    lines.append(f"\n[{judge_name}] score={result.score}")
    lines.append(result.explanation)

  return "\n".join(lines)


def print_judge_results(
  judge_results: dict[str, JudgeResult],
) -> None:
  print("\n\n" + format_judge_results(judge_results))