from __future__ import annotations

from .types import ValidatorResult


def format_validation_results(
  validation_results: dict[str, ValidatorResult],
) -> str:
  lines: list[str] = ["Validator results:"]

  for validator_name, result in validation_results.items():
    status = "pass" if result.success else "fail"
    lines.append(f"\n[{validator_name}] {status}")
    lines.append(result.explanation)

  return "\n".join(lines)


def print_validation_results(
  validation_results: dict[str, ValidatorResult],
) -> None:
  print("\n\n" + format_validation_results(validation_results))