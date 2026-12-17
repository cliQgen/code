from __future__ import annotations

from .types import RepairResp


def format_repair_results(repair_resp: RepairResp) -> str:
  lines: list[str] = ["Repair results:", ""]
  lines.append(f"Overall plan:\n{repair_resp.overall_plan}")
  lines.append("")
  lines.append("Per-check plan:")
  for check_name, plan in repair_resp.per_check_plan.items():
    lines.append(f"\n[{check_name}]")
    lines.append(plan)
  lines.append("")
  lines.append("Repaired question:")
  lines.append(str(repair_resp.question))
  return "\n".join(lines)


def print_repair_results(repair_resp: RepairResp) -> None:
  print("\n\n" + format_repair_results(repair_resp))
