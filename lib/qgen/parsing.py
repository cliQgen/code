from __future__ import annotations


def extract_section(
  text: str,
  header: str,
  all_headers: set[str] | None = None,
) -> str:
  headers = all_headers or {"Background info:"}
  lines = text.splitlines()

  start_idx = None
  for i, line in enumerate(lines):
    if line.strip() == header:
      start_idx = i + 1
      break

  if start_idx is None:
    raise ValueError(f"Could not find section header: {header}")

  collected: list[str] = []
  for line in lines[start_idx:]:
    if line.strip() in headers:
      break
    collected.append(line)

  return "\n".join(collected).strip()


def parse_background_info(text: str) -> str:
  return extract_section(
    text=text,
    header="Background info:",
    all_headers={"Background info:"},
  )