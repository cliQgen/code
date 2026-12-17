"""Styled XLSX / token-breakout builders for generate_suite.py's output CSV.

The spreadsheet artifacts written beside a run's CSV when it ends: a
`questions` sheet styled for reading — bold frozen header, wrapped cells,
narrow numeric / wide text columns — plus, since the output carries
token/cost columns, a per-question token/cost breakout as a second `tokens`
sheet and a standalone `_tokens.csv`. Also the Qualtrics rating sheet
(`_qualtrics.xlsx`), whose question IDs are stamped with the run they came
from — see qualtrics_rows.

Kept out of lib/batch/__init__.py on purpose: workers import lib.batch,
and only the parent process should pay the openpyxl import.
"""

from __future__ import annotations

import csv
import io
import re
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font

from lib.driver.output import ANSWER_DELIM, CSV_DELIM
from lib.textclean import clean_rows

# Token/cost columns in the enriched output all end in one of these suffixes
# (per-stage *_uncached_input/_cached_input/_reasoning_output/_response_output
# and *_cost, plus the input_/output_/question_/total_ roll-ups). _is_narrow
# keys off the same suffixes, so the two stay in sync.
TOKEN_SUFFIXES = ("_input", "_output", "_tokens", "_cost")

# Identifier columns carried into the token sheet so each token row stays
# traceable to its question; the remaining enriched columns live in the main
# sheet and can be joined back on (seed_number, question).
_TOKEN_ID_COLS = ("seed_number", "seed_question", "question")

# ---- Qualtrics rating export ----------------------------------------------
# Layout of "Question Template for Rating 28July2026.xlsx" (repo root), the
# sheet the rating round is built from. Header text and column widths are
# copied verbatim from that file — including the double spaces in "Progeny
# RC" / "Seed  RC" / 'separate by  "||"', which are in the original and are
# preserved deliberately, since the consumer matches on the header strings.
_QUALTRICS_COLUMNS: tuple[tuple[str, float], ...] = (
  ("Progeny Question ID", 18.83203125),
  ("Progeny Question Stem", 21.83203125),
  ("Progeny  RC", 14.1640625),
  ('Progeny Answer (separate by "||")', 29.0),
  ("Seed Question Stem", 19.0),
  ("Seed  RC", 13.0),
  ('Seed Answer (separate by  "||")', 27.0),
)
QUALTRICS_HEADER = tuple(name for name, _w in _QUALTRICS_COLUMNS)

# The template joins answer options with "||"; batch output uses ANSWER_DELIM.
_QUALTRICS_ANSWER_DELIM = "||"

# Output columns the export reads. A CSV lacking any of them isn't enriched
# batch output and can't be mapped onto the template.
_QUALTRICS_SOURCE_COLS = (
  "question", "resolution_criteria", "answers",
  "seed_question", "seed_resolution_criteria", "seed_answers",
)


# The run stamp generate_suite.py builds as d<mmddyy>_t<hhmm> and embeds in
# its output filenames, e.g. output/suite_d073026_t0716.csv — including the
# _2, _3... it appends when another run already claimed the same minute.
_STAMP_RE = re.compile(r"d\d{6}_t\d{4}(?:_\d+(?=\.|$))?")


def stamp_from_path(path: str | Path) -> str:
  """The run stamp embedded in an output filename, or "" if it has none.
  Lets an offline regeneration recover the same IDs the live download used."""
  match = _STAMP_RE.search(Path(path).name)
  return match.group(0) if match else ""


def _qualtrics_answers(value: str) -> str:
  """Re-join an ANSWER_DELIM-separated answer list with the template's "||"."""
  return _QUALTRICS_ANSWER_DELIM.join(
    a.strip() for a in value.split(ANSWER_DELIM) if a.strip()
  )


def qualtrics_rows(
  header: list[str], rows: list[list[str]], stamp: str = ""
) -> list[list[int | str]]:
  """Map enriched batch output onto the rating template's 7 columns.

  One row per generated question, seed context repeated alongside it.

  "Progeny Question ID" is `<stamp>_c<cluster>_q<n>` — e.g.
  d073026_t0716_c4_q2 — where the stamp is the run's d<mmddyy>_t<hhmm>, the
  cluster is the seed's 1-based index in the input CSV (the `seed_number`
  column), and n is the question's position within that cluster in output
  order. Unique across runs, and every part is recoverable from the ID. The
  stamp is dropped when not supplied, leaving `c<cluster>_q<n>`.

  Raises ValueError if `header` isn't batch output."""
  missing = [c for c in _QUALTRICS_SOURCE_COLS if c not in header]
  if missing:
    raise ValueError(f"not batch output — missing column(s): {', '.join(missing)}")
  idx = {c: i for i, c in enumerate(header)}
  seed_col = idx.get("seed_number")
  per_seed: dict[str, int] = {}
  out: list[list[int | str]] = []
  for i, row in enumerate(rows, 1):
    def val(col: str) -> str:
      j = idx[col]
      return row[j] if j < len(row) else ""
    seed_id = row[seed_col].strip() if seed_col is not None and seed_col < len(row) else ""
    if seed_id:
      per_seed[seed_id] = per_seed.get(seed_id, 0) + 1
      parts = [f"c{seed_id}", f"q{per_seed[seed_id]}"]
    else:
      parts = [f"q{i}"]  # CSV without seed numbers: fall back to row order
    qid: int | str = "_".join([stamp, *parts] if stamp else parts)
    out.append([
      qid,
      val("question"),
      val("resolution_criteria"),
      _qualtrics_answers(val("answers")),
      val("seed_question"),
      val("seed_resolution_criteria"),
      _qualtrics_answers(val("seed_answers")),
    ])
  return out


def qualtrics_xlsx_bytes(
  header: list[str], rows: list[list[str]], stamp: str = ""
) -> bytes:
  """A single-sheet workbook matching the rating template, as bytes.
  `stamp` prefixes the question IDs (see qualtrics_rows)."""
  wb = Workbook()
  ws = wb.active
  ws.title = "Sheet1"  # the template's sheet name
  ws.append(list(QUALTRICS_HEADER))
  for row in qualtrics_rows(header, rows, stamp):
    ws.append(row)
  for cell in ws[1]:
    cell.font = Font(bold=True, size=12)  # matches the template's header style
  ws.freeze_panes = "A2"
  for r_ in ws.iter_rows(min_row=2):
    for cell in r_:
      cell.alignment = Alignment(wrap_text=True, vertical="top")
  for i, (_name, width) in enumerate(_QUALTRICS_COLUMNS, 1):
    ws.column_dimensions[ws.cell(row=1, column=i).column_letter].width = width
  buf = io.BytesIO()
  wb.save(buf)
  return buf.getvalue()


def parse_output_csv(text: str) -> tuple[list[str], list[list[str]]]:
  """(header, rows) parsed from pipe-delimited batch output CSV content.
  ([], []) for empty content. A leading byte-order mark is dropped, and
  every cell is passed through lib.textclean so spreadsheets and downloads
  built from older (uncleaned) CSVs come out clean too."""
  reader = csv.reader(io.StringIO(text.lstrip("\ufeff")), delimiter=CSV_DELIM)
  header = next(reader, None)
  if header is None:
    return [], []
  return header, clean_rows(list(reader))


def read_output_csv(path: str | Path) -> tuple[list[str], list[list[str]]]:
  """(header, rows) of a pipe-delimited batch output CSV on disk."""
  return parse_output_csv(Path(path).read_text(encoding="utf-8-sig"))


def _is_narrow(col: str) -> bool:
  """Numeric / short status columns get a narrow width in the spreadsheet."""
  return (
    col == "seed_number"
    or col == "group"
    or col.endswith("_score")
    or col.endswith(TOKEN_SUFFIXES)
    or (col.startswith("val_") and not col.endswith("_explanation"))
  )


def token_columns(header: list[str]) -> list[str]:
  """The token/cost columns in `header`, in header order (empty for the plain
  3-column output, which carries none)."""
  return [c for c in header if c.endswith(TOKEN_SUFFIXES)]


def token_breakout(
  header: list[str],
  rows: list[list[str]],
  groups: list[str] | None = None,
) -> tuple[list[str], list[list[str]]]:
  """Per-question token/cost breakout as (token_header, token_rows), or
  ([], []) when `header` carries no token/cost columns.

  `groups` (parallel to `rows`) prepends a `group` tag column, for callers
  merging rows from several labeled CSVs; generate_suite.py omits it."""
  cols = token_columns(header)
  if not cols:
    return [], []
  id_cols = [c for c in _TOKEN_ID_COLS if c in header]
  selected = id_cols + cols
  pos = {c: header.index(c) for c in selected}
  if groups is None:
    return list(selected), [[row[pos[c]] for c in selected] for row in rows]
  return (
    ["group"] + selected,
    [[g] + [row[pos[c]] for c in selected] for g, row in zip(groups, rows)],
  )


def add_sheet(ws, header: list[str], rows: list[list[str]], freeze_col: int) -> None:
  """Append header + rows to a worksheet with the shared styling: bold frozen
  header, wrapped cells, narrow numeric / wide text columns. `freeze_col` is
  the 1-based column where horizontal scrolling begins (everything to its left
  stays pinned)."""
  ws.append(header)
  for row in rows:
    ws.append(row)
  for cell in ws[1]:
    cell.font = Font(bold=True)
  ws.freeze_panes = ws.cell(row=1, column=freeze_col).column_letter + "2"
  for r_ in ws.iter_rows(min_row=2):
    for cell in r_:
      cell.alignment = Alignment(wrap_text=True, vertical="top")
  for idx, col in enumerate(header, 1):
    letter = ws.cell(row=1, column=idx).column_letter
    ws.column_dimensions[letter].width = 10 if _is_narrow(col) else 50


def build_workbook(
  header: list[str],
  rows: list[list[str]],
  groups: list[str] | None = None,
) -> Workbook:
  """The combined workbook: a `questions` sheet, plus a `tokens` sheet when
  the header carries token/cost columns (see token_breakout)."""
  wb = Workbook()
  ws = wb.active
  ws.title = "questions"
  # Freeze the header; also freeze the seed columns (seed_number, seed_question,
  # seed_resolution_criteria, seed_answers) if this is enriched output, so the
  # seed context stays pinned while scrolling through the generated question,
  # validator, judge, and token columns. Land the scroll start on `question`
  # (computed from the header so it tracks any change to the seed column set).
  freeze_col = (header.index("question") + 1) if "seed_number" in header else 1
  add_sheet(ws, header, rows, freeze_col=freeze_col)
  token_header, token_rows = token_breakout(header, rows, groups)
  if token_header:
    # Freeze the group + identifier columns so the token splits scroll past
    # them (+1 to land the scroll start on the first token column).
    id_count = sum(1 for c in token_header if not c.endswith(TOKEN_SUFFIXES))
    add_sheet(wb.create_sheet("tokens"), token_header, token_rows, freeze_col=id_count + 1)
  return wb


def export_xlsx_bundle(csv_path: str | Path) -> list[Path]:
  """Write `<stem>.xlsx`, `<stem>_qualtrics.xlsx` (the rating sheet), and
  `<stem>_tokens.csv` when the output is enriched, alongside an existing
  batch output CSV. Returns the paths written; a header-only CSV (no
  committed questions) writes nothing."""
  csv_path = Path(csv_path)
  header, rows = read_output_csv(csv_path)
  if not rows:
    return []
  written: list[Path] = []
  token_header, token_rows = token_breakout(header, rows)
  if token_header:
    tokens_path = csv_path.with_name(csv_path.stem + "_tokens.csv")
    with open(tokens_path, "w", newline="", encoding="utf-8") as fh:
      w = csv.writer(fh, delimiter=CSV_DELIM)
      w.writerow(token_header)
      w.writerows(token_rows)
    written.append(tokens_path)
  # The rating sheet, IDs stamped from this CSV's own filename.
  qualtrics_path = csv_path.with_name(csv_path.stem + "_qualtrics.xlsx")
  qualtrics_path.write_bytes(
    qualtrics_xlsx_bytes(header, rows, stamp_from_path(csv_path))
  )
  written.append(qualtrics_path)
  xlsx_path = csv_path.with_suffix(".xlsx")
  build_workbook(header, rows).save(xlsx_path)
  written.append(xlsx_path)
  return written
