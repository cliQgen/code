from __future__ import annotations

import csv
import io
from typing import Sequence

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font

from lib.driver.output import ANSWER_DELIM, CSV_DELIM
from lib.qgen import ForecastQuestion
from lib.textclean import clean_rows


# Minimal question-only column layout (a subset of generate_suite.py's
# enriched CSV: same column names, same pipe delimiter and answer joiner).
_HEADER = ["question", "resolution_criteria", "answers"]


def export_stem(stamp: str) -> str:
  """Output filename stem for a run, pairing it with the run's log file
  (logs/qgen_log_<stamp>.txt) by stamp."""
  return f"qgen_{stamp}"


def _rows(questions: Sequence[ForecastQuestion]) -> list[list[str]]:
  # Text-cleaned (lib/textclean.py) like every other export.
  return clean_rows([
    [q.question, q.resolution_criteria, ANSWER_DELIM.join(q.answers)]
    for q in questions
  ])


def questions_csv(questions: Sequence[ForecastQuestion]) -> bytes:
  buf = io.StringIO()
  writer = csv.writer(buf, delimiter=CSV_DELIM)
  writer.writerow(_HEADER)
  writer.writerows(_rows(questions))
  # UTF-8 with BOM: Excel on Windows otherwise reads the file as cp1252.
  return buf.getvalue().encode("utf-8-sig")


def questions_xlsx(questions: Sequence[ForecastQuestion]) -> bytes:
  wb = Workbook()
  ws = wb.active
  ws.title = "questions"
  ws.append(_HEADER)
  for row in _rows(questions):
    ws.append(row)
  # Same styling as lib/batch/xlsx.py's sheets: bold frozen header, wrapped
  # top-aligned cells, wide text columns.
  for cell in ws[1]:
    cell.font = Font(bold=True)
  ws.freeze_panes = "A2"
  for row in ws.iter_rows(min_row=2):
    for cell in row:
      cell.alignment = Alignment(wrap_text=True, vertical="top")
  for idx in range(1, len(_HEADER) + 1):
    letter = ws.cell(row=1, column=idx).column_letter
    ws.column_dimensions[letter].width = 50
  buf = io.BytesIO()
  wb.save(buf)
  return buf.getvalue()
