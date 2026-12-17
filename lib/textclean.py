"""Text cleaning for exported CSVs: undo mojibake, flatten fancy punctuation.

A Python port of the R `clean_text` used downstream:
  1. repair text that was already garbled by a wrong-code-page round trip
     (UTF-8 bytes read as cp1252 -> "â€™", or as Mac Roman -> "‚Äô");
  2. replace Unicode punctuation with ASCII: curly quotes -> ' and ",
     en/em dashes -> -, non-breaking space -> space (plus ellipsis, soft
     hyphen, minus sign, bullet, which the R version left alone);
  3. optionally transliterate whatever non-ASCII remains (the R script has
     this step commented out, so it is opt-in here too): e.g. "é" -> "e",
     "€" -> "EUR"; anything with no sensible ASCII form is dropped.

The pipeline's own output is clean UTF-8 — step 1 is a no-op on it and
exists for parity with the R cleaner. The rendering problem people hit is
Excel on Windows opening a UTF-8 CSV without a byte-order mark as the
legacy code page; writing exports with encoding="utf-8-sig" fixes that
independently of any cleaning.
"""

from __future__ import annotations

import unicodedata

# Step 1 fallback table (the R script's fixed patterns). The generic
# re-decode below usually catches these first.
_MOJIBAKE = {
  "‚Äô": "'", "â€™": "'", "‚Äò": "'", "â€˜": "'",
  "‚Äú": '"', "â€œ": '"', "‚Äù": '"', "â€�": '"', "â€\x9d": '"',
  "‚Äì": "-", "â€“": "-", "‚Äî": "-", "â€”": "-",
}
_MOJIBAKE_MARKERS = ("Ã", "â€", "Â", "‚Ä")

# Step 2: Unicode punctuation -> ASCII.
_PUNCT = {
  "‘": "'", "’": "'", "‚": "'", "‛": "'",   # ‘ ’ ‚ ‛
  "“": '"', "”": '"', "„": '"', "‟": '"',   # “ ” „ ‟
  "‐": "-", "‑": "-", "‒": "-", "–": "-",   # hyphens, en dash
  "—": "-", "―": "-", "−": "-",                  # em dash, horizontal bar, minus
  " ": " ", " ": " ", " ": " ",                  # nbsp, narrow nbsp, thin space
  "…": "...", "•": "-", "­": "",                 # ellipsis, bullet, soft hyphen
}
_PUNCT_TABLE = str.maketrans(_PUNCT)

# Step 3 (opt-in): symbols with a conventional ASCII spelling; everything
# else non-ASCII is NFKD-decomposed and stripped of accents, then dropped.
_SYMBOLS = {
  "€": "EUR", "£": "GBP", "¥": "JPY", "¢": "c", "©": "(c)", "®": "(R)",
  "™": "(TM)", "°": " deg", "×": "x", "÷": "/", "±": "+/-", "≤": "<=",
  "≥": ">=", "≠": "!=", "≈": "~", "→": "->", "←": "<-", "µ": "u",
  "‰": " per mille", "§": "S.", "¼": "1/4", "½": "1/2", "¾": "3/4",
}


def _fix_mojibake(s: str) -> str:
  if not any(m in s for m in _MOJIBAKE_MARKERS):
    return s
  # Generic repair: the text is UTF-8 that was decoded with the wrong code
  # page; re-encode with that page and decode properly. Accept only if it
  # round-trips cleanly and leaves fewer non-ASCII characters.
  before = sum(ord(c) > 127 for c in s)
  for codec in ("cp1252", "mac_roman"):
    try:
      fixed = s.encode(codec).decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
      continue
    if sum(ord(c) > 127 for c in fixed) < before:
      return fixed
  for bad, good in _MOJIBAKE.items():
    s = s.replace(bad, good)
  return s


def _to_ascii(s: str) -> str:
  out: list[str] = []
  for ch in s:
    if ord(ch) < 128:
      out.append(ch)
      continue
    if ch in _SYMBOLS:
      out.append(_SYMBOLS[ch])
      continue
    base = "".join(
      c for c in unicodedata.normalize("NFKD", ch) if not unicodedata.combining(c)
    )
    out.append(base if base.isascii() else "")
  return "".join(out)


def clean_text(value, ascii_only: bool = False):
  """Clean one cell. Non-strings pass through unchanged (as in the R version)."""
  if not isinstance(value, str):
    return value
  s = _fix_mojibake(value)
  s = s.translate(_PUNCT_TABLE)
  if ascii_only:
    s = _to_ascii(s)
  return s


def clean_rows(rows, ascii_only: bool = False):
  """clean_text over every cell of a list of rows (non-strings untouched)."""
  return [[clean_text(c, ascii_only=ascii_only) for c in row] for row in rows]


def clean_report(values, ascii_only: bool = False) -> dict[str, int]:
  """Count, per original character, what cleaning would change across
  `values` — for telling a user what was touched."""
  counts: dict[str, int] = {}
  for v in values:
    if not isinstance(v, str):
      continue
    cleaned = clean_text(v, ascii_only=ascii_only)
    if cleaned == v:
      continue
    for ch in set(v):
      if ch in _PUNCT or (ascii_only and ord(ch) > 127) or ch in "Ãâ‚Â":
        counts[ch] = counts.get(ch, 0) + v.count(ch)
  return dict(sorted(counts.items(), key=lambda kv: -kv[1]))
