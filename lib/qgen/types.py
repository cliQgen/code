from __future__ import annotations

from dataclasses import dataclass


# Structured output of the background-research stage.
#
# This object captures the issue-space analysis surrounding the seed
# forecasting question. Its fields map one-to-one onto the eight core
# sections of the background-research prompt
# (prompts/qgen/background_research_tree_model.txt), which asks the model for a
# detailed, Wikipedia-like, source-backed report. The report's purpose is
# to map the surrounding terrain — rules, actors, data sources,
# precedents, live uncertainties, adjacent angles — in enough detail that
# the downstream generator can produce grounded, novel, non-paraphrase
# questions.
#
# It is intended to be provider-agnostic, so any implementation
# (ChatGPT / Claude / Gemini) should be able to map its research results
# into this shape.
#
# Section type convention: the two inherently narrative sections (the
# issue summary and the procedural background) are stored as prose
# strings; the remaining six sections are enumerable and are stored as
# lists of self-contained, information-dense items. Each list item may
# carry its own dates, links, and citations inline.
@dataclass
class BackgroundResearch:
  # Section 1 — Direct issue summary. Concrete prose explaining the seed
  # question's immediate topic: the current status, the expected
  # resolution date/timeline, the main actors and institutions, the key
  # mechanism by which the outcome is determined, and why the issue is
  # forecast-relevant.
  direct_issue_summary: str

  # Section 2 — Rules, procedures, and resolution mechanics. Prose
  # describing the formal or practical process that governs the issue
  # space (election rules, data-release schedules, league/court/regulatory
  # procedures, etc.). This is procedural background a question writer can
  # later turn into clean resolution criteria — not legalistic criteria
  # itself.
  rules_and_procedures: str

  # Section 3 — Key facts and durable background conditions. Stable facts,
  # institutional constraints, historical baselines, normal ranges, and
  # important thresholds/records that structure the issue and are unlikely
  # to change quickly.
  key_facts: str

  # Section 4 — Recent developments. The most relevant recent events
  # (announcements, decisions, data releases, polls, filings, etc.), each
  # ideally carrying its date, a source link, and why it matters.
  recent_developments: str

  # Section 5 — Major uncertainties and live decision points. The main
  # unresolved questions, pending decisions, deadlines, bottlenecks,
  # plausible shocks, and analyst disagreements that could each seed a
  # distinct forecasting question.
  major_uncertainties: str

  # Section 6 — Data, indicators, and tracking sources. Concrete sources a
  # forecaster could track (named time-series, dashboards, polls,
  # standings, markets, registries), ideally with a link, what each
  # measures, the latest value/status, its update cadence, and any
  # caveats.
  data_and_indicators: str

  # Section 7 — Historical precedents and analogies. Prior comparable
  # cases (in the same arena and analogous ones elsewhere): what happened,
  # how often such events occur, how strongly they compare, and source
  # links.
  historical_precedents: str

  # Section 8 — Adjacent issue spaces. Nearby actors, upstream causes,
  # downstream consequences, second-order effects, and alternative
  # indicators — angles interesting to someone who cares about the seed
  # question but that are not mere rewordings of it.
  adjacent_issue_spaces: str

  def __str__(self) -> str:
    def _bullets(items: list[str]) -> str:
      return "\n".join(f"  - {item}" for item in items) if items else "  (none)"

    return (
      f"Direct issue summary:\n{self.direct_issue_summary}\n\n"
      f"Rules, procedures, and resolution mechanics:\n{self.rules_and_procedures}\n\n"
      f"Key facts and durable background conditions:\n{self.key_facts}\n\n"
      f"Recent developments:\n{self.recent_developments}\n\n"
      f"Major uncertainties and live decision points:\n{self.major_uncertainties}\n\n"
      f"Data, indicators, and tracking sources:\n{self.data_and_indicators}\n\n"
      f"Historical precedents and analogies:\n{self.historical_precedents}\n\n"
      f"Adjacent issue spaces:\n{self.adjacent_issue_spaces}"
    )


# The public-facing forecasting question artifact.
#
# A ForecastQuestion is what forecasters and resolvers see, and what
# validators and judges evaluate. It supports both binary and
# multiple-choice questions:
#   - Binary questions have answers == ["YES", "NO"].
#   - Multiple-choice questions have an arbitrary list of answers.
@dataclass(frozen=True)
class ForecastQuestion:
  # The forecasting question text. Should itself include the resolution
  # date and any other anchors needed to make the question well-formed.
  question: str

  # Resolution and adjudication details. In practice this usually opens
  # with a sentence or two of background context that situates the
  # question for the forecaster — what it is about, why it is timely,
  # often with a source link or an "as of launch" baseline value — and
  # then gives the precise resolution procedure and any edge-case
  # handling. It may be terser when the question is already fully clear
  # on its face, and more detailed when extra adjudication guidance is
  # needed.
  resolution_criteria: str

  # The multiple-choice answer set. For binary questions this is
  # ["YES", "NO"]. For multi-choice questions it is the full set of
  # mutually exclusive answers (e.g. ["Less than $1B", "$1B – $5B",
  # "More than $5B"]).
  answers: list[str]

  def __str__(self) -> str:
    resolution_criteria_str = (
      self.resolution_criteria if self.resolution_criteria.strip() else "[none]"
    )
    parts: list[str] = [
      f"Question:\n{self.question}",
      f"Resolution criteria:\n{resolution_criteria_str}",
    ]
    # Render each answer on its own labeled block so prompts can refer
    # to them positionally (Answer 1, Answer 2, ...).
    for i, answer in enumerate(self.answers, start=1):
      parts.append(f"Answer {i}:\n{answer}")
    return "\n\n".join(parts)


# Structured output of the question-generation stage.
#
# This is the semantic content returned by the model after it has seen
# the seed forecasting question plus the background research.
# Like BackgroundResearch, this is provider-agnostic.
@dataclass
class QGenContent:
  # Background information most relevant to the generated question.
  background_info: str

  # A brief explanation of why the generated question is a good adjacent
  # forecasting question.
  reasoning: str

  # The final forecasting question selected by the model.
  # The question text should itself include a clear resolution date.
  question: str

  # Resolution and adjudication details. In practice this usually opens
  # with a sentence or two of background context that situates the
  # question for the forecaster — what it is about, why it is timely,
  # often with a source link or an "as of launch" baseline value — and
  # then gives the precise resolution procedure and any edge-case
  # handling. It may be terser when the question is already fully clear
  # on its face, and more detailed when extra adjudication guidance is
  # needed.
  resolution_criteria: str

  # The multiple-choice answer set. For binomial questions this is
  # ["YES", "NO"]. For multinomial/ordinal questions it is a list of
  # mutually exclusive, exhaustive answers.
  answers: list[str]


# Final application-level response object.
#
# This wraps model-generated semantic content together with metadata that
# the Python application already knows, such as which model was used and
# whether web search was actually invoked.
@dataclass
class QGenResp:
  # Name of the model/provider used to generate the response
  # (e.g. "gpt-5.4").
  model: str

  # Whether the web-search tool was actually used during background
  # research.
  web_search_used: bool

  # Background information relevant to the final generated question.
  background_info: str

  # Brief reasoning for why the generated question was chosen.
  reasoning: str

  # The public-facing forecasting question artifact.
  forecast_question: ForecastQuestion

  # Human-readable pretty-printer used by the pipeline's run logs.
  def __str__(self) -> str:
    web_search_str = "yes" if self.web_search_used else "no"

    return (
      f"Model: {self.model}\n"
      f"Web search used: {web_search_str}\n\n"
      f"Background info:\n{self.background_info}\n\n"
      f"Reasoning:\n{self.reasoning}\n\n"
      f"{self.forecast_question}"
    )
