"""Token-consumption tracking for the generation pipeline.

`TokenUsage` is a small mutable accumulator for one stage's input/output
token counts; provider code records into it after each API call via the
`record_*` helpers (one per provider, since each SDK exposes usage
differently). `TokenConsumption` bundles one `TokenUsage` per pipeline stage
(research, qgen, validation, repair, judging) so the driver can report, per
question, how many tokens each stage consumed.

Usage is threaded through the pipeline as an *optional* accumulator: every
stage takes `usage: TokenUsage | None = None` and records into it only when
provided. Callers that don't care pass nothing and are unaffected.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


def _detail(obj: Any, name: str) -> int:
  """Read a sub-count off a usage *_details object or dict (0 if absent)."""
  if obj is None:
    return 0
  if isinstance(obj, dict):
    return int(obj.get(name, 0) or 0)
  return int(getattr(obj, name, 0) or 0)


@dataclass
class TokenUsage:
  """Accumulated token counts for one stage (may span many calls).

  `cached_input_tokens` is the subset of `input_tokens` served from OpenAI's
  prompt cache (billed at a discount). `reasoning_tokens` is the subset of
  `output_tokens` spent on reasoning (billed at the normal output rate). Both
  are diagnostic breakdowns — they are NOT additional tokens on top of
  input/output. Claude and Gemini leave them at 0; the open provider fills
  them in when its host reports them (OpenRouter does).
  """

  input_tokens: int = 0
  output_tokens: int = 0
  cached_input_tokens: int = 0
  reasoning_tokens: int = 0

  @property
  def total(self) -> int:
    return self.input_tokens + self.output_tokens

  @property
  def uncached_input_tokens(self) -> int:
    return max(0, self.input_tokens - self.cached_input_tokens)

  @property
  def response_output_tokens(self) -> int:
    """Output tokens that are NOT reasoning (the visible response)."""
    return max(0, self.output_tokens - self.reasoning_tokens)

  def add(self, input_tokens: int | None, output_tokens: int | None) -> None:
    self.input_tokens += int(input_tokens or 0)
    self.output_tokens += int(output_tokens or 0)

  def __iadd__(self, other: "TokenUsage") -> "TokenUsage":
    self.input_tokens += other.input_tokens
    self.output_tokens += other.output_tokens
    self.cached_input_tokens += other.cached_input_tokens
    self.reasoning_tokens += other.reasoning_tokens
    return self

  # --- provider-specific recorders (no-op if the SDK omitted usage) ---

  def record_openai(self, response: Any) -> None:
    """OpenAI Responses API: input_tokens + cached subset, output_tokens +
    reasoning subset."""
    u = getattr(response, "usage", None)
    if u is None:
      return
    self.add(getattr(u, "input_tokens", 0), getattr(u, "output_tokens", 0))
    self.cached_input_tokens += _detail(
      getattr(u, "input_tokens_details", None), "cached_tokens"
    )
    self.reasoning_tokens += _detail(
      getattr(u, "output_tokens_details", None), "reasoning_tokens"
    )

  def record_openai_chat(self, response: Any) -> None:
    """OpenAI-compatible Chat Completions (the open provider: OpenRouter,
    vLLM, ...): prompt_tokens + cached subset, completion_tokens + reasoning
    subset. Hosts that omit the *_details objects just leave those at 0."""
    u = getattr(response, "usage", None)
    if u is None:
      return
    self.add(getattr(u, "prompt_tokens", 0), getattr(u, "completion_tokens", 0))
    self.cached_input_tokens += _detail(
      getattr(u, "prompt_tokens_details", None), "cached_tokens"
    )
    self.reasoning_tokens += _detail(
      getattr(u, "completion_tokens_details", None), "reasoning_tokens"
    )

  def record_anthropic(self, response: Any) -> None:
    """Anthropic Messages API: response.usage.{input_tokens,output_tokens}."""
    u = getattr(response, "usage", None)
    if u is not None:
      self.add(getattr(u, "input_tokens", 0), getattr(u, "output_tokens", 0))

  def record_gemini(self, response: Any) -> None:
    """Gemini: response.usage_metadata.{prompt_token_count,candidates_token_count}."""
    u = getattr(response, "usage_metadata", None)
    if u is not None:
      self.add(
        getattr(u, "prompt_token_count", 0),
        getattr(u, "candidates_token_count", 0),
      )


@dataclass
class TokenConsumption:
  """Per-question token usage broken out by pipeline stage.

  `research` is computed once per cluster (per seed) and shared across the
  cluster's questions, so the same research figure appears on each question
  in a cluster. `question_total` excludes it; `total` includes it.
  """

  research: TokenUsage = field(default_factory=TokenUsage)
  qgen: TokenUsage = field(default_factory=TokenUsage)
  validation: TokenUsage = field(default_factory=TokenUsage)
  repair: TokenUsage = field(default_factory=TokenUsage)
  judging: TokenUsage = field(default_factory=TokenUsage)

  def _stages(self) -> tuple[TokenUsage, ...]:
    return (self.research, self.qgen, self.validation, self.repair, self.judging)

  @property
  def question_total(self) -> int:
    """Tokens for this specific question (qgen + validation + repair + judging)."""
    return self.qgen.total + self.validation.total + self.repair.total + self.judging.total

  @property
  def total(self) -> int:
    """All tokens including the cluster-shared research."""
    return self.research.total + self.question_total

  @property
  def input_total(self) -> int:
    return sum(s.input_tokens for s in self._stages())

  @property
  def output_total(self) -> int:
    return sum(s.output_tokens for s in self._stages())

  @property
  def cached_input_total(self) -> int:
    return sum(s.cached_input_tokens for s in self._stages())

  @property
  def reasoning_total(self) -> int:
    return sum(s.reasoning_tokens for s in self._stages())
