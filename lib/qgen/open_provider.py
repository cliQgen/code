"""Shared plumbing for the "open" provider: open-weights models (Inkling,
Qwen, Muse/Llama, GLM, ...) served behind an OpenAI-compatible Chat
Completions endpoint. OpenRouter by default; any host speaking the same
protocol (vLLM, Together, Fireworks, Tinker's sampler for a fine-tuned
checkpoint) works by pointing OPENROUTER_BASE_URL at it.

Structured output comes from a *forced function call* rather than
`response_format`: every candidate model supports tools, whereas JSON-schema
enforcement via response_format is missing for some (Inkling on OpenRouter).
Because grammar enforcement isn't guaranteed either way, the returned
arguments are checked against the schema here and the call is retried once
with the error fed back before giving up.

No web-search tool is attached (unlike the OpenAI/Claude/Gemini providers):
a plain Chat Completions host has no server-side search, so the model can
only cite links carried in the prompt's background research. Deliberate
first cut — revisit if the link validator fails noticeably more often.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from typing import Any

from openai import APIStatusError, BadRequestError, NotFoundError, OpenAI

from lib.tokens import TokenUsage

from .model_params import open_kwargs
from .models import Model

DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"

# Attempts per structured call: the first, plus one retry with the failure
# fed back. Each attempt is a paid call, so this stays small.
_MAX_ATTEMPTS = 2

# A 200 whose body carries no choices (or a choice flagged as an error) is a
# provider hiccup, not a model mistake: OpenRouter surfaces some upstream
# failures that way rather than as an HTTP error the SDK would retry. Those
# are re-sent unchanged, with a short backoff, before counting against the
# schema attempts above. Seen on Inkling repair calls 2026-09-08 (cost a
# whole seed under the previous handling).
_TRANSIENT_RETRIES = 3
_TRANSIENT_BACKOFF_S = (2, 5, 10)

# OpenRouter backends to skip, per model, learned from "Upstream error from
# <Backend>" replies. A backend that can't run our request usually can't run
# it next time either: DeepInfra fails to compile its tool grammar for every
# Inkling call with a named tool (2026-09-08), while Together serves the
# same calls fine, so routing is re-rolled without the bad one.
_PROVIDER_IGNORE: dict[str, list[str]] = {}

# Throttling that arrives as something other than a 429: Together answers
# an over-limit Inkling request with a 403 "Forbidden", sometimes with a
# retry_after_seconds in OpenRouter's wrapper and sometimes without (both
# seen 2026-09-08). The SDK only auto-retries 408/409/429/5xx, and the batch
# runner only recognises 429-style errors, so a 403 would cost a whole seed.
# A status error is treated as a throttle when it names a retry-after, or
# when it is a backend's own refusal (OpenRouter's metadata carries the
# backend's name) with a capacity-flavoured status; it is then re-sent
# unchanged after the named wait (capped) or, failing that, this schedule.
_THROTTLE_BACKOFF_S = (15, 30, 60, 60, 120, 120)
# Waits are free and a lost seed is not: Together kept Inkling throttled
# for well over six waits at a time with three slices running (2026-09-08),
# so the budget is generous. Retry-after values beyond the schedule's
# length reuse its last entry.
_THROTTLE_RETRIES = 30
_THROTTLE_MAX_WAIT_S = 120
_THROTTLE_STATUSES = (403, 408, 425, 429, 500, 502, 503, 504, 529)

_UPSTREAM_RE = re.compile(r"Upstream error from ([A-Za-z0-9 _.\-]+?):")

# tool_choice values to try, strongest first. Some backends accept only the
# generic values rather than a named function (Qwen3.8-Max's on OpenRouter,
# 2026-09-08), and OpenRouter then refuses to route at all (404 "No
# endpoints found that support the provided 'tool_choice' value") — before
# any tokens are spent, so stepping down is free. With a single tool
# defined, "required" is as good as naming it; "auto" is the last resort,
# backed by the free-text JSON fallback in _extract_arguments.
_TOOL_CHOICE_LADDER: tuple[str, ...] = ("named", "required", "auto")

# Per-model memo of the ladder rung that worked, so later calls in this
# process skip the refused ones.
_TOOL_CHOICE_RUNG: dict[str, int] = {}


def _tool_choice(rung: str, tool_name: str) -> Any:
  if rung == "named":
    return {"type": "function", "function": {"name": tool_name}}
  return rung


def _is_tool_choice_refusal(exc: Exception) -> bool:
  return "tool_choice" in str(exc)


def get_open_client() -> OpenAI:
  api_key = os.environ.get("OPENROUTER_API_KEY")
  if not api_key:
    raise RuntimeError("Open-weights models need OPENROUTER_API_KEY set.")
  return OpenAI(
    api_key=api_key,
    base_url=os.environ.get("OPENROUTER_BASE_URL") or DEFAULT_BASE_URL,
    max_retries=5,
  )


def _is_openrouter(client: OpenAI) -> bool:
  return "openrouter.ai" in str(client.base_url)


def call_structured(
  client: OpenAI,
  model: Model,
  prompt: str,
  *,
  tool_name: str,
  tool_description: str,
  schema: dict[str, Any],
  usage: TokenUsage | None = None,
) -> dict[str, Any]:
  """Run `prompt` and return the arguments of the forced `tool_name` call,
  conformed to `schema` (required keys present, types right, keys outside
  the schema dropped). Retries once with the failure fed back; raises
  RuntimeError if the model still can't produce a valid call."""
  tools = [
    {
      "type": "function",
      "function": {
        "name": tool_name,
        "description": tool_description,
        "parameters": schema,
      },
    }
  ]
  kwargs = open_kwargs(model)
  on_openrouter = _is_openrouter(client)
  if on_openrouter:
    # Route only to backends that honour every parameter we send (tools,
    # tool_choice, reasoning, ...) instead of silently dropping them; a
    # model with no such backend fails loudly rather than answering in
    # free text. Backends already known to choke on this model are skipped.
    body = dict(kwargs.get("extra_body") or {})
    body["provider"] = {"require_parameters": True}
    if _PROVIDER_IGNORE.get(model.version):
      body["provider"]["ignore"] = list(_PROVIDER_IGNORE[model.version])
    kwargs["extra_body"] = body

  messages: list[dict[str, Any]] = [{"role": "user", "content": prompt}]
  last_error = "no attempt made"
  rung = _TOOL_CHOICE_RUNG.get(model.version, 0)
  attempt = 0
  transient = 0
  throttled = 0
  while attempt < _MAX_ATTEMPTS:
    try:
      response = client.chat.completions.create(
        model=model.version,
        messages=messages,
        tools=tools,
        tool_choice=_tool_choice(_TOOL_CHOICE_LADDER[rung], tool_name),
        **kwargs,
      )
    except (NotFoundError, BadRequestError) as exc:
      if _is_tool_choice_refusal(exc) and rung + 1 < len(_TOOL_CHOICE_LADDER):
        # Refused before any generation: step down the ladder and go again
        # without consuming an attempt.
        rung += 1
        continue
      raise
    except APIStatusError as exc:
      wait = _throttle_wait_s(exc, throttled)
      if wait is None or throttled >= _THROTTLE_RETRIES:
        raise
      print(
        f"[open_provider] {model.version} {tool_name}: throttled "
        f"(HTTP {exc.status_code}); re-sending in {wait}s",
        file=sys.stderr,
      )
      time.sleep(wait)
      throttled += 1
      continue
    _TOOL_CHOICE_RUNG[model.version] = rung
    if usage is not None:
      usage.record_openai_chat(response)

    hiccup = _transient_failure(response)
    if hiccup is not None:
      bad_backend = _UPSTREAM_RE.search(hiccup) if on_openrouter else None
      if bad_backend:
        name = bad_backend.group(1).strip()
        skip = _PROVIDER_IGNORE.setdefault(model.version, [])
        if name not in skip:
          skip.append(name)
        # Fresh dicts rather than in-place edits, so nothing the SDK (or a
        # caller) still holds from the previous request changes under it.
        provider = {**kwargs["extra_body"]["provider"], "ignore": list(skip)}
        kwargs["extra_body"] = {**kwargs["extra_body"], "provider": provider}
      if transient < _TRANSIENT_RETRIES:
        wait = 0 if bad_backend else _TRANSIENT_BACKOFF_S[transient]
        # stderr so it lands in the batch's run_<label>.out without needing
        # the stage logger here; useful for seeing how often a host does this.
        print(
          f"[open_provider] {model.version} {tool_name}: {hiccup}; "
          f"re-sending in {wait}s",
          file=sys.stderr,
        )
        time.sleep(wait)
        transient += 1
        continue
      raise RuntimeError(
        f"{model.version} kept returning an unusable response for {tool_name} "
        f"({_TRANSIENT_RETRIES + 1} tries): {hiccup}"
      )
    attempt += 1

    raw, error = _extract_arguments(response, tool_name)
    if error is None:
      try:
        return conform_to_schema(raw, schema, tool_name)
      except ValueError as exc:
        error = str(exc)
    last_error = error

    # Feed the failure back for the retry. The failed attempt is replayed
    # as plain assistant text (not as a tool call) so we don't also have to
    # satisfy the tool-result message protocol, which varies by host.
    messages = messages + [
      {"role": "assistant", "content": _replay_text(response)},
      {
        "role": "user",
        "content": (
          f"That response was not a valid {tool_name} call: {error}. "
          f"Call {tool_name} again, supplying every required field exactly "
          f"as its schema specifies."
        ),
      },
    ]

  raise RuntimeError(
    f"{model.version} did not produce a valid {tool_name} call after "
    f"{_MAX_ATTEMPTS} attempts: {last_error}"
  )


def _error_metadata(exc: APIStatusError) -> dict[str, Any]:
  """OpenRouter's error.metadata block from a status error's body, or {}."""
  body = getattr(exc, "body", None)
  err = body.get("error", body) if isinstance(body, dict) else {}
  meta = err.get("metadata") if isinstance(err, dict) else None
  return meta if isinstance(meta, dict) else {}


def _throttle_wait_s(exc: APIStatusError, n: int) -> int | None:
  """How long to wait before re-sending after status error `exc` (the n-th
  throttle in a row), or None if it doesn't look like a throttle."""
  wait = _retry_after_s(exc)
  if wait is not None:
    return wait
  status = getattr(exc, "status_code", None)
  if _error_metadata(exc).get("provider_name") and status in _THROTTLE_STATUSES:
    return _THROTTLE_BACKOFF_S[min(n, len(_THROTTLE_BACKOFF_S) - 1)]
  return None


def _retry_after_s(exc: APIStatusError) -> int | None:
  """Seconds a status error asks us to wait, from OpenRouter's error
  metadata or a Retry-After header; None when it names neither."""
  raw = _error_metadata(exc).get("retry_after_seconds")
  if raw is None:
    headers = getattr(getattr(exc, "response", None), "headers", None)
    raw = headers.get("retry-after") if headers is not None else None
  try:
    wait = int(float(raw))
  except (TypeError, ValueError):
    return None
  return max(1, min(wait, _THROTTLE_MAX_WAIT_S))


def _transient_failure(response: Any) -> str | None:
  """Why this response is a provider hiccup worth re-sending, or None.

  Covers a body with no choices at all, and a choice that carries an
  `error` object or finish_reason "error" (OpenRouter's shape for an
  upstream failure after the request was accepted). The provider's own
  error payload, when present, is included so the log says what happened."""
  choices = getattr(response, "choices", None) or []
  if not choices:
    return f"empty response (no choices){_provider_error_suffix(response)}"
  choice = choices[0]
  choice_error = _extra_field(choice, "error")
  if choice_error or getattr(choice, "finish_reason", None) == "error":
    return f"provider-side error in the choice: {choice_error or 'finish_reason=error'}"
  return None


def _extra_field(obj: Any, name: str) -> Any:
  """A field the SDK's models don't declare (kept in pydantic's extras)."""
  extra = getattr(obj, "model_extra", None) or {}
  if name in extra:
    return extra[name]
  return getattr(obj, name, None)


def _provider_error_suffix(response: Any) -> str:
  err = _extra_field(response, "error")
  if not err:
    return ""
  text = str(err)
  # Upstream errors can carry a whole grammar dump; keep the log readable.
  return f"; provider error: {text[:300]}{'…' if len(text) > 300 else ''}"


def _extract_arguments(
  response: Any, tool_name: str
) -> tuple[dict[str, Any] | None, str | None]:
  """The `tool_name` call's arguments as a dict, or (None, why-not)."""
  choices = getattr(response, "choices", None) or []
  if not choices:
    return None, "empty response (no choices)"
  choice = choices[0]
  message = getattr(choice, "message", None)

  for call in getattr(message, "tool_calls", None) or []:
    fn = getattr(call, "function", None)
    if fn is None or getattr(fn, "name", None) != tool_name:
      continue
    args = getattr(fn, "arguments", None)
    if isinstance(args, str):
      try:
        args = json.loads(args)
      except json.JSONDecodeError as exc:
        return None, f"{tool_name} arguments are not valid JSON ({exc})"
    if not isinstance(args, dict):
      return None, f"{tool_name} arguments are not a JSON object"
    return args, None

  # A host that ignores tool_choice may answer in free text; accept that
  # when the text is (or wraps) the JSON object we asked for.
  parsed = _parse_json_text(getattr(message, "content", None) or "")
  if isinstance(parsed, dict):
    return parsed, None

  reason = getattr(choice, "finish_reason", None)
  if reason == "length":
    return None, (
      "output hit the token limit (finish_reason=length) before the tool "
      "call — raise max_output_tokens or lower effort"
    )
  return None, f"no {tool_name} tool call in the response (finish_reason={reason})"


def _parse_json_text(text: str) -> Any:
  """Best-effort JSON from free text: bare, ```-fenced, or embedded."""
  text = text.strip()
  if not text:
    return None
  if text.startswith("```"):
    text = text.strip("`")
    if text.lower().startswith("json"):
      text = text[4:]
    text = text.strip()
  try:
    return json.loads(text)
  except json.JSONDecodeError:
    pass
  start, end = text.find("{"), text.rfind("}")
  if 0 <= start < end:
    try:
      return json.loads(text[start : end + 1])
    except json.JSONDecodeError:
      pass
  return None


def _replay_text(response: Any) -> str:
  """What the model said last time, as plain text for the retry turn."""
  choices = getattr(response, "choices", None) or []
  message = getattr(choices[0], "message", None) if choices else None
  for call in getattr(message, "tool_calls", None) or []:
    args = getattr(getattr(call, "function", None), "arguments", None)
    if isinstance(args, str) and args:
      return args
    if isinstance(args, dict):
      return json.dumps(args)
  return (getattr(message, "content", None) or "").strip() or "(empty response)"


def conform_to_schema(value: Any, schema: dict[str, Any], path: str) -> Any:
  """Check `value` against the subset of JSON Schema our schemas use
  (object/array/string/number/integer/boolean, required,
  additionalProperties) and return a normalized copy. Raises ValueError
  naming the offending path. Keys outside an additionalProperties:false
  object are dropped rather than rejected: harmless, and failing on them
  would only buy another paid call."""
  kind = schema.get("type")
  if kind == "object":
    if not isinstance(value, dict):
      raise ValueError(f"{path} must be an object")
    for key in schema.get("required", []):
      if key not in value:
        raise ValueError(f"{path} is missing required field '{key}'")
    properties = schema.get("properties", {})
    out: dict[str, Any] = {}
    for key, sub in properties.items():
      if key in value:
        out[key] = conform_to_schema(value[key], sub, f"{path}.{key}")
    if schema.get("additionalProperties", True) is not False:
      for key, item in value.items():
        if key not in out:
          out[key] = item
    return out
  if kind == "array":
    if not isinstance(value, list):
      raise ValueError(f"{path} must be an array")
    items = schema.get("items")
    if items is None:
      return list(value)
    return [
      conform_to_schema(item, items, f"{path}[{i}]") for i, item in enumerate(value)
    ]
  if kind == "string":
    if not isinstance(value, str):
      raise ValueError(f"{path} must be a string")
    return value
  if kind == "boolean":
    if not isinstance(value, bool):
      raise ValueError(f"{path} must be a boolean")
    return value
  if kind == "integer":
    if isinstance(value, bool) or not isinstance(value, int):
      raise ValueError(f"{path} must be an integer")
    return value
  if kind == "number":
    if isinstance(value, bool) or not isinstance(value, (int, float)):
      raise ValueError(f"{path} must be a number")
    return value
  return value
