"""LLM abstraction. `complete()` returns a parsed JSON dict; agents validate it with pydantic."""
from __future__ import annotations

import json
import os
import re
import time
from abc import ABC, abstractmethod
from typing import Optional

from pydantic import BaseModel

from .config import LLMCfg
from .runlog import RunLogger

JSON_RULES = """
OUTPUT RULES (strict):
- Reply with ONE JSON object and nothing else (no prose, no markdown fences).
- It must validate against the JSON Schema below.
- NEVER invent data. Use only facts present in the input payload. If something is missing, use null
  (or the string "unavailable" where the schema expects text) and say so.
- Prices, scores and dates must come from or be justified by the input; do not fabricate sources or URLs.
- If the input contains "validation_feedback", your previous answer was rejected: fix exactly those problems.
"""


class LLMError(RuntimeError):
    pass


def extract_json(text: str) -> dict:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise LLMError("no JSON object in model reply")
    try:
        return json.loads(text[start:end + 1])
    except json.JSONDecodeError as e:
        raise LLMError(f"invalid JSON from model: {e}") from e


class LLMClient(ABC):
    @abstractmethod
    def complete(self, task: str, system: str, payload: dict, schema: type[BaseModel]) -> dict: ...


class AnthropicLLM(LLMClient):
    def __init__(self, cfg: LLMCfg):
        try:
            import anthropic
        except ImportError as e:  # pragma: no cover
            raise LLMError("anthropic package not installed: pip install anthropic") from e
        key = os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise LLMError("ANTHROPIC_API_KEY is not set (put it in .env), or use `--mock` for the dry run")
        self.cfg = cfg
        self.client = anthropic.Anthropic(api_key=key, timeout=cfg.request_timeout_s, max_retries=2)

    def complete(self, task: str, system: str, payload: dict, schema: type[BaseModel]) -> dict:
        sys_prompt = f"{system}\n{JSON_RULES}\nJSON Schema:\n{json.dumps(schema.model_json_schema())}"
        kwargs = dict(model=self.cfg.model, max_tokens=self.cfg.max_tokens, system=sys_prompt,
                      messages=[{"role": "user", "content": json.dumps(payload, default=str)}])
        if self.cfg.temperature is not None:
            kwargs["temperature"] = self.cfg.temperature
        resp = self.client.messages.create(**kwargs)
        text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
        if resp.stop_reason == "max_tokens":
            raise LLMError("model reply truncated (max_tokens); raise llm.max_tokens or shrink shortlist")
        return extract_json(text)


class ClaudeCLILLM(LLMClient):
    """Uses the local Claude Code CLI (`claude -p`), i.e. your Claude subscription — no API key needed."""

    def __init__(self, cfg: LLMCfg):
        import shutil
        if not shutil.which("claude"):
            raise LLMError("`claude` CLI not found on PATH (install Claude Code and log in)")
        self.cfg = cfg

    def complete(self, task: str, system: str, payload: dict, schema: type[BaseModel]) -> dict:
        import subprocess
        prompt = (f"{system}\n{JSON_RULES}\nJSON Schema:\n{json.dumps(schema.model_json_schema())}\n\n"
                  f"INPUT PAYLOAD (JSON):\n{json.dumps(payload, default=str)}\n\n"
                  "Do not use any tools or read any files. Reply with the JSON object only.")
        cmd = ["claude", "-p", "--output-format", "text", "--tools", ""]
        if self.cfg.model:
            cmd += ["--model", self.cfg.model]
        try:
            r = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=self.cfg.request_timeout_s * 2)
        except subprocess.TimeoutExpired as e:
            raise LLMError("claude CLI timed out") from e
        if r.returncode != 0:
            raise LLMError(f"claude CLI failed: {(r.stderr or r.stdout)[:500]}")
        return extract_json(r.stdout)


class LoggingLLM(LLMClient):
    """Wraps any client and writes each request/response to runs/<date>/<time>/llm_calls/."""

    def __init__(self, inner: LLMClient, logger: RunLogger, model: str = "?"):
        self.inner, self.logger, self.model = inner, logger, model

    def complete(self, task, system, payload, schema):
        t0, err, out = time.time(), None, None
        try:
            out = self.inner.complete(task, system, payload, schema)
            return out
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
            raise
        finally:
            self.logger.llm_call(task, {"task": task, "model": self.model, "duration_s": round(time.time() - t0, 2),
                                        "system_prompt": system, "input": payload, "output": out, "error": err})
