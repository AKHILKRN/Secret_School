"""Audit logging: every agent input/output and every raw LLM exchange goes to runs/<date>/<time>/."""
from __future__ import annotations

import json
import threading
from datetime import datetime
from pathlib import Path
from typing import Any


def _default(o: Any):
    if hasattr(o, "model_dump"):
        return o.model_dump(mode="json")
    if hasattr(o, "to_dict"):
        return o.to_dict()
    return str(o)


class RunLogger:
    def __init__(self, runs_dir: Path, when: datetime | None = None):
        when = when or datetime.now()
        self.dir = Path(runs_dir) / when.strftime("%Y-%m-%d") / when.strftime("%H%M%S")
        (self.dir / "llm_calls").mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._seq = 0

    def write(self, name: str, obj: Any) -> Path:
        p = self.dir / name
        p.write_text(json.dumps(obj, indent=2, default=_default, ensure_ascii=False))
        return p

    def write_text(self, name: str, text: str) -> Path:
        p = self.dir / name
        p.write_text(text)
        return p

    def agent(self, agent: str, kind: str, obj: Any):  # kind: input | output | error
        self.write(f"{agent}.{kind}.json", obj)

    def llm_call(self, task: str, record: dict) -> None:
        with self._lock:
            self._seq += 1
            n = self._seq
        safe = task.replace("/", "_").replace(":", "_")
        self.write(f"llm_calls/{n:03d}_{safe}.json", record)
