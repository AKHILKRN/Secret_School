"""Tiny on-disk cache (pickle, TTL) so repeated runs/agents don't re-hit providers."""
from __future__ import annotations

import hashlib
import pickle
import time
from pathlib import Path
from typing import Callable, TypeVar

T = TypeVar("T")


class Cache:
    def __init__(self, directory: Path, ttl_minutes: int = 60, enabled: bool = True):
        self.dir = Path(directory)
        self.ttl = ttl_minutes * 60
        self.enabled = enabled
        if enabled:
            self.dir.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        return self.dir / (hashlib.sha1(key.encode()).hexdigest() + ".pkl")

    def get_or_set(self, key: str, fn: Callable[[], T], cache_if: Callable[[T], bool] = lambda _: True) -> T:
        if not self.enabled:
            return fn()
        p = self._path(key)
        if p.exists() and time.time() - p.stat().st_mtime < self.ttl:
            try:
                return pickle.loads(p.read_bytes())
            except Exception:
                pass
        value = fn()
        if cache_if(value):  # never cache failures / unavailable results
            p.write_bytes(pickle.dumps(value))
        return value
