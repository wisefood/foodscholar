"""A small, bounded, expiring in-process map.

For process-local mirrors of state whose source of truth is Redis (pending
clarifications, thread ownership). A plain dict here grew for the life of the
process: an entry was removed only when the same id was asked for again after
it expired, so every clarification nobody answered stayed forever (FS-14).
"""
from __future__ import annotations

import threading
import time
from collections import OrderedDict
from typing import Any, Callable, Hashable, Optional


class TTLMap:
    """Thread-safe map with per-entry expiry and a size cap (oldest evicted)."""

    def __init__(
        self,
        *,
        ttl_seconds: float,
        max_entries: int = 5000,
        clock: Callable[[], float] = time.monotonic,
    ):
        self._ttl = float(ttl_seconds)
        self._max = max(int(max_entries), 1)
        self._clock = clock
        self._data: "OrderedDict[Hashable, tuple]" = OrderedDict()
        self._lock = threading.Lock()

    def _purge(self, now: float) -> None:
        # Entries are in insertion order, so expired ones are at the front.
        while self._data:
            key, (expires, _value) = next(iter(self._data.items()))
            if expires > now:
                break
            self._data.popitem(last=False)

    def set(self, key: Hashable, value: Any, ttl_seconds: Optional[float] = None) -> None:
        now = self._clock()
        with self._lock:
            self._data.pop(key, None)
            self._data[key] = (now + (ttl_seconds or self._ttl), value)
            self._purge(now)
            while len(self._data) > self._max:
                self._data.popitem(last=False)

    def get(self, key: Hashable, default: Any = None) -> Any:
        now = self._clock()
        with self._lock:
            entry = self._data.get(key)
            if entry is None:
                return default
            expires, value = entry
            if expires <= now:
                self._data.pop(key, None)
                return default
            return value

    def pop(self, key: Hashable, default: Any = None) -> Any:
        with self._lock:
            entry = self._data.pop(key, None)
        if entry is None:
            return default
        expires, value = entry
        return value if expires > self._clock() else default

    def __contains__(self, key: Hashable) -> bool:
        return self.get(key, _MISSING) is not _MISSING

    def __setitem__(self, key: Hashable, value: Any) -> None:
        self.set(key, value)

    def __getitem__(self, key: Hashable) -> Any:
        value = self.get(key, _MISSING)
        if value is _MISSING:
            raise KeyError(key)
        return value

    def __len__(self) -> int:
        with self._lock:
            self._purge(self._clock())
            return len(self._data)


_MISSING = object()
