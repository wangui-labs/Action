# src/analysis/events.py
"""
In-process event bus. Replace with NATS/Redis later if needed.

Event is a frozen dataclass: kind, symbol, tf, unix, payload, trace_id.
EventBus is a minimal pub/sub with an audit log.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class Event:
    kind: str
    symbol: str
    tf: str
    unix: int
    payload: Any = None
    trace_id: str = ""


class EventBus:
    def __init__(self):
        self._subs: dict[str, list[Callable[[Event], None]]] = {}
        self._log:  list[Event] = []

    def subscribe(self, kind: str, fn: Callable[[Event], None]) -> None:
        self._subs.setdefault(kind, []).append(fn)

    def publish(self, ev: Event) -> None:
        self._log.append(ev)
        for fn in self._subs.get(ev.kind, ()):
            fn(ev)

    def replay(self) -> list[Event]:
        return list(self._log)


__all__ = ["Event", "EventBus"]