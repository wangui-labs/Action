# src/analysis/safe.py
"""
SafeAnalysis — wraps Analysis so an exception in on_time is logged, not fatal.

Extracted from main.py so main stays a thin orchestrator.
"""
from __future__ import annotations

import logging

from src.analysis.analysis import Analysis


log = logging.getLogger(__name__)


class SafeAnalysis:
    """Wraps Analysis so a raised exception in on_time is logged, not fatal."""
    def __init__(self, analysis: Analysis):
        self._a = analysis

    def on_time(self, symbol: str, as_of, tfs) -> None:
        try:
            self._a.on_time(symbol, as_of, tfs)
        except Exception:
            log.exception("analysis.on_time failed  symbol=%s  tfs=%s",
                          symbol, sorted(tfs))


__all__ = ["SafeAnalysis"]