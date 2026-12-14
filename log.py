# log.py — project root
"""
Global logging configuration. One call sets up the root logger.

    from log import setup_logging
    setup_logging()          # called once at process start

Every other module just does:
    import logging
    log = logging.getLogger(__name__)

Three log destinations, each with a clear purpose:

    stderr              pipeline operations (startup, errors, status)
    src/logs/app.log    same as stderr, persisted (rotating)
    src/analysis/log.log   event stream — written by EventPrinter
    src/analysis/legs.log  leg-only event stream — written by LegsPrinter

The event streams use their own loggers with propagate=False, so they
never reach the root logger and never mix into the pipeline log.
"""
from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path


LOG_DIR = Path(__file__).resolve().parent / "src" / "logs"
APP_LOG = LOG_DIR / "app.log"


def setup_logging(level: int = logging.INFO) -> None:
    """
    Configure the root logger with two handlers:
        • StreamHandler → stderr, terminal visibility
        • RotatingFileHandler → src/logs/app.log, persistence

    Idempotent — safe to call multiple times.
    """
    root = logging.getLogger()
    root.setLevel(level)

    # Idempotent — don't add duplicate handlers
    if root.handlers:
        return

    fmt = logging.Formatter(
        "%(asctime)s  %(levelname)-7s  %(name)-28s  %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # ── terminal ─────────────────────────────────────────
    sh = logging.StreamHandler(sys.stderr)
    sh.setFormatter(fmt)
    root.addHandler(sh)

    # ── file (rotating) ──────────────────────────────────
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    fh = RotatingFileHandler(
        APP_LOG,
        maxBytes=10_000_000,      # 10 MB
        backupCount=5,
        encoding="utf-8",
    )
    fh.setFormatter(fmt)
    root.addHandler(fh)


__all__ = ["setup_logging", "LOG_DIR", "APP_LOG"]