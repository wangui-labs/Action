# src/analysis/__init__.py
"""
Package facade.

Direct imports are preferred:

    from src.analysis.analysis import Analysis, Decision, SetupSink

This module re-exports a small subset for convenience but does NOT
import the CLI entry — that would double-load the module when run
as `python -m`. No side effects at import time.
"""
from src.analysis.analysis import (
    Analysis,
    Decision,
    SetupSink,
    Interpretation,
    MAOutput,
    MSSOutput,
    FractalOutput,
    FVGOutput,
    ConsolidationOutput,
    LiquidityOutput,
    ProfileOutput,
    LevelsOutput,
    QuadOutput,
    OTEOutput,
    TargetOutput,
    StopLossOutput,
    SECTION_LOGGERS,
    ALLOWED_TFS,
)

__all__ = [
    "Analysis", "Decision", "SetupSink", "Interpretation",
    "FractalOutput", "MSSOutput", "MAOutput", "FVGOutput",
    "ConsolidationOutput", "LiquidityOutput", "ProfileOutput",
    "LevelsOutput", "QuadOutput", "OTEOutput",
    "TargetOutput", "StopLossOutput",
    "SECTION_LOGGERS", "ALLOWED_TFS",
]