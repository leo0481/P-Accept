"""Repo-native code-enforced control plane for the ARIS + P-Accept autonomous research pipeline."""

from __future__ import annotations

from .state import EXIT_BLOCKED, EXIT_INFRA, EXIT_OK, EXIT_WAVE

PIPELINE_VERSION = "1.1.0"

__all__ = ["PIPELINE_VERSION", "EXIT_OK", "EXIT_INFRA", "EXIT_BLOCKED", "EXIT_WAVE"]
