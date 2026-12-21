"""Offline JARVIS: 100% offline, CPU-only local assistant (Phase 1)."""
from .config import SUPPORTED_LANGUAGES, enforce_offline_env

enforce_offline_env()

__all__ = ["SUPPORTED_LANGUAGES", "enforce_offline_env"]
__version__ = "0.1.0"
