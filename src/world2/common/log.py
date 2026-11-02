"""Logging helpers (plain stdlib logging; Kaggle logs are captured from stdout)."""

from __future__ import annotations

import logging
import sys

_CONFIGURED = False


def get_logger(name: str = "world2") -> logging.Logger:
    global _CONFIGURED
    if not _CONFIGURED:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        root = logging.getLogger("world2")
        root.setLevel(logging.INFO)
        if not root.handlers:
            root.addHandler(handler)
        _CONFIGURED = True
    return logging.getLogger(name)
