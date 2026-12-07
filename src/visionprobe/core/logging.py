"""Structured (JSON-line) logging with secret redaction."""
from __future__ import annotations

import json
import logging
import os
import re
import sys

_SECRET = re.compile(r"(sk-[A-Za-z0-9_\-]{8,}|AIza[0-9A-Za-z_\-]{10,}|(?i:api[_-]?key)\s*[=:]\s*\S+)")


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        msg = _SECRET.sub("[REDACTED]", record.getMessage())
        payload = {"level": record.levelname, "logger": record.name, "msg": msg}
        extra = getattr(record, "fields", None)
        if extra:
            payload.update({k: (_SECRET.sub("[REDACTED]", v) if isinstance(v, str) else v) for k, v in extra.items()})
        return json.dumps(payload, ensure_ascii=False)


def get_logger(name: str = "visionprobe") -> logging.Logger:
    """Return a logger emitting one JSON object per line to stderr (level via VP_LOG_LEVEL)."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        h = logging.StreamHandler(sys.stderr)
        h.setFormatter(_JsonFormatter())
        logger.addHandler(h)
        logger.setLevel(os.environ.get("VP_LOG_LEVEL", "WARNING").upper())
        logger.propagate = False
    return logger


def log(logger: logging.Logger, level: int, msg: str, **fields) -> None:
    logger.log(level, msg, extra={"fields": fields})
