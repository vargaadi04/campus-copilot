import json
import logging
from contextvars import ContextVar
from datetime import UTC, datetime

request_id: ContextVar[str | None] = ContextVar("request_id", default=None)
FIELDS = (
    "operation",
    "stage",
    "duration_ms",
    "provider",
    "model",
    "error_category",
    "retry",
    "status",
    "cache_hit",
    "job_id",
    "method",
)


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        data = {
            "timestamp": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "event": record.getMessage(),
            "logger": record.name,
        }
        if correlation := request_id.get():
            data["request_id"] = correlation
        for key in FIELDS:
            if hasattr(record, key):
                data[key] = getattr(record, key)
        return json.dumps(data)


def configure_logging() -> None:
    base = logging.getLogger("campus_copilot")
    if not base.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(JsonFormatter())
        base.addHandler(handler)
    base.setLevel(logging.INFO)
    base.propagate = False
