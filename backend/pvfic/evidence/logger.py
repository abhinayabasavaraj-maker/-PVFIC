'''Lightweight JSONL logger for Evidence API calls.

Each line is a JSON object with the following keys:
    timestamp: ISO‑8601 UTC string
    tool: name of the evidence function (e.g. "get_txn")
    args: dictionary of arguments passed to the tool (serialisable)
    result: serialisable representation of the primary result – typically a list of row IDs
    success: boolean flag
    error: optional error message when success is False

The logger appends to a file under the project‑local ``data/evidence_log``
folder.  It is safe for concurrent calls because the file is opened with
``"a"`` mode and a process‑wide ``threading.Lock`` is used.
''' 

from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

# Global lock to protect concurrent writes from multiple threads
_WRITE_LOCK = threading.Lock()

# Default log directory – can be overridden via environment variable
DEFAULT_LOG_DIR = Path(os.getenv("PVFIC_EVIDENCE_LOG_DIR", "data/evidence_log"))
DEFAULT_LOG_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_LOG_FILE = DEFAULT_LOG_DIR / "evidence_calls.jsonl"


def _serialize(obj: Any) -> Any:
    """Make ``obj`` JSON‑serialisable.

    Pydantic models expose ``dict()``; for any other object we fall back to
    ``str`` representation.
    """
    try:
        # Many Pydantic models implement ``model_dump``
        if hasattr(obj, "model_dump"):
            return obj.model_dump()
        if isinstance(obj, (list, tuple)):
            return [_serialize(item) for item in obj]
        if isinstance(obj, dict):
            return {k: _serialize(v) for k, v in obj.items()}
    except Exception:
        pass
    # Fallback – primitive representation
    return str(obj)


def log_evidence_call(
    tool: str,
    args: Dict[str, Any],
    result: Any = None,
    success: bool = True,
    error: Optional[str] = None,
    log_path: Path | str = DEFAULT_LOG_FILE,
) -> None:
    """Append a single JSON‑L entry for an evidence‑API call.

    Parameters
    ----------
    tool: str
        The name of the evidence function (e.g. "get_txn").
    args: dict
        Mapping of argument name → value supplied to the tool.
    result: any, optional
        Primary result payload – for our purposes we store a list of row IDs
        or a primitive value.  It will be run through ``_serialize``.
    success: bool
        ``True`` if the call succeeded, ``False`` otherwise.
    error: str, optional
        Human‑readable error message when ``success`` is ``False``.
    log_path: Path or str
        Destination JSONL file.  Defaults to ``data/evidence_log/evidence_calls.jsonl``.
    """
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "tool": tool,
        "args": _serialize(args),
        "result": _serialize(result),
        "success": success,
        "error": error,
    }
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(entry, ensure_ascii=False)
    # Use a lock to avoid interleaved writes from multiple threads.
    with _WRITE_LOCK:
        with log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

# Helper to retrieve the default log file (useful for tests)
def get_default_log_path() -> Path:
    return DEFAULT_LOG_FILE
