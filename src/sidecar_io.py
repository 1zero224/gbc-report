"""Safe JSON-lines output for the desktop sidecar."""

from __future__ import annotations

import json
import os
import sys
from typing import Any


def emit_json(event: dict[str, Any]) -> None:
    payload = (json.dumps(event, ensure_ascii=False) + "\n").encode("utf-8")
    try:
        _write_stdout_bytes(payload)
    except (AttributeError, OSError, ValueError):
        # Windowed PyInstaller processes may have invalid stdio handles when
        # launched outside the Tauri pipe. Never let progress emission crash.
        return


def _write_stdout_bytes(payload: bytes) -> None:
    stream = getattr(sys, "stdout", None)
    if stream is not None:
        try:
            buffer = getattr(stream, "buffer", None)
            if buffer is not None:
                buffer.write(payload)
                buffer.flush()
                return
            stream.write(payload.decode("utf-8"))
            stream.flush()
            return
        except (AttributeError, OSError, ValueError):
            pass

    if os.name == "nt" and _write_windows_stdout(payload):
        return
    os.write(1, payload)


def _write_windows_stdout(payload: bytes) -> bool:
    try:
        import ctypes
        from ctypes import wintypes

        handle = ctypes.windll.kernel32.GetStdHandle(-11)
        if handle in (0, -1):
            return False
        written = wintypes.DWORD(0)
        ok = ctypes.windll.kernel32.WriteFile(
            handle,
            payload,
            len(payload),
            ctypes.byref(written),
            None,
        )
        return bool(ok)
    except Exception:
        return False
