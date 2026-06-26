"""Sidecar CLI JSON-lines behavior tests."""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.sidecar import main
import src.sidecar_io as sidecar_io
from src.sidecar_io import emit_json


def _run_cli(args: list[str]) -> tuple[int, list[dict[str, object]]]:
    stdout = io.StringIO()
    code = 0
    with contextlib.redirect_stdout(stdout):
        try:
            main(args)
        except SystemExit as exc:
            code = int(exc.code or 0)
    lines = [
        json.loads(line)
        for line in stdout.getvalue().splitlines()
        if line.strip()
    ]
    return code, lines


def test_list_history_outputs_json_line() -> None:
    with tempfile.TemporaryDirectory() as td:
        history = Path(td) / "history.json"
        history.write_text(
            json.dumps([
                {
                    "id": "20260606T120301",
                    "created_at": "2026-06-06T12:03:01+08:00",
                    "since": "2026-05-30T12:03:01+08:00",
                    "until": "2026-06-06T12:03:01+08:00",
                    "dynamic_count": 42,
                    "report_dir": "reports/20260606T120301",
                    "markdown_path": "reports/20260606T120301/a.md",
                    "html_path": "reports/20260606T120301/a.html",
                    "richtext_path": "reports/20260606T120301/a.richtext",
                    "json_path": "reports/20260606T120301/a.json",
                },
            ]),
            encoding="utf-8",
        )

        code, lines = _run_cli(["list-history", "--history", str(history)])

    assert code == 0
    assert lines[0]["type"] == "history"
    assert lines[0]["items"][0]["id"] == "20260606T120301"


def test_copy_richtext_missing_file_outputs_readable_error() -> None:
    code, lines = _run_cli(["copy-richtext", "--richtext", "missing.richtext"])

    assert code == 1
    assert lines[0]["type"] == "error"
    assert lines[0]["code"] == "missing_richtext"
    assert "富文本文件不存在" in str(lines[0]["message"])


def test_emit_json_ignores_invalid_stdout() -> None:
    class BrokenStdout:
        def write(self, _value: str) -> None:
            raise OSError(22, "Invalid argument")

        def flush(self) -> None:
            raise OSError(22, "Invalid argument")

    original = sys.stdout
    original_os_write = sidecar_io.os.write
    original_windows_write = sidecar_io._write_windows_stdout
    sys.stdout = BrokenStdout()  # type: ignore[assignment]
    sidecar_io.os.write = lambda _fd, payload: len(payload)  # type: ignore[assignment]
    sidecar_io._write_windows_stdout = lambda _payload: False  # type: ignore[assignment]
    try:
        emit_json({"type": "progress", "message": "ok"})
    finally:
        sys.stdout = original
        sidecar_io.os.write = original_os_write  # type: ignore[assignment]
        sidecar_io._write_windows_stdout = original_windows_write  # type: ignore[assignment]


def test_emit_json_falls_back_after_invalid_stdout() -> None:
    class BrokenStdout:
        def write(self, _value: str) -> None:
            raise OSError(22, "Invalid argument")

        def flush(self) -> None:
            raise OSError(22, "Invalid argument")

    captured: list[bytes] = []

    def fake_os_write(_fd: int, payload: bytes) -> int:
        captured.append(payload)
        return len(payload)

    original_stdout = sys.stdout
    original_os_write = sidecar_io.os.write
    original_windows_write = sidecar_io._write_windows_stdout
    sys.stdout = BrokenStdout()  # type: ignore[assignment]
    sidecar_io.os.write = fake_os_write  # type: ignore[assignment]
    sidecar_io._write_windows_stdout = lambda _payload: False  # type: ignore[assignment]
    try:
        emit_json({"type": "progress", "message": "ok"})
    finally:
        sys.stdout = original_stdout
        sidecar_io.os.write = original_os_write  # type: ignore[assignment]
        sidecar_io._write_windows_stdout = original_windows_write  # type: ignore[assignment]

    assert captured
    assert json.loads(captured[0].decode("utf-8"))["message"] == "ok"


def main_cli_tests() -> None:
    test_list_history_outputs_json_line()
    test_copy_richtext_missing_file_outputs_readable_error()
    test_emit_json_ignores_invalid_stdout()
    test_emit_json_falls_back_after_invalid_stdout()
    print("sidecar cli tests passed")


if __name__ == "__main__":
    main_cli_tests()
