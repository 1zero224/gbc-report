"""Sidecar state/history behavior tests.

Run with:
    python tests/test_sidecar_core.py
"""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.sidecar_core import (
    GenerationContext,
    GeneratedFiles,
    generate_with_state,
    find_chromium_browser_executable,
    find_chrome_executable,
    find_edge_executable,
    load_history,
    resolve_generation_window,
)


TZ = timezone(timedelta(hours=8))


@dataclass
class PipelineCall:
    config_path: Path
    reports_dir: Path
    since: datetime
    until: datetime
    report_id: str


def _context(tmp: Path) -> GenerationContext:
    return GenerationContext(
        config_path=tmp / "config.yaml",
        state_path=tmp / "state.json",
        history_path=tmp / "history.json",
        reports_dir=tmp / "reports",
    )


def _files(tmp: Path, report_id: str, dynamic_count: int = 3) -> GeneratedFiles:
    report_dir = tmp / "reports" / report_id
    report_dir.mkdir(parents=True, exist_ok=True)
    richtext = report_dir / "gbc_report.richtext"
    richtext.write_text("<html>ok</html>", encoding="utf-8")
    return GeneratedFiles(
        dynamic_count=dynamic_count,
        report_dir=report_dir,
        markdown_path=report_dir / "gbc_report.md",
        html_path=report_dir / "gbc_report.html",
        richtext_path=richtext,
        json_path=report_dir / "classified_report.json",
    )


def test_missing_state_uses_seven_day_window() -> None:
    with tempfile.TemporaryDirectory() as td:
        now = datetime(2026, 6, 6, 12, 3, 1, tzinfo=TZ)
        since, until = resolve_generation_window(Path(td) / "state.json", now)

    assert until == now
    assert since == now - timedelta(days=7)


def test_existing_state_uses_last_success_timestamp() -> None:
    with tempfile.TemporaryDirectory() as td:
        state_path = Path(td) / "state.json"
        state_path.write_text(
            json.dumps({"last_success_generated_at": "2026-06-01T10:00:00+08:00"}),
            encoding="utf-8",
        )
        now = datetime(2026, 6, 6, 12, 3, 1, tzinfo=TZ)

        since, until = resolve_generation_window(state_path, now)

    assert since == datetime(2026, 6, 1, 10, 0, 0, tzinfo=TZ)
    assert until == now


def test_configured_dynamic_start_overrides_state_window() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        context = _context(tmp)
        context.config_path.write_text(
            "\n".join([
                "scraper:",
                "  dynamic_start_at: '2026-05-28T09:30:00+08:00'",
                "classifier: {}",
            ]),
            encoding="utf-8",
        )
        context.state_path.write_text(
            json.dumps({"last_success_generated_at": "2026-06-05T10:00:00+08:00"}),
            encoding="utf-8",
        )
        now = datetime(2026, 6, 6, 12, 3, 1, tzinfo=TZ)
        calls: list[PipelineCall] = []

        async def pipeline(
            config_path: Path,
            reports_dir: Path,
            since: datetime,
            until: datetime,
            report_id: str,
            emit,
        ) -> GeneratedFiles:
            calls.append(PipelineCall(config_path, reports_dir, since, until, report_id))
            return _files(tmp, report_id)

        asyncio.run(generate_with_state(context, pipeline, lambda path: None, now=now))

        assert calls[0].since == datetime(2026, 5, 28, 9, 30, 0, tzinfo=TZ)
        assert calls[0].until == now
        saved = context.config_path.read_text(encoding="utf-8")
        assert "dynamic_start_at: '2026-06-06T12:03:01+08:00'" in saved


def test_missing_dynamic_start_is_autofilled_from_state() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        context = _context(tmp)
        context.config_path.write_text("scraper: {}\nclassifier: {}\n", encoding="utf-8")
        context.state_path.write_text(
            json.dumps({"last_success_generated_at": "2026-06-01T10:00:00+08:00"}),
            encoding="utf-8",
        )
        now = datetime(2026, 6, 6, 12, 3, 1, tzinfo=TZ)
        seen_config: list[str] = []

        async def pipeline(
            config_path: Path,
            reports_dir: Path,
            since: datetime,
            until: datetime,
            report_id: str,
            emit,
        ) -> GeneratedFiles:
            seen_config.append(config_path.read_text(encoding="utf-8"))
            return _files(tmp, report_id)

        asyncio.run(generate_with_state(context, pipeline, lambda path: None, now=now))

        assert "dynamic_start_at: '2026-06-01T10:00:00+08:00'" in seen_config[0]
        saved = context.config_path.read_text(encoding="utf-8")
        assert "dynamic_start_at: '2026-06-06T12:03:01+08:00'" in saved


def test_dynamic_start_and_job_time_are_written_in_china_timezone() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        context = _context(tmp)
        context.config_path.write_text(
            "\n".join([
                "scraper:",
                "  dynamic_start_at: '2026-05-28T01:30:00+00:00'",
                "classifier: {}",
            ]),
            encoding="utf-8",
        )
        now = datetime(2026, 6, 6, 4, 3, 1, tzinfo=timezone.utc)
        calls: list[PipelineCall] = []

        async def pipeline(
            config_path: Path,
            reports_dir: Path,
            since: datetime,
            until: datetime,
            report_id: str,
            emit,
        ) -> GeneratedFiles:
            calls.append(PipelineCall(config_path, reports_dir, since, until, report_id))
            return _files(tmp, report_id)

        record = asyncio.run(generate_with_state(context, pipeline, lambda path: None, now=now))

        assert calls[0].since.isoformat(timespec="seconds") == "2026-05-28T09:30:00+08:00"
        assert calls[0].until.isoformat(timespec="seconds") == "2026-06-06T12:03:01+08:00"
        assert record.created_at == "2026-06-06T12:03:01+08:00"
        assert record.since == "2026-05-28T09:30:00+08:00"

        saved = context.config_path.read_text(encoding="utf-8")
        assert "dynamic_start_at: '2026-06-06T12:03:01+08:00'" in saved


def test_success_copies_richtext_then_updates_history_and_state() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        context = _context(tmp)
        context.config_path.write_text("scraper: {}\nclassifier: {}\n", encoding="utf-8")
        now = datetime(2026, 6, 6, 12, 3, 1, tzinfo=TZ)
        calls: list[PipelineCall] = []
        copied: list[Path] = []

        async def pipeline(
            config_path: Path,
            reports_dir: Path,
            since: datetime,
            until: datetime,
            report_id: str,
            emit,
        ) -> GeneratedFiles:
            calls.append(PipelineCall(config_path, reports_dir, since, until, report_id))
            return _files(tmp, report_id, dynamic_count=42)

        def copy_richtext(path: Path) -> None:
            copied.append(path)

        record = asyncio.run(
            generate_with_state(context, pipeline, copy_richtext, now=now),
        )

        assert calls[0].since == now - timedelta(days=7)
        assert calls[0].until == now
        assert calls[0].report_id == "20260606T120301"
        assert copied == [record.richtext_path]

        state = json.loads(context.state_path.read_text(encoding="utf-8"))
        assert state["last_success_generated_at"] == "2026-06-06T12:03:01+08:00"

        history = load_history(context.history_path)
        assert len(history) == 1
        assert history[0].id == "20260606T120301"
        assert history[0].dynamic_count == 42
        assert history[0].since == "2026-05-30T12:03:01+08:00"


def test_pipeline_failure_does_not_update_history_or_state() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        context = _context(tmp)
        now = datetime(2026, 6, 6, 12, 3, 1, tzinfo=TZ)

        async def pipeline(*args, **kwargs) -> GeneratedFiles:
            raise RuntimeError("scrape failed")

        try:
            asyncio.run(generate_with_state(context, pipeline, lambda path: None, now=now))
        except RuntimeError:
            pass
        else:
            raise AssertionError("generate_with_state should propagate pipeline failure")

        assert not context.state_path.exists()
        assert load_history(context.history_path) == []


def test_copy_failure_does_not_update_history_or_state() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        context = _context(tmp)
        now = datetime(2026, 6, 6, 12, 3, 1, tzinfo=TZ)

        async def pipeline(
            config_path: Path,
            reports_dir: Path,
            since: datetime,
            until: datetime,
            report_id: str,
            emit,
        ) -> GeneratedFiles:
            return _files(tmp, report_id)

        def copy_richtext(path: Path) -> None:
            raise RuntimeError("clipboard unavailable")

        try:
            asyncio.run(generate_with_state(context, pipeline, copy_richtext, now=now))
        except RuntimeError:
            pass
        else:
            raise AssertionError("copy failure should propagate")

        assert not context.state_path.exists()
        assert load_history(context.history_path) == []


def test_find_chrome_executable_uses_first_existing_candidate() -> None:
    first = Path("C:/missing/chrome.exe")
    second = Path("C:/Program Files/Google/Chrome/Application/chrome.exe")

    found = find_chrome_executable(
        candidates=[first, second],
        exists=lambda path: path == second,
    )

    assert found == second


def test_find_edge_executable_uses_first_existing_candidate() -> None:
    first = Path("C:/missing/msedge.exe")
    second = Path("C:/Program Files/Microsoft/Edge/Application/msedge.exe")

    found = find_edge_executable(
        candidates=[first, second],
        exists=lambda path: path == second,
    )

    assert found == second


def test_find_chromium_browser_executable_falls_back_to_edge() -> None:
    chrome = Path("C:/missing/chrome.exe")
    edge = Path("C:/Program Files/Microsoft/Edge/Application/msedge.exe")

    found = find_chromium_browser_executable(
        chrome_candidates=[chrome],
        edge_candidates=[edge],
        exists=lambda path: path == edge,
    )

    assert found is not None
    assert found.name == "Microsoft Edge"
    assert found.path == edge


def main() -> None:
    test_missing_state_uses_seven_day_window()
    test_existing_state_uses_last_success_timestamp()
    test_configured_dynamic_start_overrides_state_window()
    test_missing_dynamic_start_is_autofilled_from_state()
    test_dynamic_start_and_job_time_are_written_in_china_timezone()
    test_success_copies_richtext_then_updates_history_and_state()
    test_pipeline_failure_does_not_update_history_or_state()
    test_copy_failure_does_not_update_history_or_state()
    test_find_chrome_executable_uses_first_existing_candidate()
    test_find_edge_executable_uses_first_existing_candidate()
    test_find_chromium_browser_executable_falls_back_to_edge()
    print("sidecar core tests passed")


if __name__ == "__main__":
    main()
