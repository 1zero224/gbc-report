"""Sidecar generation pipeline behavior tests."""

from __future__ import annotations

import asyncio
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import src.sidecar as sidecar
from src.sidecar_core import BrowserExecutable

from datetime import datetime


class _FakeScraper:
    captured_config = None

    def __init__(self, config) -> None:
        _FakeScraper.captured_config = config

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args) -> None:
        return None

    async def fetch_all(self):
        raise sidecar.SidecarError("stop_after_auth", "stop")


class _StopAfterScraper:
    captured_config = None

    def __init__(self, config) -> None:
        _StopAfterScraper.captured_config = config

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args) -> None:
        return None

    async def fetch_all(self):
        raise sidecar.SidecarError("stop_after_scraper", "stop")


def _write_config(path: Path) -> None:
    path.write_text(
        "\n".join([
            "scraper:",
            "  host_uid: '123456'",
            "  cookie: ''",
            "classifier:",
            "  api_key: 'test-key'",
            "  api_base_url: 'https://example.invalid/v1'",
            "  model: 'mimo-v2.5'",
        ]),
        encoding="utf-8",
    )


def _write_config_with_cookie(path: Path) -> None:
    path.write_text(
        "\n".join([
            "scraper:",
            "  host_uid: '123456'",
            "  cookie: 'SESSDATA=manual; bili_jct=manual; buvid3=manual; DedeUserID=manual'",
            "classifier:",
            "  api_key: 'test-key'",
            "  api_base_url: 'https://example.invalid/v1'",
            "  model: 'mimo-v2.5'",
        ]),
        encoding="utf-8",
    )


async def _fake_fetch_credentials(
    profile_dir: Path,
    *,
    browser_executable_path: str = "",
    browser_name: str = "",
) -> dict[str, str]:
    assert profile_dir.name == "chrome_profile"
    assert browser_executable_path
    assert browser_name
    return {
        "cookie": "SESSDATA=a; bili_jct=b; buvid3=c; DedeUserID=d",
        "user_agent": "Fake UA",
    }


async def _run_until_auth(config: Path, root: Path, events: list[dict[str, object]]) -> None:
    try:
        await sidecar.run_generation_pipeline(
            config,
            root / "reports",
            datetime.fromisoformat("2026-06-01T00:00:00+08:00"),
            datetime.fromisoformat("2026-06-06T00:00:00+08:00"),
            "20260606T000000",
            events.append,
        )
    except sidecar.SidecarError as exc:
        assert exc.code == "stop_after_auth"
        return
    raise AssertionError("fake scraper should stop after auth")


def test_generation_fetches_and_persists_cookie_when_config_cookie_is_empty() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        config = tmp / "config.yaml"
        _write_config(config)
        events: list[dict[str, object]] = []

        original_browser = sidecar.find_chromium_browser_executable
        original_fetch = sidecar.fetch_bilibili_credentials
        original_scraper = sidecar.Scraper
        try:
            sidecar.find_chromium_browser_executable = lambda: BrowserExecutable(  # type: ignore[assignment]
                "Google Chrome",
                Path("C:/Chrome/chrome.exe"),
            )
            sidecar.fetch_bilibili_credentials = _fake_fetch_credentials  # type: ignore[assignment]
            sidecar.Scraper = _FakeScraper  # type: ignore[assignment]
            asyncio.run(_run_until_auth(config, tmp, events))
        finally:
            sidecar.find_chromium_browser_executable = original_browser  # type: ignore[assignment]
            sidecar.fetch_bilibili_credentials = original_fetch  # type: ignore[assignment]
            sidecar.Scraper = original_scraper  # type: ignore[assignment]

        saved = config.read_text(encoding="utf-8")
        assert "SESSDATA=a; bili_jct=b; buvid3=c; DedeUserID=d" in saved
        assert "Fake UA" in saved
        assert _FakeScraper.captured_config.cookie.startswith("SESSDATA=a")
        assert _FakeScraper.captured_config.chrome_profile_dir == str(tmp / "chrome_profile")
        assert _FakeScraper.captured_config.browser_executable_path == "C:\\Chrome\\chrome.exe"
        assert any("正在打开 Google Chrome" in str(event.get("message", "")) for event in events)
        assert any("已获取并保存" in str(event.get("message", "")) for event in events)


def test_generation_with_configured_cookie_does_not_require_chrome_precheck() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        config = tmp / "config.yaml"
        _write_config_with_cookie(config)
        events: list[dict[str, object]] = []

        original_browser = sidecar.find_chromium_browser_executable
        original_scraper = sidecar.Scraper
        try:
            sidecar.find_chromium_browser_executable = lambda: BrowserExecutable(  # type: ignore[assignment]
                "Microsoft Edge",
                Path("C:/Program Files/Microsoft/Edge/Application/msedge.exe"),
            )
            sidecar.Scraper = _StopAfterScraper  # type: ignore[assignment]
            try:
                asyncio.run(
                    sidecar.run_generation_pipeline(
                        config,
                        tmp / "reports",
                        datetime.fromisoformat("2026-06-01T00:00:00+08:00"),
                        datetime.fromisoformat("2026-06-06T00:00:00+08:00"),
                        "20260606T000000",
                        events.append,
                    ),
                )
            except sidecar.SidecarError as exc:
                assert exc.code == "stop_after_scraper"
            else:
                raise AssertionError("fake scraper should stop the pipeline")
        finally:
            sidecar.find_chromium_browser_executable = original_browser  # type: ignore[assignment]
            sidecar.Scraper = original_scraper  # type: ignore[assignment]

        assert _StopAfterScraper.captured_config is not None
        assert _StopAfterScraper.captured_config.cookie.startswith("SESSDATA=manual")
        assert _StopAfterScraper.captured_config.browser_executable_path.endswith("msedge.exe")
        assert not any("正在打开 Chrome" in str(event.get("message", "")) for event in events)


def main() -> None:
    test_generation_fetches_and_persists_cookie_when_config_cookie_is_empty()
    test_generation_with_configured_cookie_does_not_require_chrome_precheck()
    print("sidecar generation tests passed")


if __name__ == "__main__":
    main()
