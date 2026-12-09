"""JSON-lines sidecar CLI for the Tauri desktop shell."""

from __future__ import annotations

import argparse
import asyncio
import math
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from src.classifier import Classifier
from src.clipboard import write_clipboard_html
from src.config import load_configs
from src.cookie_fetcher import fetch_bilibili_credentials
from src.renderer import Renderer, dump_classified_to_json
from src.scraper import Scraper
from src.manifest import fetch_manifest
from src.sidecar_credentials import save_credentials_to_yaml
from src.sidecar_core import (
    Emit,
    GeneratedFiles,
    GenerationContext,
    find_chromium_browser_executable,
    generate_with_state,
    load_history,
)
from src.sidecar_io import emit_json


class SidecarError(RuntimeError):
    """Readable sidecar error surfaced to the GUI."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


async def run_generation_pipeline(
    config_path: Path,
    reports_dir: Path,
    since: datetime,
    until: datetime,
    report_id: str,
    emit: Emit,
) -> GeneratedFiles:
    scraper_config, classifier_config = load_configs(str(config_path))
    if not scraper_config.host_uid:
        raise SidecarError("missing_uid", "请先填写 B 站 UID。")
    if not classifier_config.api_key:
        raise SidecarError("missing_api_key", "请先填写 API Key。")

    chrome_profile_dir = reports_dir.parent / "chrome_profile"
    browser = find_chromium_browser_executable()
    if not browser:
        raise SidecarError(
            "missing_browser",
            "未检测到 Google Chrome 或 Microsoft Edge。已填写 Cookie 时不会打开浏览器登录，"
            "但采集仍需要系统浏览器加载 B 站动态页。",
        )

    if not scraper_config.cookie:
        emit({
            "type": "progress",
            "phase": "auth",
            "message": f"未填写 Cookie，正在打开 {browser.name}。请登录 B 站后关闭浏览器窗口。",
        })
        try:
            creds = await fetch_bilibili_credentials(
                chrome_profile_dir,
                browser_executable_path=str(browser.path),
                browser_name=browser.name,
            )
        except Exception as exc:
            raise SidecarError("missing_cookie", str(exc)) from exc
        cookie = creds.get("cookie", "")
        if not cookie:
            raise SidecarError("missing_cookie", "未获取到 B 站 Cookie。请登录 B 站后关闭浏览器重试。")
        scraper_config = replace(
            scraper_config,
            cookie=cookie,
            user_agent=creds.get("user_agent") or scraper_config.user_agent,
        )
        save_credentials_to_yaml(config_path, scraper_config.cookie, scraper_config.user_agent, emit)

    lookback_days = max(1, math.ceil((until - since).total_seconds() / 86400))
    scraper_config = replace(
        scraper_config,
        chrome_profile_dir=str(chrome_profile_dir),
        browser_executable_path=str(browser.path),
        lookback_days=lookback_days,
        since_timestamp=int(since.timestamp()),
    )
    emit({
        "type": "progress",
        "phase": "scraping",
        "message": f"正在使用 {browser.name} 采集 B 站动态",
    })
    async with Scraper(scraper_config) as scraper:
        dynamics = await scraper.fetch_all()

    if not dynamics:
        raise SidecarError("no_dynamics", "未采集到符合时间范围的动态。")

    roast_sources: list[dict] = []
    if scraper_config.manifest_api_url and scraper_config.manifest_api_token:
        emit({"type": "progress", "phase": "manifest", "message": "正在读取 gbc_bot 已烤制推文作为本期背景"})
        try:
            manifest = await fetch_manifest(
                scraper_config.manifest_api_url,
                scraper_config.manifest_api_token,
                since,
                until,
            )
            roast_sources = manifest.get("roast_sources", [])
            emit({
                "type": "progress",
                "phase": "manifest",
                "message": f"已读取 {len(roast_sources)} 条烤推背景来源，不与单条 B 站动态绑定",
            })
        except Exception as exc:
            raise SidecarError("manifest_fetch_failed", str(exc)) from exc

    emit({
        "type": "progress",
        "phase": "classifying",
        "message": f"正在调用模型分类，共 {len(dynamics)} 条",
    })
    report = await Classifier(classifier_config).classify(dynamics, roast_sources=roast_sources)
    if not report.dynamics:
        raise SidecarError("classification_empty", "分类结果为空。")

    emit({
        "type": "progress",
        "phase": "rendering",
        "message": "正在渲染 Markdown、HTML 和富文本",
    })
    report_dir = reports_dir / report_id
    report_dir.mkdir(parents=True, exist_ok=True)
    json_path = report_dir / "classified_report.json"
    markdown_path = report_dir / f"gbc_report_{report_id}.md"
    html_path = report_dir / f"gbc_report_{report_id}.html"
    richtext_path = report_dir / f"gbc_report_{report_id}.richtext"

    dump_classified_to_json(report, str(json_path))
    renderer = Renderer()
    _write_required_text(
        markdown_path,
        renderer.render(report.dynamics, report.highlights),
        "Markdown",
    )
    _write_required_text(
        html_path,
        renderer.render_html(report.dynamics, report.highlights),
        "HTML",
    )
    _write_required_text(
        richtext_path,
        renderer.render_richtext(report.dynamics, report.highlights),
        "富文本",
    )

    return GeneratedFiles(
        dynamic_count=len(report.dynamics),
        report_dir=report_dir,
        markdown_path=markdown_path,
        html_path=html_path,
        richtext_path=richtext_path,
        json_path=json_path,
    )


def copy_richtext_file(path: Path) -> None:
    if not path.is_file():
        raise SidecarError("missing_richtext", f"富文本文件不存在: {path}")
    content = path.read_text(encoding="utf-8")
    if not content.strip():
        raise SidecarError("empty_richtext", f"富文本文件为空: {path}")
    write_clipboard_html(content)


def _write_required_text(path: Path, content: str, label: str) -> None:
    if not content:
        raise SidecarError("render_empty", f"{label} 渲染结果为空。")
    path.write_text(content, encoding="utf-8")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="GBC Report desktop sidecar")
    sub = parser.add_subparsers(dest="command", required=True)

    generate = sub.add_parser("generate", help="生成周报并复制富文本")
    generate.add_argument("--config", required=True)
    generate.add_argument("--state", required=True)
    generate.add_argument("--history", required=True)
    generate.add_argument("--reports-dir", required=True)

    copy = sub.add_parser("copy-richtext", help="复制历史富文本到剪贴板")
    copy.add_argument("--richtext", required=True)

    history = sub.add_parser("list-history", help="输出历史记录")
    history.add_argument("--history", required=True)

    sub.add_parser("check-chrome", help="检测系统浏览器")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "generate":
            context = GenerationContext(
                config_path=Path(args.config),
                state_path=Path(args.state),
                history_path=Path(args.history),
                reports_dir=Path(args.reports_dir),
            )
            record = asyncio.run(
                generate_with_state(
                    context,
                    run_generation_pipeline,
                    copy_richtext_file,
                    emit=emit_json,
                ),
            )
            emit_json({"type": "success", **record.to_json()})
            return

        if args.command == "copy-richtext":
            copy_richtext_file(Path(args.richtext))
            emit_json({"type": "success", "message": "富文本已复制到剪贴板"})
            return

        if args.command == "list-history":
            items = [record.to_json() for record in load_history(Path(args.history))]
            emit_json({"type": "history", "items": items})
            return

        if args.command == "check-chrome":
            browser = find_chromium_browser_executable()
            if not browser:
                raise SidecarError("missing_browser", "未检测到 Google Chrome 或 Microsoft Edge。")
            emit_json({"type": "success", "name": browser.name, "path": str(browser.path)})
            return

        parser.error(f"unknown command: {args.command}")

    except SidecarError as exc:
        emit_json({"type": "error", "code": exc.code, "message": exc.message})
        raise SystemExit(1) from exc
    except Exception as exc:
        emit_json({"type": "error", "code": "unexpected_error", "message": str(exc)})
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
