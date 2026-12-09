"""JSON-lines sidecar CLI for the Tauri desktop shell."""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import math
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from src.classifier import Classifier
from src.clipboard import write_clipboard_html
from src.config import load_configs, load_report_config
from src.cookie_fetcher import fetch_bilibili_credentials
from src.parser import PostDynamic
from src.renderer import Renderer, dump_classified_to_json, load_classified_from_json
from src.scraper import Scraper
from src.sidecar_credentials import save_credentials_to_yaml
from src.sidecar_core import (
    HIGH_OVERLAP_THRESHOLD,
    Emit,
    GeneratedFiles,
    GenerationContext,
    build_preflight_summary,
    compute_next_issue_title,
    find_chromium_browser_executable,
    format_for_display,
    generate_with_state,
    load_history,
    load_published_ids,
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
    report_config = load_report_config(str(config_path))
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
        window_incomplete = bool(getattr(scraper, "last_fetch_incomplete", False))
        window_warning = str(getattr(scraper, "last_fetch_warning", "") or "")

    if not dynamics:
        raise SidecarError("no_dynamics", "未采集到符合时间范围的动态。")

    total_scraped = len(dynamics)
    scraped_video_count = sum(
        1 for d in dynamics
        if isinstance(d, PostDynamic) and d.dynamic_type == 8
    )
    scraped_article_count = sum(
        1 for d in dynamics
        if isinstance(d, PostDynamic) and d.dynamic_type == 64
    )
    ts_values = [d.timestamp for d in dynamics if d.timestamp > 0]
    actual_oldest = (
        datetime.fromtimestamp(min(ts_values)).strftime("%Y-%m-%d %H:%M")
        if ts_values
        else ""
    )
    actual_newest = (
        datetime.fromtimestamp(max(ts_values)).strftime("%Y-%m-%d %H:%M")
        if ts_values
        else ""
    )
    if window_incomplete and window_warning:
        emit({"type": "progress", "phase": "preflight", "message": f"警告：{window_warning}"})

    # ---- 历史去重与上期重合度门禁 ----
    state_path = reports_dir.parent / "state.json"
    history_path = reports_dir.parent / "history.json"
    published_ids, published_bvids, last_report_ids = load_published_ids(state_path)

    overlap_ratio = 0.0
    if last_report_ids and dynamics:
        overlap_hits = sum(1 for d in dynamics if d.dynamic_id in last_report_ids)
        overlap_ratio = overlap_hits / len(dynamics)

    deduped_dynamics = []
    deduped_count = 0
    for d in dynamics:
        bvid = d.bvid if isinstance(d, PostDynamic) else ""
        if (d.dynamic_id and d.dynamic_id in published_ids) or (bvid and bvid in published_bvids):
            deduped_count += 1
            continue
        deduped_dynamics.append(d)

    if deduped_count > 0:
        emit({
            "type": "progress",
            "phase": "preflight",
            "message": f"已自动去重 {deduped_count} 条历史已发布动态（剩余 {len(deduped_dynamics)} 条）",
        })

    if report_config.strict_preflight and overlap_ratio >= HIGH_OVERLAP_THRESHOLD and not deduped_dynamics:
        raise SidecarError(
            "high_overlap",
            f"本次采集的 {total_scraped} 条动态与上一期重合度达 {overlap_ratio * 100:.0f}% 且无新增动态，已拦截以避免整期重复发布。请检查“动态开始时间”配置。",
        )

    dynamics = deduped_dynamics
    if not dynamics:
        raise SidecarError("no_new_dynamics", "采集到的动态均已在往期周报中发布，本次无新增动态。")

    emit({
        "type": "progress",
        "phase": "classifying",
        "message": f"正在调用模型分类，共 {len(dynamics)} 条",
    })
    report_date = until.strftime("%Y-%m-%d")
    report = await Classifier(classifier_config).classify(
        dynamics,
        report_date=report_date,
    )
    if not report.dynamics:
        raise SidecarError("classification_empty", "分类结果为空。")

    failed_count = report.failed_count or sum(
        1 for c in report.dynamics if c.reasoning == "该动态分类失败"
    )
    failure_ratio = failed_count / len(report.dynamics)
    if failed_count > 0 and failure_ratio >= 0.3:
        sample = report.error_samples[0] if report.error_samples else "请查看日志"
        raise SidecarError(
            "classification_mostly_failed",
            f"模型分类大面积失败（{failed_count}/{len(report.dynamics)} 条失败，占比 {failure_ratio * 100:.0f}%），"
            f"已中止生成以免污染周报与去重记录。API 报错：{sample}。请检查中转站/模型可用性或切换接口后重试。",
        )

    active_dynamics = [c for c in report.dynamics if not c.excluded]
    excluded_count = len(report.dynamics) - len(active_dynamics)
    # 若全部被标剔除，兜底保留以防渲染为空
    if not active_dynamics:
        for c in report.dynamics:
            c.excluded = False
        active_dynamics = list(report.dynamics)
        excluded_count = 0

    video_count = sum(
        1 for c in active_dynamics
        if isinstance(c.source, PostDynamic) and c.source.dynamic_type == 8
    )
    article_count = sum(
        1 for c in active_dynamics
        if isinstance(c.source, PostDynamic) and c.source.dynamic_type == 64
    )
    issue_title = compute_next_issue_title(history_path, until)
    preflight = build_preflight_summary(
        total_scraped=total_scraped,
        deduped_count=deduped_count,
        overlap_ratio=overlap_ratio,
        window_incomplete=window_incomplete,
        window_warning=window_warning,
        total_included=len(active_dynamics),
        excluded_count=excluded_count,
        video_count=video_count,
        article_count=article_count,
        scraped_video_count=scraped_video_count,
        scraped_article_count=scraped_article_count,
        window_since=format_for_display(since),
        window_until=format_for_display(until),
        actual_oldest=actual_oldest,
        actual_newest=actual_newest,
        failed_count=failed_count,
        error_samples=report.error_samples,
    )
    usage_dict = report.usage.model_dump()
    preflight["usage"] = usage_dict
    report.preflight = preflight
    report.issue_title = issue_title
    report.reviewer = report_config.reviewer
    report.show_item_summary = report_config.show_item_summary
    report.group_by_topic = report_config.group_by_topic

    u = report.usage
    usage_parts = [
        f"主模型 {u.llm_calls} 次（输入 {u.llm_input_tokens:,} / 缓存 {u.llm_cached_tokens:,} / 输出 {u.llm_output_tokens:,}"
        + (f" / 思考 {u.llm_thinking_tokens:,}" if u.llm_thinking_tokens else "")
        + "）"
    ]
    if u.jev_calls > 0:
        usage_parts.append(
            f"Jev {u.jev_calls} 次（输入 {u.jev_input_tokens:,} / 直出 {u.jev_routed_direct} 条 / 转主模型 {u.jev_escalated_llm} 条）"
        )
    if u.elapsed_seconds > 0:
        usage_parts.append(f"耗时 {u.elapsed_seconds:.1f}s")
    emit({
        "type": "progress",
        "phase": "usage",
        "message": "模型用量：" + "，".join(usage_parts),
    })

    for warn in preflight.get("warnings", []):
        emit({"type": "progress", "phase": "preflight", "message": f"质检提醒：{warn}"})

    emit({
        "type": "progress",
        "phase": "rendering",
        "message": f"正在渲染 {issue_title}（收录 {len(active_dynamics)} 条，建议剔除 {excluded_count} 条）",
    })
    report_dir = reports_dir / report_id
    report_dir.mkdir(parents=True, exist_ok=True)
    json_path = report_dir / "classified_report.json"
    markdown_path = report_dir / f"gbc_report_{report_id}.md"
    html_path = report_dir / f"gbc_report_{report_id}.html"
    richtext_path = report_dir / f"gbc_report_{report_id}.richtext"

    dump_classified_to_json(report, str(json_path))
    _render_all_outputs(
        report,
        markdown_path=markdown_path,
        html_path=html_path,
        richtext_path=richtext_path,
    )

    pub_dyn_ids = tuple(c.source.dynamic_id for c in active_dynamics if c.source.dynamic_id)
    pub_bvids = tuple(
        c.source.bvid for c in active_dynamics
        if isinstance(c.source, PostDynamic) and c.source.bvid
    )

    return GeneratedFiles(
        dynamic_count=len(active_dynamics),
        report_dir=report_dir,
        markdown_path=markdown_path,
        html_path=html_path,
        richtext_path=richtext_path,
        json_path=json_path,
        window_incomplete=window_incomplete,
        published_dynamic_ids=pub_dyn_ids,
        published_bvids=pub_bvids,
        preflight_warnings=tuple(preflight.get("warnings", [])),
    )


def _render_all_outputs(
    report,
    *,
    markdown_path: Path,
    html_path: Path,
    richtext_path: Path,
) -> None:
    renderer = Renderer()
    _write_required_text(
        markdown_path,
        renderer.render(
            report.dynamics,
            report.highlights,
            issue_title=report.issue_title,
            reviewer=report.reviewer,
            show_item_summary=report.show_item_summary,
            group_by_topic=report.group_by_topic,
        ),
        "Markdown",
    )
    _write_required_text(
        html_path,
        renderer.render_html(
            report.dynamics,
            report.highlights,
            issue_title=report.issue_title,
            reviewer=report.reviewer,
            show_item_summary=report.show_item_summary,
            group_by_topic=report.group_by_topic,
        ),
        "HTML",
    )
    _write_required_text(
        richtext_path,
        renderer.render_richtext(
            report.dynamics,
            report.highlights,
            issue_title=report.issue_title,
            reviewer=report.reviewer,
            show_item_summary=report.show_item_summary,
            group_by_topic=report.group_by_topic,
        ),
        "富文本",
    )


def apply_review_and_rerender(
    json_path: Path,
    payload: dict,
    *,
    markdown_path: Path,
    html_path: Path,
    richtext_path: Path,
    copy_to_clipboard: bool = False,
) -> dict:
    """将审校面板修改应用到 classified_report.json，并重新渲染全部输出。"""
    if not json_path.is_file():
        raise SidecarError("missing_report_json", f"分类报告 JSON 不存在: {json_path}")

    report = load_classified_from_json(str(json_path))

    if isinstance(payload.get("highlights"), list):
        report.highlights = [str(x).strip() for x in payload["highlights"] if str(x).strip()][:5]
    if "issue_title" in payload:
        report.issue_title = str(payload.get("issue_title") or "").strip()
    if "reviewer" in payload:
        report.reviewer = str(payload.get("reviewer") or "").strip()
    if "show_item_summary" in payload:
        report.show_item_summary = bool(payload.get("show_item_summary"))
    if "group_by_topic" in payload:
        report.group_by_topic = bool(payload.get("group_by_topic"))

    updates_by_id: dict[str, dict] = {}
    for entry in payload.get("items", []):
        if isinstance(entry, dict) and entry.get("dynamic_id"):
            updates_by_id[str(entry["dynamic_id"])] = entry

    valid_labels = {"本周日程", "刺团情报", "动画情报", "周边情报", "成员动态", "其它"}
    valid_members = {"综合", "理名", "夕莉", "朱李", "美怜", "凪都"}

    for item in report.dynamics:
        upd = updates_by_id.get(item.source.dynamic_id)
        if not upd:
            continue
        if "label" in upd and str(upd["label"]) in valid_labels:
            item.label = str(upd["label"])  # type: ignore[assignment]
        if item.label == "成员动态":
            member = str(upd.get("member", item.member) or "综合")
            item.member = member if member in valid_members else "综合"
        else:
            item.member = ""
        if "topic" in upd:
            item.topic = str(upd.get("topic") or "").strip()[:30]
        if "summary" in upd:
            item.summary = str(upd.get("summary") or "").strip()
        if "caption" in upd:
            item.caption = str(upd.get("caption") or "").strip()[:60]
        if "excluded" in upd:
            item.excluded = bool(upd.get("excluded"))
        if "exclude_reason" in upd:
            item.exclude_reason = str(upd.get("exclude_reason") or "").strip()[:60]

    active_count = sum(1 for c in report.dynamics if not c.excluded)
    if active_count == 0:
        raise SidecarError("all_excluded", "不能剔除所有条目，至少需保留 1 条动态。")

    dump_classified_to_json(report, str(json_path))
    _render_all_outputs(
        report,
        markdown_path=markdown_path,
        html_path=html_path,
        richtext_path=richtext_path,
    )
    if copy_to_clipboard:
        copy_richtext_file(richtext_path)

    return {
        "active_count": active_count,
        "excluded_count": len(report.dynamics) - active_count,
        "copied": copy_to_clipboard,
    }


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

    generate = sub.add_parser("generate", help="生成周报并可选复制富文本")
    generate.add_argument("--config", required=True)
    generate.add_argument("--state", required=True)
    generate.add_argument("--history", required=True)
    generate.add_argument("--reports-dir", required=True)
    generate.add_argument("--no-copy", action="store_true", help="生成后不自动写入剪贴板（交由审校页确认后复制）")

    copy = sub.add_parser("copy-richtext", help="复制历史富文本到剪贴板")
    copy.add_argument("--richtext", required=True)

    history = sub.add_parser("list-history", help="输出历史记录")
    history.add_argument("--history", required=True)

    load_rep = sub.add_parser("load-report", help="加载分类报告 JSON 供审校面板使用")
    load_rep.add_argument("--json", required=True)

    save_rev = sub.add_parser("save-review", help="保存审校修改并重新渲染周报")
    save_rev.add_argument("--json", required=True)
    save_rev.add_argument("--markdown", required=True)
    save_rev.add_argument("--html", required=True)
    save_rev.add_argument("--richtext", required=True)
    save_rev.add_argument("--payload-b64", default="")
    save_rev.add_argument("--review-file", default="")
    save_rev.add_argument("--copy", action="store_true")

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
            copy_cb = (lambda _path: None) if args.no_copy else copy_richtext_file
            record = asyncio.run(
                generate_with_state(
                    context,
                    run_generation_pipeline,
                    copy_cb,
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

        if args.command == "load-report":
            report_path = Path(args.json)
            if not report_path.is_file():
                raise SidecarError("missing_report_json", f"分类报告 JSON 不存在: {report_path}")
            report = load_classified_from_json(str(report_path))
            emit_json({
                "type": "report",
                "data": {
                    "highlights": report.highlights,
                    "preflight": report.preflight,
                    "issue_title": report.issue_title,
                    "reviewer": report.reviewer,
                    "show_item_summary": report.show_item_summary,
                    "group_by_topic": report.group_by_topic,
                    "dynamics": [c.model_dump(exclude_none=True) for c in report.dynamics],
                },
            })
            return

        if args.command == "save-review":
            if args.review_file:
                raw_payload = Path(args.review_file).read_text(encoding="utf-8")
            elif args.payload_b64:
                raw_payload = base64.b64decode(args.payload_b64).decode("utf-8")
            else:
                raise SidecarError("missing_review_payload", "缺少审校修改数据。")
            payload = json.loads(raw_payload)
            result = apply_review_and_rerender(
                Path(args.json),
                payload,
                markdown_path=Path(args.markdown),
                html_path=Path(args.html),
                richtext_path=Path(args.richtext),
                copy_to_clipboard=bool(args.copy),
            )
            msg = (
                f"审校已保存并重新渲染（收录 {result['active_count']} 条），富文本已复制到剪贴板"
                if result["copied"]
                else f"审校已保存并重新渲染（收录 {result['active_count']} 条）"
            )
            emit_json({"type": "success", "message": msg, **result})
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
