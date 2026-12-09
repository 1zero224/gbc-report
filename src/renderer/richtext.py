"""富文本渲染器（剪贴板兼容格式）。

基于 Jinja2 模板 ``report.richtext.j2`` 将分类后的动态数据
渲染为 Windows 剪贴板 CF_HTML 格式，可直接粘贴到飞书 / 钉钉
等富文本编辑器。
"""

from __future__ import annotations

import html as html_mod
import json
import logging
from datetime import datetime
from typing import Any

from jinja2 import Environment, FileSystemLoader

from src.classifier import ClassifiedDynamic
from src.parser import ParsedDynamic, PostDynamic, TextDynamic
from src.renderer._common import (
    CATEGORY_ORDER,
    build_entries,
    build_link,
    build_member_subgroups,
    build_topic_groups,
    extract_text,
    find_template_dir,
    format_duration,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 剪贴板常量
# ---------------------------------------------------------------------------

_BADGE_DEFAULTS: dict[str, Any] = {
    "text": "",
    "text_color": "",
    "text_color_night": "",
    "bg_color": "",
    "bg_color_night": "",
    "border_color": "",
    "border_color_night": "",
    "bg_style": 0,
    "bg_alpha": 0,
    "bg_alpha_night": 0,
    "head_icon": "",
    "head_icon_local": 0,
}

_PLAY_ICON_URL = (
    "https://i0.hdslb.com/bfs/feed-admin/"
    "2269afa7897830b397797ebe5f032b899b405c67.png"
)

_FRAGMENT_START = "<!--StartFragment-->"
_FRAGMENT_END = "<!--EndFragment-->"

# ---------------------------------------------------------------------------
# Jinja2 环境（单例）
# ---------------------------------------------------------------------------

_env: Environment | None = None


def _get_env() -> Environment:
    global _env
    if _env is None:
        template_dir = find_template_dir()
        _env = Environment(
            loader=FileSystemLoader(str(template_dir)),
            trim_blocks=True,
            lstrip_blocks=True,
        )
        _env.autoescape = False
    return _env


# ---------------------------------------------------------------------------
# Card info JSON 构建
# ---------------------------------------------------------------------------


def _build_opus_card_json(item: ClassifiedDynamic) -> str:
    """构建 Opus 卡片（图文/文章）的 ``data-info`` JSON 字符串。"""
    source = item.source
    pics: list[dict[str, Any]] = []
    if isinstance(source, TextDynamic):
        for m in source.media:
            if m.url:
                pics.append({
                    "url": m.url,
                    "width": m.width or 946,
                    "height": m.height or 1102,
                    "size": 0,
                })
    elif isinstance(source, PostDynamic) and source.cover_url:
        pics.append({
            "url": source.cover_url,
            "width": 946,
            "height": 1102,
            "size": 0,
        })

    return json.dumps({
        "opus_id": source.dynamic_id,
        "title": extract_text(source)[:30],
        "content": extract_text(source),
        "jump_url": build_link(source),
        "publish_text": "",
        "view": "",
        "reply": "",
        "badge": "动态",
        "card_type": "opus",
        "author_name": source.user.uname or "",
        "link_show_text": f"{source.user.uname}的动态" if source.user.uname else "",
        "pics": pics,
        "is_only_fans": False,
        "card_badge": {"icon_badge": {"icon_bg_url": "", "text": "动态"}},
    }, ensure_ascii=False)


def _build_video_card_json(item: ClassifiedDynamic) -> str:
    """构建视频卡片的 ``data-info`` JSON 字符串。"""
    source = item.source
    assert isinstance(source, PostDynamic)

    return json.dumps({
        "avid": str(source.aid) if source.aid else "",
        "cid": "",
        "epid": "0",
        "ssid": "0",
        "bvid": source.bvid,
        "cover": source.cover_url,
        "uri": "",
        "jump_url": build_link(source),
        "title": source.title or "",
        "desc": source.description or source.title or "",
        "stat_infos": [
            {"text": "", "count": "", "type": 1},
            {"text": "", "count": "", "type": 2},
        ],
        "badge": dict(_BADGE_DEFAULTS),
        "media_type": 1,
        "is_only_fans": False,
        "video_ts": {
            "start_time": "0",
            "start_time_text": "",
            "start_icon": "",
            "duration": str(source.duration),
            "duration_text": format_duration(source.duration),
        },
        "play_icon": _PLAY_ICON_URL,
        "card_type": "video",
        "dimension": {
            "height": "1080",
            "width": "1920",
            "rotate": "0",
            "force_horizontal": True,
        },
    }, ensure_ascii=False)


# ---------------------------------------------------------------------------
# 卡片 HTML 构建
# ---------------------------------------------------------------------------


def _build_card_html(item: ClassifiedDynamic) -> str:
    """构建单条动态的卡片 HTML 片段。"""
    source = item.source
    if isinstance(source, PostDynamic) and source.dynamic_type == 8:
        card_type = "video-card"
        info_json = _build_video_card_json(item)
    else:
        card_type = "opus-card"
        info_json = _build_opus_card_json(item)

    escaped = html_mod.escape(info_json, quote=True)
    return (
        f'  <div data-eva3-scoped="" data-status="loaded"'
        f' data-info="{escaped}"'
        f' data-type="{card_type}"'
        f' class="eva3-{card_type}"></div>'
    )


def _build_origin_card_html(origin: ParsedDynamic) -> str:
    """为转发来源构建卡片 HTML（无分类信息）。"""
    wrapper = ClassifiedDynamic(label="其它", reasoning="", summary="", source=origin)
    return _build_card_html(wrapper)


def _build_html_entry(
    entry: dict[str, Any],
    *,
    show_item_summary: bool = False,
) -> dict[str, str]:
    """为单条 entry 构建 HTML 卡片（含可选导读摘要与原动态卡片）。"""
    result: dict[str, str] = {"card_html": _build_card_html(entry["_source"])}
    caption_html = ""
    if show_item_summary and entry.get("needs_caption") and entry.get("summary"):
        escaped_summary = html_mod.escape(str(entry["summary"]))
        caption_html = f'<p data-eva3-scoped=""><span data-eva3-scoped="">{escaped_summary}</span></p>'
    result["caption_html"] = caption_html
    provenance: list[str] = []
    for match in entry.get("provenance_matches", []):
        author = match.get("author", {}) if isinstance(match, dict) else {}
        reposter = match.get("reposter", {}) if isinstance(match, dict) else {}
        url = html_mod.escape(str(match.get("tweet_url", "")), quote=True)
        label = html_mod.escape(
            f"@{author.get('screen_name', '')} · {match.get('tweet_id', '')}",
        )
        repost_text = (
            f"（由 @{html_mod.escape(str(reposter.get('screen_name', '')))} 转推）"
            if reposter.get("screen_name")
            else ""
        )
        if url:
            provenance.append(
                f'<p data-eva3-scoped="">来源推文：<a href="{url}">{label}</a>{repost_text}</p>',
            )
    result["provenance_html"] = "".join(provenance)
    origin = entry.get("_origin_source")
    if origin is not None:
        result["origin_card_html"] = _build_origin_card_html(origin)
    else:
        result["origin_card_html"] = ""
    return result


# ---------------------------------------------------------------------------
# 剪贴板包装
# ---------------------------------------------------------------------------


def _wrap_clipboard_richtext(fragment_body: str) -> str:
    """将片段内容包装为 Windows 剪贴板 CF_HTML 格式。"""
    fragment = (
        _FRAGMENT_START + "\r\n"
        + fragment_body + "\r\n"
        + _FRAGMENT_END
    )

    html_doc = (
        "<html>\r\n"
        "<body>\r\n"
        + fragment + "\r\n"
        "</body>\r\n"
        "</html>"
    )

    placeholder_header = (
        "Version:0.9\r\n"
        "StartHTML:0000000000\r\n"
        "EndHTML:0000000000\r\n"
        "StartFragment:0000000000\r\n"
        "EndFragment:0000000000\r\n"
    )
    full = (placeholder_header + html_doc).encode("utf-8")

    start_html = full.find(b"<html>")
    end_html = len(full)
    start_fragment = full.find(
        _FRAGMENT_START.encode("utf-8")
    ) + len(_FRAGMENT_START.encode("utf-8")) + 2
    end_fragment = full.find(_FRAGMENT_END.encode("utf-8"))

    header = (
        "Version:0.9\r\n"
        f"StartHTML:{start_html:010d}\r\n"
        f"EndHTML:{end_html:010d}\r\n"
        f"StartFragment:{start_fragment:010d}\r\n"
        f"EndFragment:{end_fragment:010d}\r\n"
    )
    return header + html_doc


# ---------------------------------------------------------------------------
# 渲染
# ---------------------------------------------------------------------------


def render(
    dynamics: list[ClassifiedDynamic],
    highlights: list[str] | None = None,
    *,
    issue_title: str = "",
    reviewer: str = "",
    show_item_summary: bool = False,
    group_by_topic: bool = False,
) -> str:
    """将分类后的动态渲染为剪贴板兼容富文本。"""
    if not dynamics:
        logger.warning("无分类数据可供渲染")
        return ""

    entries = build_entries(dynamics)
    date_now = datetime.now().strftime("%Y/%m")
    title = issue_title.strip() or f"刺刺周报—{date_now} 第*期"

    cat_entries: list[dict[str, Any]] = []
    for cat_name in CATEGORY_ORDER:
        items = entries[cat_name]
        if not items:
            continue

        if cat_name == "成员动态":
            subgroups = build_member_subgroups(items, sort_and_group=group_by_topic)
            member_groups: list[dict[str, Any]] = []
            for sg in subgroups:
                day_groups = [
                    {
                        "label": dg["label"],
                        "entries": [
                            _build_html_entry(entry, show_item_summary=show_item_summary)
                            for entry in dg["entries"]
                        ],
                    }
                    for dg in sg.get("day_groups", [{"label": "", "entries": sg["entries"]}])
                ]
                member_groups.append({
                    "member": sg["member"],
                    "entries": [
                        _build_html_entry(entry, show_item_summary=show_item_summary)
                        for entry in sg["entries"]
                    ],
                    "day_groups": day_groups,
                })
            cat_entries.append({
                "name": cat_name,
                "member_groups": member_groups,
                "topic_groups": [],
            })
        else:
            raw_topic_groups = build_topic_groups(items, group_by_topic=group_by_topic)
            topic_groups = [
                {
                    "topic": tg["topic"],
                    "entries": [
                        _build_html_entry(entry, show_item_summary=show_item_summary)
                        for entry in tg["entries"]
                    ],
                }
                for tg in raw_topic_groups
            ]
            cat_entries.append({
                "name": cat_name,
                "topic_groups": topic_groups,
                "entries": [
                    _build_html_entry(entry, show_item_summary=show_item_summary)
                    for entry in items
                ],
            })

    if not cat_entries:
        logger.warning("所有动态均已剔除，无可渲染分类")
        return ""

    logger.info(
        "渲染 Richtext: 标题 %s, 有效分类 %d, highlights %d",
        title, len(cat_entries), len(highlights or []),
    )

    template = _get_env().get_template("report.richtext.j2")
    fragment_body = template.render(
        date_now=date_now,
        issue_title=title,
        reviewer=reviewer.strip(),
        categories=cat_entries,
        highlights=highlights or [],
    )

    return _wrap_clipboard_richtext(fragment_body)
