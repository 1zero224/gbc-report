"""独立 HTML 周报渲染器。

生成自包含的 HTML 页面，可直接在本地浏览器中打开浏览，
展示重点摘要、分类动态详情、媒体图片及转发来源。
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any

from jinja2 import Environment, FileSystemLoader

from src.classifier import ClassifiedDynamic
from src.parser import ParsedDynamic, PostDynamic, TextDynamic
from src.renderer._common import (
    CATEGORY_ORDER,
    build_link,
    build_member_subgroups,
    build_topic_groups,
    extract_text,
    find_template_dir,
    format_duration,
    format_timestamp,
    resolve_display_source,
)

logger = logging.getLogger(__name__)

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
    return _env


# ---------------------------------------------------------------------------
# 图片提取
# ---------------------------------------------------------------------------


def _extract_images(source: ParsedDynamic) -> list[str]:
    """提取动态中的图片 URL 列表。"""
    urls: list[str] = []
    if isinstance(source, TextDynamic):
        for m in source.media:
            if m.url:
                urls.append(m.url)
    elif isinstance(source, PostDynamic) and source.cover_url:
        urls.append(source.cover_url)
    return urls


# ---------------------------------------------------------------------------
# 条目构建
# ---------------------------------------------------------------------------


def _build_origin_data(origin: ParsedDynamic) -> dict[str, Any]:
    """将原动态构建为模板可用的数据字典。"""
    return {
        "summary": "",
        "content": extract_text(origin),
        "time": format_timestamp(origin.timestamp),
        "author": origin.user.uname,
        "url": build_link(origin),
        "images": _extract_images(origin),
    }


def _build_html_entries(
    dynamics: list[ClassifiedDynamic],
) -> dict[str, list[dict[str, Any]]]:
    """按分类聚合，构建含完整内容的条目数据。"""
    categories: dict[str, list[dict[str, Any]]] = {
        cat: [] for cat in CATEGORY_ORDER
    }
    included_ids: set[str] = {
        item.source.dynamic_id
        for item in dynamics
        if not item.excluded and item.source.dynamic_id
    }
    seen_display_ids: set[str] = set()
    for item in dynamics:
        if item.excluded:
            continue
        source = item.source
        display_source = resolve_display_source(source, included_ids)
        if display_source.dynamic_id:
            if display_source.dynamic_id in seen_display_ids:
                continue
            seen_display_ids.add(display_source.dynamic_id)

        is_video = isinstance(display_source, PostDynamic) and display_source.dynamic_type == 8
        images = _extract_images(display_source)
        title = (
            (display_source.title or "")
            if isinstance(display_source, PostDynamic)
            else ""
        )
        desc = (
            (display_source.description or "")
            if isinstance(display_source, PostDynamic)
            else ""
        )
        duration_text = (
            format_duration(display_source.duration)
            if is_video and getattr(display_source, "duration", 0) > 0
            else ""
        )

        entry: dict[str, Any] = {
            "summary": item.summary,
            "caption": " ".join((item.caption or "").split()),
            "is_video": is_video,
            "title": title,
            "desc": desc,
            "duration_text": duration_text,
            "cover_url": images[0] if images else "",
            "content": extract_text(display_source),
            "time": format_timestamp(source.timestamp),
            "author": display_source.user.uname,
            "url": build_link(display_source),
            "images": images,
            "origin": None,
            "member": item.member,
            "topic": (item.topic or "").strip(),
            "importance": item.importance,
            "likes": getattr(source, "likes", 0),
        }

        if item.label in categories:
            categories[item.label].append(entry)

    return categories


# ---------------------------------------------------------------------------
# 渲染
# ---------------------------------------------------------------------------


def render(
    dynamics: list[ClassifiedDynamic],
    highlights: list[str] | None = None,
    *,
    issue_title: str = "",
    reviewer: str = "",
    show_item_summary: bool = True,
    group_by_topic: bool = False,
) -> str:
    """将分类后的动态渲染为独立 HTML 页面。"""
    if not dynamics:
        logger.warning("无分类数据可供渲染")
        return ""

    entries = _build_html_entries(dynamics)
    date_now = datetime.now().strftime("%Y/%m")
    title = issue_title.strip() or f"刺刺周报 — {date_now}"

    active_categories: list[dict[str, Any]] = []
    for cat_name in CATEGORY_ORDER:
        items = entries[cat_name]
        if not items:
            continue

        if cat_name == "成员动态":
            subgroups = build_member_subgroups(items, sort_and_group=group_by_topic)
            active_categories.append({
                "name": cat_name,
                "member_groups": subgroups,
                "topic_groups": [],
                "entries": [],
            })
        else:
            active_categories.append({
                "name": cat_name,
                "topic_groups": build_topic_groups(items, group_by_topic=group_by_topic),
                "entries": items,
            })

    if not active_categories:
        logger.warning("所有动态均已剔除，无可渲染分类")
        return ""

    logger.info(
        "渲染 HTML 页面: 标题 %s, 有效分类 %d, highlights %d",
        title, len(active_categories), len(highlights or []),
    )

    template = _get_env().get_template("report.html.j2")
    return template.render(
        date_now=date_now,
        issue_title=title,
        reviewer=reviewer.strip(),
        show_item_summary=show_item_summary,
        categories=active_categories,
        highlights=highlights or [],
    )
