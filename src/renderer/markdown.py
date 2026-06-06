"""Markdown 渲染器。

基于 Jinja2 模板 ``report.md.j2`` 将分类后的动态数据
聚合、格式化并输出为结构化 Markdown 周报。
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any

from jinja2 import Environment, FileSystemLoader

from src.classifier import ClassifiedDynamic
from src.renderer._common import (
    CATEGORY_ORDER,
    build_entries,
    build_member_subgroups,
    find_template_dir,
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
# 渲染
# ---------------------------------------------------------------------------


def render(
    dynamics: list[ClassifiedDynamic],
    highlights: list[str] | None = None,
) -> str:
    """将分类后的动态渲染为 Markdown 周报。

    Args:
        dynamics: 带分类标签的动态列表。
        highlights: 本期重点摘要（可选）。

    Returns:
        Markdown 格式的周报字符串。
    """
    if not dynamics:
        logger.warning("无分类数据可供渲染")
        return ""

    entries = build_entries(dynamics)
    date_now = datetime.now().strftime("%Y/%m")

    active_categories: list[dict[str, Any]] = []
    for cat_name in CATEGORY_ORDER:
        items = entries[cat_name]
        if not items:
            continue

        if cat_name == "成员动态":
            subgroups = build_member_subgroups(items)
            active_categories.append({
                "name": cat_name,
                "member_groups": subgroups,
                "entries": [],  # 占位
            })
        else:
            active_categories.append({
                "name": cat_name,
                "entries": items,
            })

    logger.info(
        "渲染 Markdown: 时间 %s, 有效分类 %d, highlights %d",
        date_now, len(active_categories), len(highlights or []),
    )

    template = _get_env().get_template("report.md.j2")
    return template.render(
        date_now=date_now,
        categories=active_categories,
        highlights=highlights or [],
    )
