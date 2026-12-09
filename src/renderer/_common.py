"""渲染器共享模块 — 常量、JSON 序列化、文本格式化、条目聚合。"""

from __future__ import annotations

import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from src.classifier import ClassificationReport, ClassifiedDynamic
from src.parser import ParsedDynamic, PostDynamic, TextDynamic

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

CATEGORY_ORDER: list[str] = [
    "本周日程",
    "刺团情报",
    "动画情报",
    "周边情报",
    "成员动态",
    "其它",
]

MEMBER_ORDER: list[str] = [
    "综合",
    "理名",
    "夕莉",
    "朱李",
    "美怜",
    "凪都",
]

TRUNCATE_LENGTH = 50


# ---------------------------------------------------------------------------
# 模板目录
# ---------------------------------------------------------------------------


def find_template_dir() -> Path:
    """定位 templates/ 目录：PyInstaller bundle > 项目目录。"""
    if getattr(sys, "frozen", False):
        return Path(sys._MEIPASS) / "templates"  # type: ignore[attr-defined]
    return Path(__file__).resolve().parent.parent.parent / "templates"


# ---------------------------------------------------------------------------
# JSON 序列化 / 反序列化
# ---------------------------------------------------------------------------


def dump_classified_to_json(report: ClassificationReport, json_path: str) -> None:
    """将分类报告序列化为 JSON 文件。"""
    data: dict[str, Any] = {
        "dynamics": [c.model_dump(exclude_none=True) for c in report.dynamics],
        "highlights": report.highlights,
    }
    os.makedirs(os.path.dirname(json_path) or ".", exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    logger.info(
        "分类报告已保存: %s (dynamics=%d, highlights=%d)",
        json_path, len(report.dynamics), len(report.highlights),
    )


def _deserialize_source(raw: dict[str, Any]) -> ParsedDynamic:
    """根据 ``dynamic_type`` 字段反序列化为具体动态类型。"""
    dyn_type = raw.get("dynamic_type", 0)
    if dyn_type in (8, 64):
        return PostDynamic.model_validate(raw)
    else:
        return TextDynamic.model_validate(raw)


def load_classified_from_json(json_path: str) -> ClassificationReport:
    """从 JSON 文件加载分类报告。兼容旧格式。"""
    with open(json_path, "r", encoding="utf-8") as f:
        raw: Any = json.load(f)

    if isinstance(raw, list):
        raw_list = raw
        highlights: list[str] = []
    else:
        raw_list = raw.get("dynamics", [])
        highlights = raw.get("highlights", [])

    dynamics: list[ClassifiedDynamic] = []
    for item in raw_list:
        source = _deserialize_source(item["source"])
        dynamics.append(ClassifiedDynamic(
            label=item["label"],
            reasoning=item.get("reasoning", ""),
            summary=item.get("summary", ""),
            member=item.get("member", ""),
            source=source,
        ))

    logger.info(
        "已加载: dynamics=%d, highlights=%d — %s",
        len(dynamics), len(highlights), json_path,
    )
    return ClassificationReport(dynamics=dynamics, highlights=highlights)


# ---------------------------------------------------------------------------
# 格式化辅助函数
# ---------------------------------------------------------------------------


def format_timestamp(ts: int) -> str:
    """将 Unix 时间戳转换为可读日期字符串（YYYY-MM-DD HH:MM）。"""
    if ts <= 0:
        return "未知"
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M")


def build_link(dynamic: TextDynamic | PostDynamic) -> str:
    """根据动态类型构建 B 站链接。"""
    if dynamic.external_url:
        return dynamic.external_url
    if isinstance(dynamic, PostDynamic) and dynamic.dynamic_type == 8:
        if dynamic.bvid:
            return f"https://www.bilibili.com/video/{dynamic.bvid}"
    return f"https://www.bilibili.com/opus/{dynamic.dynamic_id}"


def extract_text(dynamic: TextDynamic | PostDynamic) -> str:
    """从动态中提取原始文本内容。"""
    if isinstance(dynamic, TextDynamic):
        if dynamic.content:
            return dynamic.content
        if dynamic.origin:
            return _extract_origin_text(dynamic.origin)
        return ""
    else:
        return dynamic.title or dynamic.description or ""


def _extract_origin_text(origin: TextDynamic | PostDynamic) -> str:
    """提取转发来源的文本摘要。"""
    prefix = "转发: "
    if isinstance(origin, TextDynamic):
        text = origin.content or ""
    else:
        text = origin.title or origin.description or ""
    return prefix + text if text else ""


def truncate_text(text: str, max_len: int = TRUNCATE_LENGTH) -> str:
    """截断文本并剔除换行符，超出部分以 ``...`` 替代。"""
    cleaned = text.replace("\n", " ").replace("\r", " ")
    cleaned = " ".join(cleaned.split())
    if len(cleaned) > max_len:
        return cleaned[:max_len] + "..."
    return cleaned


def format_duration(seconds: int) -> str:
    """将秒数格式化为 MM:SS。"""
    m, s = divmod(max(seconds, 0), 60)
    return f"{m:02d}:{s:02d}"


# ---------------------------------------------------------------------------
# 条目聚合（Markdown / Richtext 共用）
# ---------------------------------------------------------------------------


def build_entries(
    dynamics: list[ClassifiedDynamic],
) -> dict[str, list[dict[str, Any]]]:
    """按分类聚合动态，构建每条的通用渲染数据。

    成员动态条目额外包含 ``member`` 字段，渲染时可按成员子分组。
    """
    categories: dict[str, list[dict[str, Any]]] = {
        cat: [] for cat in CATEGORY_ORDER
    }
    for item in dynamics:
        source = item.source
        ts = source.timestamp

        text = truncate_text(extract_text(source))
        url = build_link(source)
        time_str = format_timestamp(ts)

        origin_url = ""
        origin_text = ""
        _origin_source: ParsedDynamic | None = None
        if isinstance(source, TextDynamic) and source.dynamic_type == 1 and source.origin:
            origin = source.origin
            origin_url = build_link(origin)
            origin_text = truncate_text(extract_text(origin))
            _origin_source = origin

        entry: dict[str, Any] = {
            "time": time_str,
            "text": text,
            "url": url,
            "origin_url": origin_url,
            "origin_text": origin_text,
            "_source": item,
            "_origin_source": _origin_source,
            "provenance_matches": getattr(source, "provenance_matches", []),
        }

        # 成员动态附加 member 字段
        if item.label == "成员动态":
            entry["member"] = item.member or "综合"

        if item.label in categories:
            categories[item.label].append(entry)
    return categories


def build_member_subgroups(
    entries: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """将成员动态条目按 member 字段分组成子类别列表。

    Args:
        entries: 成员动态的条目列表（需含 ``member`` 字段）。

    Returns:
        按 MEMBER_ORDER 排列的子分组，每组含 ``member``、``entries``。
    """
    grouped: dict[str, list[dict[str, Any]]] = {}
    for e in entries:
        member = e.get("member", "综合")
        grouped.setdefault(member, []).append(e)

    result: list[dict[str, Any]] = []
    for m in MEMBER_ORDER:
        if m in grouped:
            result.append({"member": m, "entries": grouped[m]})
    return result
