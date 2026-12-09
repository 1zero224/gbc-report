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
        "preflight": report.preflight,
        "issue_title": report.issue_title,
        "reviewer": report.reviewer,
        "show_item_summary": report.show_item_summary,
        "group_by_topic": report.group_by_topic,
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
        preflight: dict[str, Any] = {}
        issue_title = ""
        reviewer = ""
        show_item_summary = True
        group_by_topic = True
    else:
        raw_list = raw.get("dynamics", [])
        highlights = raw.get("highlights", [])
        preflight = raw.get("preflight", {}) if isinstance(raw.get("preflight"), dict) else {}
        issue_title = str(raw.get("issue_title", "") or "")
        reviewer = str(raw.get("reviewer", "") or "")
        show_item_summary = bool(raw.get("show_item_summary", True))
        group_by_topic = bool(raw.get("group_by_topic", True))

    dynamics: list[ClassifiedDynamic] = []
    for item in raw_list:
        source = _deserialize_source(item["source"])
        dynamics.append(ClassifiedDynamic(
            label=item["label"],
            reasoning=item.get("reasoning", ""),
            summary=item.get("summary", ""),
            caption=str(item.get("caption", "") or ""),
            member=item.get("member", ""),
            topic=str(item.get("topic", "") or ""),
            importance=int(item.get("importance", 2) or 2),
            excluded=bool(item.get("excluded", False)),
            exclude_reason=str(item.get("exclude_reason", "") or ""),
            source=source,
        ))

    logger.info(
        "已加载: dynamics=%d, highlights=%d — %s",
        len(dynamics), len(highlights), json_path,
    )
    return ClassificationReport(
        dynamics=dynamics,
        highlights=highlights,
        preflight=preflight,
        issue_title=issue_title,
        reviewer=reviewer,
        show_item_summary=show_item_summary,
        group_by_topic=group_by_topic,
    )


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


def resolve_display_source(
    source: ParsedDynamic,
    included_ids: set[str],
) -> ParsedDynamic:
    """解析最终用于周报展示的动态对象。

    对于转发动态（dynamic_type=1 且存在 origin）：
    - 若原动态本身未在本期独立收录，直接展开为原动态作为普通动态展示（不再渲染“转发动态 + 原动态”双卡片）；
    - 若原动态本身已在本期独立收录（如主号转发自己刚发的动态做长文补充），保留当前动态本体展示，避免重复。
    """
    if isinstance(source, TextDynamic) and source.dynamic_type == 1 and source.origin:
        origin = source.origin
        if not origin.dynamic_id or origin.dynamic_id not in included_ids:
            return origin
    return source


def build_entries(
    dynamics: list[ClassifiedDynamic],
    *,
    include_excluded: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    """按分类聚合动态，构建每条的通用渲染数据。

    成员动态条目额外包含 ``member`` 字段，渲染时可按成员子分组。
    默认自动过滤 ``excluded=True`` 的条目。
    """
    categories: dict[str, list[dict[str, Any]]] = {
        cat: [] for cat in CATEGORY_ORDER
    }
    included_ids: set[str] = {
        item.source.dynamic_id
        for item in dynamics
        if (include_excluded or not item.excluded) and item.source.dynamic_id
    }
    seen_display_ids: set[str] = set()
    for item in dynamics:
        if not include_excluded and item.excluded:
            continue
        source = item.source
        display_source = resolve_display_source(source, included_ids)
        if display_source.dynamic_id:
            if display_source.dynamic_id in seen_display_ids:
                continue
            seen_display_ids.add(display_source.dynamic_id)

        ts = source.timestamp

        raw_text = extract_text(display_source)
        text = truncate_text(raw_text)
        url = build_link(display_source)
        time_str = format_timestamp(ts)

        summary_clean = " ".join((item.summary or "").split())
        caption_clean = " ".join((item.caption or "").split())
        needs_caption = bool(caption_clean)

        display_item = (
            item if display_source is source
            else item.model_copy(update={"source": display_source})
        )

        entry: dict[str, Any] = {
            "time": time_str,
            "text": text,
            "summary": summary_clean,
            "caption": caption_clean,
            "needs_caption": needs_caption,
            "topic": (item.topic or "").strip(),
            "importance": item.importance,
            "likes": getattr(source, "likes", 0),
            "url": url,
            "origin_url": "",
            "origin_text": "",
            "_source": display_item,
            "_origin_source": None,
        }

        # 成员动态附加 member 字段
        if item.label == "成员动态":
            entry["member"] = item.member or "综合"

        if item.label in categories:
            categories[item.label].append(entry)
    return categories


def build_topic_groups(
    entries: list[dict[str, Any]],
    *,
    group_by_topic: bool = True,
) -> list[dict[str, Any]]:
    """将同一分类下具有相同 topic（出现 >= 2 次）的条目聚合为子组。

    只出现 1 次的 topic 不单独建组，避免标题碎片化。
    """
    if not group_by_topic or len(entries) < 2:
        return [{"topic": "", "entries": entries}] if entries else []

    topic_counts: dict[str, int] = {}
    for e in entries:
        t = (e.get("topic") or "").strip()
        if t:
            topic_counts[t] = topic_counts.get(t, 0) + 1

    multi_topics = {t for t, c in topic_counts.items() if c >= 2}
    if not multi_topics:
        return [{"topic": "", "entries": entries}]

    groups: list[dict[str, Any]] = []
    topic_buckets: dict[str, list[dict[str, Any]]] = {}
    ungrouped: list[dict[str, Any]] = []

    for e in entries:
        t = (e.get("topic") or "").strip()
        if t in multi_topics:
            if t not in topic_buckets:
                topic_buckets[t] = []
                groups.append({"topic": t, "entries": topic_buckets[t]})
            topic_buckets[t].append(e)
        else:
            ungrouped.append(e)

    # 未分组条目置顶（紧跟分类大标题），避免放在末尾时在视觉上被最后一个主题小标题吞并
    ordered: list[dict[str, Any]] = []
    if ungrouped:
        ordered.append({"topic": "", "entries": ungrouped})
    ordered.extend(groups)
    return ordered


def build_member_subgroups(
    entries: list[dict[str, Any]],
    *,
    sort_and_group: bool = False,
) -> list[dict[str, Any]]:
    """将成员动态条目按 member 字段分组成子类别列表。

    当 ``sort_and_group=True`` 时启用成员动态防刷屏：
    1. 组内按 ``importance`` 降序 → ``likes`` 降序 → 发布时间倒序排列；
    2. 生成 ``day_groups``：同一天连发 >= 3 条时加日期汇总提示（如 ``2026-11-13（共 4 条）``），
       避免零碎日常刷屏淹没重点。
    """
    grouped: dict[str, list[dict[str, Any]]] = {}
    for e in entries:
        member = e.get("member", "综合")
        grouped.setdefault(member, []).append(e)

    result: list[dict[str, Any]] = []
    for m in MEMBER_ORDER:
        if m not in grouped:
            continue
        m_entries = list(grouped[m])
        if sort_and_group:
            m_entries.sort(
                key=lambda item: (
                    int(item.get("importance", 2) or 2),
                    int(item.get("likes", 0) or 0),
                    str(item.get("time", "")),
                ),
                reverse=True,
            )
            day_groups = _build_member_day_groups(m_entries)
        else:
            day_groups = [{"label": "", "entries": m_entries}]
        result.append({
            "member": m,
            "entries": m_entries,
            "day_groups": day_groups,
        })
    return result


def _build_member_day_groups(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """将成员同日高频动态（单日 >= 3 条）按日期分组并附条数提示，其余置顶展示。"""
    day_counts: dict[str, int] = {}
    for e in entries:
        day = str(e.get("time", ""))[:10]
        if len(day) == 10 and day[4] == "-":
            day_counts[day] = day_counts.get(day, 0) + 1

    burst_days = {d for d, c in day_counts.items() if c >= 3}
    if not burst_days:
        return [{"label": "", "entries": entries}]

    highlights: list[dict[str, Any]] = []
    by_day: dict[str, list[dict[str, Any]]] = {}
    day_order: list[str] = []

    for e in entries:
        day = str(e.get("time", ""))[:10]
        imp = int(e.get("importance", 2) or 2)
        if day in burst_days and imp < 3:
            if day not in by_day:
                by_day[day] = []
                day_order.append(day)
            by_day[day].append(e)
        else:
            highlights.append(e)

    groups: list[dict[str, Any]] = []
    if highlights:
        groups.append({"label": "", "entries": highlights})
    for day in sorted(day_order, reverse=True):
        day_items = by_day[day]
        groups.append({
            "label": f"{day} 动态合集（共 {len(day_items)} 条）",
            "entries": day_items,
        })
    return groups
