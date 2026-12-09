"""API 响应解析器。

将 B 站 ``x/polymer/web-dynamic/v1/feed/space`` API 返回的原始 JSON 解析为结构化 Pydantic 模型，
提供时间截断判定，以及卡片内容的深度解析能力。

解析流程
--------

1. ``parse_response`` — 校验外层响应（code / data）。
2. ``extract_items_before_timestamp`` — 时间窗口截断。
3. ``parse_item`` — 将单个 ``FeedItem`` 解析为 ``TextDynamic`` 或 ``PostDynamic``。

动态分类
--------

======================= ===== ==========================================
 API type                映射   说明
======================= ===== ==========================================
 DYNAMIC_TYPE_FORWARD    1     转发（含 origin 递归解析）
 DYNAMIC_TYPE_DRAW       2     图文（含图片列表）
 DYNAMIC_TYPE_AV         8     视频投稿
 DYNAMIC_TYPE_ARTICLE    64    文章投稿
======================= ===== ==========================================
"""

from __future__ import annotations

import logging
from typing import Any, Optional, Union

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 外层响应模型（与 API 原始 JSON 一一对应）
# ---------------------------------------------------------------------------


class ItemBasic(BaseModel):
    """FeedItem.basic — 资源标识与跳转链接。"""

    rid_str: str = ""
    jump_url: str = ""


class ModuleAuthor(BaseModel):
    """module_author — 发布者元信息。"""

    mid: int = 0
    name: str = ""
    face: str = ""
    pub_ts: str = ""  # Unix 时间戳（字符串形式）


class ArchiveContent(BaseModel):
    """MAJOR_TYPE_ARCHIVE → archive — 视频投稿内容。"""

    bvid: str = ""
    aid: str = ""
    title: str = ""
    desc: str = ""
    cover: str = ""
    duration_text: str = ""


class OpusPic(BaseModel):
    """opus.pics[] — 图片。"""

    url: str = ""
    width: int = 0
    height: int = 0


class OpusSummary(BaseModel):
    """opus.summary — 纯文本摘要。"""

    text: str = ""


class OpusContent(BaseModel):
    """MAJOR_TYPE_OPUS → opus — 图文 / 文章内容。"""

    title: str = ""
    summary: Optional[OpusSummary] = None
    pics: list[OpusPic] = Field(default_factory=list)


class CommonContent(BaseModel):
    """MAJOR_TYPE_COMMON → common — 通用卡片动态（如活动/漫画/直播预约卡片）。"""

    title: str = ""
    desc: str = ""
    cover: str = ""
    jump_url: str = ""


class MajorContent(BaseModel):
    """module_dynamic.major — 主内容卡片（支持 archive / opus / common）。"""

    type: str = ""
    archive: Optional[ArchiveContent] = None
    opus: Optional[OpusContent] = None
    common: Optional[CommonContent] = None


class StatItem(BaseModel):
    """module_stat 单项计数。"""

    count: int = 0


class ModuleStat(BaseModel):
    """module_stat — 互动统计（点赞/评论/转发）。"""

    like: Optional[StatItem] = None
    comment: Optional[StatItem] = None
    forward: Optional[StatItem] = None


class DescContent(BaseModel):
    """module_dynamic.desc — 转发附言或纯文字动态正文。"""

    text: str = ""


class ModuleDynamic(BaseModel):
    """module_dynamic — 动态内容模块。"""

    major: Optional[MajorContent] = None
    desc: Optional[DescContent] = None


class FeedModules(BaseModel):
    """modules — 一组功能模块。"""

    module_author: Optional[ModuleAuthor] = None
    module_dynamic: Optional[ModuleDynamic] = None
    module_stat: Optional[ModuleStat] = None
    module_tag: Optional[dict[str, Any]] = None


class FeedItem(BaseModel):
    """单个动态条目（API items[] 元素）。"""

    id_str: str = ""
    type: str = ""
    basic: Optional[ItemBasic] = None
    modules: Optional[FeedModules] = None
    orig: Optional[dict[str, Any]] = None


class FeedSpaceData(BaseModel):
    """API data 载荷。"""

    has_more: bool = False
    offset: str = ""
    items: list[FeedItem] = Field(default_factory=list)


class FeedSpaceResponse(BaseModel):
    """API 顶层响应。"""

    code: int = -1
    message: str = ""
    data: Optional[FeedSpaceData] = None


# ---------------------------------------------------------------------------
# 卡片内容模型（解析后的结构化数据 —— 不变更以保持下游兼容）
# ---------------------------------------------------------------------------


class User(BaseModel):
    """动态发布者。"""

    uid: int = 0
    uname: str = ""
    face: str = ""


class MediaItem(BaseModel):
    """媒体项（图片）。"""

    url: str = ""
    width: int = 0
    height: int = 0


class TextDynamic(BaseModel):
    """文本动态 — 图文（type=2）或转发（type=1）。"""

    dynamic_id: str = ""
    dynamic_type: int = 0
    """原始 type：1=转发, 2=图文。"""
    timestamp: int = 0
    """动态发布时间（Unix 时间戳）。"""
    content: str = ""
    """文本正文。"""
    media: list[MediaItem] = Field(default_factory=list)
    """图片列表。"""
    user: User = Field(default_factory=User)
    """发布者。"""
    origin: Optional[ParsedDynamic] = None
    """转发来源（仅 type=1 时有值），递归解析。"""
    external_url: str = ""
    """非 B 站来源链接。"""
    likes: int = 0
    """点赞数。"""
    comments: int = 0
    """评论数。"""
    reposts: int = 0
    """转发数。"""
    provenance_matches: list[dict[str, Any]] = Field(default_factory=list)
    """经 manifest 关联的外部推文证据。"""


class PostDynamic(BaseModel):
    """投稿动态 — 视频（type=8）或文章（type=64）。"""

    dynamic_id: str = ""
    dynamic_type: int = 0
    """原始 type：8=视频, 64=文章。"""
    timestamp: int = 0
    """动态发布时间（Unix 时间戳）。"""
    bvid: str = ""
    """视频 BV 号（仅视频）。"""
    aid: int = 0
    """视频 AV 号（仅视频）。"""
    article_id: int = 0
    """文章 ID（仅文章）。"""
    title: str = ""
    """标题。"""
    description: str = ""
    """描述 / 摘要。"""
    cover_url: str = ""
    """封面图 URL。"""
    duration: int = 0
    """视频时长（秒，仅视频）。"""
    user: User = Field(default_factory=User)
    """发布者。"""
    external_url: str = ""
    """非 B 站来源链接。"""
    likes: int = 0
    """点赞数。"""
    comments: int = 0
    """评论数。"""
    reposts: int = 0
    """转发数。"""
    provenance_matches: list[dict[str, Any]] = Field(default_factory=list)
    """经 manifest 关联的外部推文证据。"""


# 前向引用延迟求值
ParsedDynamic = Union[TextDynamic, PostDynamic]


# ---------------------------------------------------------------------------
# 响应级解析
# ---------------------------------------------------------------------------


def parse_response(raw: dict[str, Any]) -> FeedSpaceResponse:
    """将原始 JSON 字典解析为 ``FeedSpaceResponse``。

    Args:
        raw: API 响应 JSON 解析后的字典。

    Returns:
        校验后的响应对象。

    Raises:
        ValueError: 响应 code 非 0 或数据结构异常。
    """
    response = FeedSpaceResponse.model_validate(raw)

    if response.code != 0:
        msg = f"API 返回非零状态码: code={response.code}, message={response.message}"
        logger.error(msg)
        raise ValueError(msg)

    if response.data is None:
        raise ValueError("API 响应缺少 data 字段")

    item_count = len(response.data.items)
    logger.debug(
        "解析完成: has_more=%s, items=%d, offset=%s",
        response.data.has_more,
        item_count,
        response.data.offset,
    )
    return response


def is_pinned(item: FeedItem) -> bool:
    """检查动态是否为置顶动态。"""
    if item.modules and item.modules.module_tag:
        if "置顶" in item.modules.module_tag.get("text", ""):
            return True
    return False


def extract_items_before_timestamp(data: FeedSpaceData, ts: int) -> list[FeedItem]:
    """从 items 列表中截取时间戳不早于 ``ts`` 的记录，同时排除置顶动态。

    items 按逆时序排列（最新在前）；遇第一条早于 ``ts`` 的记录即停止。
    """
    result: list[FeedItem] = []
    for item in data.items:
        if is_pinned(item):
            logger.debug("跳过置顶动态: %s", item.id_str)
            continue
        item_ts = _extract_timestamp(item)
        if item_ts > 0 and item_ts < ts:
            break
        result.append(item)
    return result


# ---------------------------------------------------------------------------
# 辅助函数
# ---------------------------------------------------------------------------


def _extract_timestamp(item: FeedItem) -> int:
    """从 FeedItem 中安全提取 Unix 时间戳。"""
    try:
        if item.modules and item.modules.module_author:
            return int(item.modules.module_author.pub_ts)
    except (ValueError, TypeError):
        pass
    return 0


def _extract_user(author: ModuleAuthor | None) -> User:
    """将 ModuleAuthor 转换为 User。"""
    if author is None:
        return User()
    return User(uid=author.mid, uname=author.name, face=author.face)


def _extract_media(pics: list[OpusPic]) -> list[MediaItem]:
    """将 OpusPic 列表转换为 MediaItem 列表。"""
    return [
        MediaItem(url=p.url, width=p.width, height=p.height) for p in pics
    ]


def _parse_duration_text(text: str) -> int:
    """将 ``HH:MM:SS`` 或 ``MM:SS`` 格式转换为秒数。"""
    if not text:
        return 0
    parts = text.split(":")
    try:
        if len(parts) == 3:
            return int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])
        if len(parts) == 2:
            return int(parts[0]) * 60 + int(parts[1])
    except (ValueError, IndexError):
        pass
    return 0


def _extract_stats(item: FeedItem) -> tuple[int, int, int]:
    """从 FeedItem 中安全提取 (likes, comments, reposts)。"""
    stat = item.modules.module_stat if item.modules else None
    if not stat:
        return 0, 0, 0
    likes = stat.like.count if stat.like else 0
    comments = stat.comment.count if stat.comment else 0
    reposts = stat.forward.count if stat.forward else 0
    return likes, comments, reposts


def is_weekly_report_dynamic(dynamic: ParsedDynamic) -> bool:
    """判断动态是否为《刺刺周报》专栏自身，避免周报套娃收录。"""
    if isinstance(dynamic, PostDynamic) and dynamic.dynamic_type == 64:
        title = (dynamic.title or "").strip()
        desc = (dynamic.description or "").strip()
        if "刺刺周报" in title or "刺刺们好，欢迎收看本期刺刺周报" in desc:
            return True
    if isinstance(dynamic, TextDynamic):
        text = (dynamic.content or "").strip()
        if text.startswith("刺刺周报") or "刺刺们好，欢迎收看本期刺刺周报" in text:
            return True
    return False


# ---------------------------------------------------------------------------
# 动态类型映射
# ---------------------------------------------------------------------------

_TYPE_MAP: dict[str, int] = {
    "DYNAMIC_TYPE_DRAW": 2,
    "DYNAMIC_TYPE_WORD": 4,
    "DYNAMIC_TYPE_AV": 8,
    "DYNAMIC_TYPE_FORWARD": 1,
    "DYNAMIC_TYPE_ARTICLE": 64,
    "DYNAMIC_TYPE_COMMON_VERTICAL": 2048,
    "DYNAMIC_TYPE_COMMON_SQUARE": 2048,
}


def _map_type(type_str: str) -> int:
    return _TYPE_MAP.get(type_str, 0)


# ---------------------------------------------------------------------------
# 按类型解析
# ---------------------------------------------------------------------------


def _parse_draw(item: FeedItem) -> TextDynamic:
    """解析 DYNAMIC_TYPE_DRAW → TextDynamic (type=2)。"""
    modules = item.modules
    author = modules.module_author if modules else None
    md = modules.module_dynamic if modules else None
    opus = md.major.opus if (md and md.major) else None

    content = opus.summary.text if (opus and opus.summary) else ""
    if not content and md and md.desc:
        content = md.desc.text
    pics = opus.pics if opus else []
    likes, comments, reposts = _extract_stats(item)

    return TextDynamic(
        dynamic_id=item.id_str,
        dynamic_type=2,
        timestamp=_extract_timestamp(item),
        content=content,
        media=_extract_media(pics),
        user=_extract_user(author),
        likes=likes,
        comments=comments,
        reposts=reposts,
    )


def _parse_word(item: FeedItem) -> TextDynamic:
    """解析 DYNAMIC_TYPE_WORD → TextDynamic (type=4)。"""
    modules = item.modules
    author = modules.module_author if modules else None
    md = modules.module_dynamic if modules else None
    opus = md.major.opus if (md and md.major) else None

    content = ""
    if md and md.desc and md.desc.text:
        content = md.desc.text
    elif opus and opus.summary and opus.summary.text:
        content = opus.summary.text
    likes, comments, reposts = _extract_stats(item)

    return TextDynamic(
        dynamic_id=item.id_str,
        dynamic_type=4,
        timestamp=_extract_timestamp(item),
        content=content,
        media=[],
        user=_extract_user(author),
        likes=likes,
        comments=comments,
        reposts=reposts,
    )


def _parse_common(item: FeedItem) -> TextDynamic:
    """解析 DYNAMIC_TYPE_COMMON_VERTICAL/SQUARE → TextDynamic (type=2048)。"""
    modules = item.modules
    author = modules.module_author if modules else None
    md = modules.module_dynamic if modules else None
    common = md.major.common if (md and md.major) else None
    desc_text = md.desc.text.strip() if (md and md.desc and md.desc.text) else ""

    parts: list[str] = []
    if desc_text:
        parts.append(desc_text)
    if common:
        if common.title and common.title not in desc_text:
            parts.append(common.title)
        if common.desc and common.desc not in desc_text:
            parts.append(common.desc)
    content = "\n".join(parts)

    media: list[MediaItem] = []
    if common and common.cover:
        media.append(MediaItem(url=common.cover, width=0, height=0))

    likes, comments, reposts = _extract_stats(item)
    return TextDynamic(
        dynamic_id=item.id_str,
        dynamic_type=2048,
        timestamp=_extract_timestamp(item),
        content=content,
        media=media,
        user=_extract_user(author),
        likes=likes,
        comments=comments,
        reposts=reposts,
    )


def _parse_av(item: FeedItem) -> PostDynamic:
    """解析 DYNAMIC_TYPE_AV → PostDynamic (type=8)。"""
    modules = item.modules
    author = modules.module_author if modules else None
    md = modules.module_dynamic if modules else None
    archive = md.major.archive if (md and md.major) else None
    likes, comments, reposts = _extract_stats(item)

    return PostDynamic(
        dynamic_id=item.id_str,
        dynamic_type=8,
        timestamp=_extract_timestamp(item),
        bvid=archive.bvid if archive else "",
        aid=int(archive.aid) if (archive and archive.aid) else 0,
        title=archive.title if archive else "",
        description=archive.desc if archive else "",
        cover_url=archive.cover if archive else "",
        duration=_parse_duration_text(archive.duration_text) if archive else 0,
        user=_extract_user(author),
        likes=likes,
        comments=comments,
        reposts=reposts,
    )


def _parse_forward(item: FeedItem) -> TextDynamic:
    """解析 DYNAMIC_TYPE_FORWARD → TextDynamic (type=1)，含 origin 递归解析。"""
    modules = item.modules
    author = modules.module_author if modules else None
    md = modules.module_dynamic if modules else None
    desc = md.desc if md else None

    content = desc.text if desc else "转发动态"

    origin: Optional[ParsedDynamic] = None
    if item.orig:
        origin = _parse_orig_item(item.orig)

    likes, comments, reposts = _extract_stats(item)
    return TextDynamic(
        dynamic_id=item.id_str,
        dynamic_type=1,
        timestamp=_extract_timestamp(item),
        content=content,
        user=_extract_user(author),
        origin=origin,
        likes=likes,
        comments=comments,
        reposts=reposts,
    )


def _parse_article(item: FeedItem) -> PostDynamic:
    """解析 DYNAMIC_TYPE_ARTICLE → PostDynamic (type=64)。"""
    modules = item.modules
    author = modules.module_author if modules else None
    md = modules.module_dynamic if modules else None
    opus = md.major.opus if (md and md.major) else None

    pics = opus.pics if opus else []
    cover = pics[0].url if pics else ""
    rid = item.basic.rid_str if item.basic else ""
    likes, comments, reposts = _extract_stats(item)

    return PostDynamic(
        dynamic_id=item.id_str,
        dynamic_type=64,
        timestamp=_extract_timestamp(item),
        article_id=int(rid) if rid else 0,
        title=opus.title if opus else "",
        description=opus.summary.text if (opus and opus.summary) else "",
        cover_url=cover,
        user=_extract_user(author),
        likes=likes,
        comments=comments,
        reposts=reposts,
    )


def _parse_orig_item(orig: dict[str, Any]) -> Optional[ParsedDynamic]:
    """递归解析 ``orig`` 字段中的原始动态。"""
    try:
        item = FeedItem.model_validate(orig)
    except Exception as exc:
        logger.warning("orig 解析失败: %s", exc)
        return None
    return _dispatch_item(item)


# ---------------------------------------------------------------------------
# 调度
# ---------------------------------------------------------------------------


def _dispatch_item(item: FeedItem) -> ParsedDynamic:
    """按动态类型分派到对应解析函数。"""
    dyn_type = item.type
    if dyn_type == "DYNAMIC_TYPE_DRAW":
        return _parse_draw(item)
    if dyn_type == "DYNAMIC_TYPE_WORD":
        return _parse_word(item)
    if dyn_type == "DYNAMIC_TYPE_AV":
        return _parse_av(item)
    if dyn_type == "DYNAMIC_TYPE_FORWARD":
        return _parse_forward(item)
    if dyn_type == "DYNAMIC_TYPE_ARTICLE":
        return _parse_article(item)
    if dyn_type in ("DYNAMIC_TYPE_COMMON_VERTICAL", "DYNAMIC_TYPE_COMMON_SQUARE"):
        return _parse_common(item)

    logger.warning("未识别的动态类型 %s，按图文兜底处理", dyn_type)
    return _parse_draw(item)


def parse_item(item: FeedItem) -> ParsedDynamic:
    """解析单个 FeedItem 为 ``TextDynamic`` 或 ``PostDynamic``。

    Args:
        item: API 返回的单条动态条目（已通过 Pydantic 校验）。

    Returns:
        ``TextDynamic`` 或 ``PostDynamic``。
    """
    return _dispatch_item(item)
