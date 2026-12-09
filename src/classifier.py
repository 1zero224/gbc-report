"""大模型分类器（Classifier）。

异步多模态分类模块，利用 OpenAI 兼容接口对采集到的 B 站动态进行
六分类标注与内容总结，并基于全量动态生成本期重点摘要。
"""

from __future__ import annotations

import asyncio
import base64
from dataclasses import dataclass
import json
import json_repair
import logging
import mimetypes
import os
import time
from typing import Any, Literal, Union

import aiohttp
from openai import AsyncOpenAI, APIError, RateLimitError
from pydantic import BaseModel, Field, ValidationError

from src.config import ClassifierConfig
from src.jev_client import JevClient, JevResult
from src.parser import ParsedDynamic, PostDynamic, TextDynamic

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Gemini 原生模式常量与异常
# ---------------------------------------------------------------------------

_MAX_INLINE_IMAGE_BYTES = 10 * 1024 * 1024
"""单张内联图片上限（10 MB），超出则跳过该图片。"""

_GEMINI_SAFETY_SETTINGS: list[dict[str, str]] = [
    {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"},
]


class GeminiAPIError(RuntimeError):
    """Gemini 原生接口返回错误。"""

    def __init__(self, message: str, status: int = 0) -> None:
        super().__init__(message)
        self.status = status


class GeminiRateLimitError(GeminiAPIError):
    """Gemini 原生接口返回 429。"""


def _normalize_api_mode(value: str) -> str:
    """归一化 API 模式，兼容 gbc_bot 的别名写法。"""
    mode = (value or "").strip().lower()
    if mode in {"gemini", "gemini-proxy", "google", "google-genai"}:
        return "gemini"
    if mode in {"", "oai", "openai", "gpt", "deepseek"}:
        return "oai"
    logger.warning("未知 api_mode: %r，回退为 oai", value)
    return "oai"


def _is_aistudio_base(api_base: str) -> bool:
    """判断是否为 Google AI Studio / Gemini API 官方地址。"""
    value = (api_base or "").strip().lower()
    return "generativelanguage.googleapis.com" in value or "aistudio" in value


def _normalize_gemini_base(api_base: str) -> str:
    """去掉 base 末尾的版本路径，返回 Gemini API 根地址。"""
    value = (api_base or "").strip().rstrip("/")
    for suffix in ("/v1beta/openai", "/v1/openai", "/v1beta", "/v1"):
        if value.lower().endswith(suffix):
            return value[: -len(suffix)]
    return value


def _should_inline_gemini_instructions(api_base: str) -> bool:
    """中转站可能忽略 systemInstruction，此时把系统指令内联进用户文本。"""
    value = (api_base or "").strip().lower()
    if "generativelanguage.googleapis.com" in value or "aistudio" in value:
        return False
    if "127.0.0.1" in value or "localhost" in value:
        return False
    return True

# ---------------------------------------------------------------------------
# 分类枚举与结构化输出模型
# ---------------------------------------------------------------------------

ClassificationLabel = Literal[
    "本周日程",
    "刺团情报",
    "动画情报",
    "周边情报",
    "成员动态",
    "其它",
]

_VALID_LABELS: frozenset[str] = frozenset(
    {"本周日程", "刺团情报", "动画情报", "周边情报", "成员动态", "其它"}
)

_VALID_MEMBERS: frozenset[str] = frozenset(
    {"综合", "理名", "夕莉", "朱李", "美怜", "凪都"}
)


class ClassificationResult(BaseModel):
    """LLM 返回的单条分类结果。"""

    label: ClassificationLabel = Field(
        description="分类标签（六选一）",
    )
    reasoning: str = Field(
        default="",
        description="归类理由简述",
    )
    summary: str = Field(
        default="",
        description="内部一句话内容总结（仅供重点摘要与校准使用，不直接展示给读者）",
    )
    caption: str = Field(
        default="",
        description="周报卡片上方的极简附注（仅当原动态正文不自明时填写，否则留空）",
    )
    member: str = Field(
        default="",
        description="属于哪位成员（仅成员动态），可选：综合/理名/夕莉/朱李/美怜/凪都",
    )
    topic: str = Field(
        default="",
        description="事件/系列主题标签（如“港刺专访”“BD礼仪讲座”“仁菜生诞祭”），无则留空",
    )
    importance: int = Field(
        default=2,
        description="重要度：1=低/日常碎片，2=常规，3=高/重磅情报",
    )
    excluded: bool = Field(
        default=False,
        description="是否建议剔除（如跨IP无关内容、纯过期提醒、重复水帖）",
    )
    exclude_reason: str = Field(
        default="",
        description="建议剔除的原因（仅 excluded=true 时填写）",
    )


class ClassifiedDynamic(BaseModel):
    """带分类标注与内容总结的动态。"""

    label: ClassificationLabel
    reasoning: str = ""
    summary: str = ""
    caption: str = ""
    member: str = ""
    topic: str = ""
    importance: int = 2
    excluded: bool = False
    exclude_reason: str = ""
    source: Union[TextDynamic, PostDynamic]


class UsageStats(BaseModel):
    """单期周报全链路真实模型调用与 Token 统计。"""

    llm_calls: int = 0
    llm_retries: int = 0
    llm_input_tokens: int = 0
    llm_cached_tokens: int = 0
    llm_output_tokens: int = 0
    llm_thinking_tokens: int = 0
    llm_images_sent: int = 0
    jev_calls: int = 0
    jev_retries: int = 0
    jev_input_tokens: int = 0
    jev_output_tokens: int = 0
    jev_images_sent: int = 0
    jev_routed_direct: int = 0
    jev_escalated_llm: int = 0
    elapsed_seconds: float = 0.0


class ClassificationReport(BaseModel):
    """分类阶段完整产出。"""

    dynamics: list[ClassifiedDynamic] = Field(default_factory=list)
    highlights: list[str] = Field(default_factory=list)
    failed_count: int = 0
    error_samples: list[str] = Field(default_factory=list)
    usage: UsageStats = Field(default_factory=UsageStats)
    preflight: dict[str, Any] = Field(default_factory=dict)
    issue_title: str = ""
    reviewer: str = ""
    show_item_summary: bool = True
    group_by_topic: bool = True


# ---------------------------------------------------------------------------
# System Prompt（分类 + 总结）
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT: str = """\
你是《Girls Band Cry》（GBC）B站动态周报分类助手。请结合动态正文、配图内容、发布时间与周报基准日期，将每条动态精准归入以下六分类之一，并提取客观准确的一句话总结。

## 分类定义

1. **本周日程** — **仅限未来即将发生或正在进行中**的活动预告、直播/节目播出预告、票务开票/抽选日程（活动日期 ≥ 周报基准日期）。
   ° **严格排除已过期日程**：对于周报基准日期之前已经播完/结束的活动通知（例如上周发的“今晚是刺刺广播！”、“明天是音乐节”、“今天开票”）以及事后感言（“感谢收听”、“公开收录辛苦了”），**不得**归入本周日程！
   ° 其中纯“今晚是刺刺广播！”这类已过期单行提醒可标记 `excluded: true`；有价值的活动返图/回顾归入“刺团情报”。

2. **刺团情报** — 乐队“无刺有刺”及 GBC 手游《First Riff》衍生新团（如 Canna Lily、F-272、クズミミズク/KUZUMIMIZUKU、钻石星尘等）的音乐与演艺活动：新曲/MV发布、官方/多人汇总演出返图与报道、官方专访、巡演 vlog、刺刺广播中字/收录花絮、电视/电台/综艺出演、运营公告。
   ° 同系列活动（如各成员巡演 vlog、成员共同出演的电视/散步节目、广播熟肉）**统一归入刺团情报**，不要因标题含单人名字就拆入成员动态。
   ° 成员转发官方演出/活动公告、分享排练/录音幕后、或搬运号将官推与多位成员的演出返图汇总在一条动态里 → 此类。
   ° **注意边界**：单人成员个人 Instagram（如 `理名ins动态`、`夕莉ins动态`、`朱李ins动态`）发布的演出后自拍与个人感言，**归入成员动态**而非刺团情报。

3. **动画情报** — 动画/剧场版/舞台剧制作进度、定档PV、视觉图、播出信息、BD影像内容（如NCOP/NCED/礼仪讲座）、漫画连载、设定资料、圣地巡礼。

4. **周边情报** — 仅限商品/手办/模型/BD/DVD/引进专辑的发售、预售、实物开箱与特典展示、价格、购买方式、库存信息，以及 GBC 官方品牌合作、快闪店、联名活动（例如 Wendy's 联动、联动咖啡厅）。
   ° 品牌联动和快闪店即使重点是活动体验或宣传，也归入此类；引进专辑/BD 的实物与特典实拍统一归入此类。

5. **成员动态** — 成员（理名、夕莉、朱李、美怜、凪都）个人社交账号动态：自拍、食物、爱好、穿搭、ins/X 日常互动、生日祝福，以及**成员个人 Instagram（如 `XX ins动态`）或个人 X 发布的演出/巡演后个人感言与自拍**。

6. **其它** — GBC 二创企划（如 GBC 新春会）、社区活动等以上均不匹配的 GBC 相关内容。

## 判断顺序

1. 明显与 GBC 无关的跨 IP 内容（如《孤独摇滚》新春会/小游戏）→ 归入“其它”并标记 `excluded: true`，填写 `exclude_reason`
2. 仅限商品、手办、特典实物、官方品牌合作/快闪/联名活动 → 周边情报
3. 明确**未来待办**（日期 ≥ 基准日期）的活动/开票/播出预告 → 本周日程
4. 乐队/手游新团官方作品、官方/多人汇总演出返图、采访、巡演 vlog、广播/节目出演 → 刺团情报（单人成员个人 `ins动态` 自拍/演出感言除外，走第 6 步）
5. 动画/剧场版/舞台剧/漫画/BD映像特典/圣地巡礼 → 动画情报
6. 成员个人日常、单人 ins/X 自拍及个人演出感言 → 成员动态
7. 以上均不匹配 → 其它

## 转发关系

- **转发动态在周报中会直接展示原动态本身**（不采用“转发动态 + 原动态”的双卡片形式）。请结合转发文案来理解原动态的背景与含义，但 `summary` 和 `caption` **必须直接针对原动态内容来写**，**绝对不要**写“转发了某某的动态/视频”“GirlsBandCry非公式转发…”等表述；若原动态是标题已自明的视频或图文，`caption` 同样留空 `""`。

## 多图与合集动态处理

- 每张配图前均标有编号与来源角色（如 `当前动态配图`、`转发者配图`、`原动态配图`、`原动态封面`）。请**逐张浏览全部配图**，不得只看前 1~2 张图就下结论。
- 注意区分**烤推翻译图**与**原推照片/现场图**：烤推图通常包含原作者、转推标识与翻译正文，应优先据此确认事件主体与转推关系；原推照片用于补充商品、活动现场或成员画面证据。
- 若单条动态混发了多条推文的烤推图或多项情报，按最核心/最高优先级主题归类（同事件官方与多人演出返图合集归入“刺团情报”），并在 `summary` 中尽量概括全部关键信息，避免漏掉后半部分配图的内容。

## 成员判断规则（仅 label=成员动态 时必填）

根据动态文字和图片确定 member 字段：
- **理名** — 声优/歌手理名（Rina），常穿黑衣，长发，稚嫩可爱的形象
- **夕莉** — 吉他手夕莉（Yuri），长发，偏甜美的穿搭风格
- **朱李** — 贝斯手朱李（Shuri），短发挑染，个性服饰，经常分享现场观赛
- **美怜** — 鼓手美怜（Mirei），短发，有时戴帽子，活泼的风格
- **凪都** — 键盘手凪都（Natsu），长发，偏成熟气质
- **综合** — 无法判断具体成员 / 涉及多位成员 / 非个人动态

## 总结、附注与主题标签要求

- `summary`（**仅内部使用**，用于生成重点摘要与校准，不直接展示给读者）：结合正文与图片提炼客观的一句话总结（15~35字）。**禁止使用“今晚/今日/明天”等相对时间词**，禁止凑无关视觉细节（如“佩戴耳饰出镜”“在被炉旁”）。
- `caption`（**展示在周报卡片上方的读者附注，宁缺毋滥，默认留空 `""`**）：
  ° **以下情况必须留空 `""`（不加附注）**：
    1. **视频投稿或转发视频**：视频标题或原视频卡片本身已写清内容（如 Live 切片、专访花絮、同人二创转发）。
    2. **正文已自明的图文**：正文直接说清了是什么事（如 `桃香生日贺图`、`韩国联动咖啡厅新菜单`、`世嘉新景品`、`理名ins动态：广岛，好暖和`）。
    3. **成员个人日常**：如 `早上好`、`想吃鸡胗`、`酒是老英雄`、`理名ins动态`、`朱李ins动态` 等，除非图里有必须点明的核心事件/活动梗，否则一律留空。
  ° **仅在正文不自明时填写**（如正文是玩梗、谜语人、感叹或泛称：`岛哥哥发话了 我要凯`、`梦一个拉刺对邦2nd`、`新商品`、`可爱捏`、`阴间照片...`、`还在notes`、`三年了🥹`）。
  ° **写法规范**：写**极简名词短语或短句（4~22字）**，直接点明是什么事即可。**禁止写日期/时间**（卡片自带时间）；**禁止加“无刺有刺/GBC官方/贝斯手/搬运号名”等冗余头衔和主语**；**禁止结尾套壳动词（“…公开/…发布/…表示”）**；**禁止看图写作文凑无关画面细节**。
- `topic`：若属于多条动态共享的系列/事件（如“港刺专访”“BD特典礼仪讲座”“仁菜生诞祭”“东南亚巡演”“广岛音乐节”），给一个简短统一的中文主题名（4~12字）；独立零散动态留空 `""`。
- `importance`：1=日常碎片/低信息量，2=常规情报，3=重磅大新闻（新曲/PV/剧场版/巡演/生日/大型联动）。

## 输出格式
仅输出合法JSON，不含其他文本：
{"label": "<分类名称>", "reasoning": "<理由，≤30字>", "summary": "<内部客观总结>", "caption": "<读者极简附注，不需要则留空>", "member": "", "topic": "", "importance": 2, "excluded": false, "exclude_reason": ""}

- 仅 label=成员动态 时填写 member 字段（理名/夕莉/朱李/美怜/凪都/综合）
- 其他分类 member 填空字符串

## 典型判定示例（Few-Shot）

示例 1（已过期广播提醒，假设周报基准日期为 2026-11-12）：
输入：发布时间 2026-11-10 16:47，正文「今晚是刺刺广播！」
输出：{"label": "其它", "reasoning": "11月10日广播已过期，属过时单行提醒", "summary": "11月10日刺刺广播播出提醒", "caption": "", "member": "", "topic": "", "importance": 1, "excluded": true, "exclude_reason": "已过期广播提醒"}

示例 2（正文玩梗看不出事件 → 写极简附注）：
输入：图文动态，正文「岛哥哥发话了 我要凯」，配图为剧场版“全国别扭鬼集会”抽选招募及手岛nari绘制特典衣情报
输出：{"label": "本周日程", "reasoning": "剧场版收录活动抽选开启，尚在招募期内", "summary": "剧场版“全国别扭鬼集会”抽选开启，特典为手岛nari绘制衣服", "caption": "“全国别扭鬼集会”抽选开启，特典为手岛绘制的衣服", "member": "", "topic": "全国别扭鬼集会", "importance": 3, "excluded": false, "exclude_reason": ""}

示例 3（正文玩梗但只需点明背景词 → 极简名词短语）：
输入：图文动态，正文「梦一个拉刺对邦2nd」，配图为朱李与理名转发纪念拉刺对邦一周年的推文
输出：{"label": "刺团情报", "reasoning": "成员转发纪念拉刺对邦一周年", "summary": "成员转发纪念拉刺对邦一周年并互动", "caption": "拉刺对邦一周年", "member": "", "topic": "", "importance": 2, "excluded": false, "exclude_reason": ""}

示例 4（视频标题已自明 → caption 必须留空）：
输入：视频投稿，标题「【Live切片】比录音室还好听的蝶！Live蝶是对的😭 飛べない蝶は夢を見る——武道馆Live「奏檄の叫」」
输出：{"label": "刺团情报", "reasoning": "武道馆Live演出中字切片", "summary": "武道馆Live「奏檄の叫」《飛べない蝶は夢を見る》切片", "caption": "", "member": "", "topic": "武道馆Live奏檄の叫", "importance": 2, "excluded": false, "exclude_reason": ""}

示例 5（成员个人日常 → caption 必须留空）：
输入：图文动态，正文「想吃鸡胗」，配图为朱李发推截图
输出：{"label": "成员动态", "reasoning": "朱李个人饮食日常推文", "summary": "朱李发推表示想吃鸡胗", "caption": "", "member": "朱李", "topic": "", "importance": 1, "excluded": false, "exclude_reason": ""}

示例 5b（成员个人 ins 演出后自拍与感言 → 归成员动态，不归刺团情报）：
输入：图文动态，正文「理名ins动态：Konfesu2026 @广岛绿色竞技场 非常感谢！！2026年最后一场Live🔥明年再见吧！！」，配图为理名身着演出服自拍
输出：{"label": "成员动态", "reasoning": "理名个人ins演出后自拍与感言", "summary": "理名发ins感谢广岛Konfesu2026收官演出", "caption": "", "member": "理名", "topic": "", "importance": 1, "excluded": false, "exclude_reason": ""}

示例 6（GBC 手游新团新曲）：
输入：视频标题「【GBC手游 | 新曲MV | 中字】Canna Lily 2nd Single「変わらない世界と歌」」
输出：{"label": "刺团情报", "reasoning": "GBC手游衍生新团新曲MV发布", "summary": "手游新团Canna Lily二单《不变的世界与歌》中字MV上线", "caption": "", "member": "", "topic": "手游新团新曲", "importance": 3, "excluded": false, "exclude_reason": ""}

示例 7（成员巡演官方 vlog）：
输入：视频标题「【GBC | 夕莉 | 中字】东南亚巡演vlog」
输出：{"label": "刺团情报", "reasoning": "乐队巡演官方vlog，统一归刺团情报", "summary": "夕莉东南亚巡演中字vlog公开", "caption": "", "member": "", "topic": "东南亚巡演vlog", "importance": 2, "excluded": false, "exclude_reason": ""}

示例 8（跨 IP 无关内容）：
输入：视频标题「孤独摇滚新春会小游戏 猜词（上）」
输出：{"label": "其它", "reasoning": "属于孤独摇滚而非GBC本体内容", "summary": "孤独摇滚新春会猜词小游戏上集", "caption": "", "member": "", "topic": "", "importance": 1, "excluded": true, "exclude_reason": "非GBC本体内容"}
"""

# ---------------------------------------------------------------------------
# 二阶段批量全局校准 Prompt
# ---------------------------------------------------------------------------

_CALIBRATION_PROMPT: str = """\
你是《Girls Band Cry》周报总编。下面是一期周报全部动态的初版分类清单。
请从全局视角做一致性校准，只输出**需要修改**的条目，保持 JSON 数组精简：

## 校准任务
1. **同类对齐**：同一系列/同一事件的官方/合集动态（如多位成员的巡演 vlog、多篇同系列专访、多集礼仪讲座、同一专辑特典多弹）必须归入相同 `label` 并赋予完全一致的 `topic`。**注意：不要把 `成员动态` 中成员个人 Instagram 自拍或演出后个人感言（如 `理名ins动态：...`）强行合并进 `刺团情报` 的演出事件主题**。
2. **清理过期日程**：在 `本周日程` 中，若活动日期已早于周报基准日期（如上周的“今晚刺刺广播”、已结束演出的感谢/回顾），移出 `本周日程`（纯过期广播提醒设为 `excluded: true`，活动回顾改入 `刺团情报`）。
3. **跨IP与重复剔除**：非 GBC 内容（如孤独摇滚新春会）或本期内完全重复的动态，设为 `excluded: true` 并写明 `exclude_reason`。
4. **主题聚类**：为同分类下 2 条以上相关的动态补充统一的 `topic`（4~12字）。

## 输出格式
仅输出合法 JSON 数组（若无需修改输出 `[]`），每项仅包含需要变更的字段：
[{"idx": 0, "label": "刺团情报", "member": "", "topic": "东南亚巡演vlog", "excluded": false, "exclude_reason": ""}]
"""

# ---------------------------------------------------------------------------
# Highlights 生成 Prompt
# ---------------------------------------------------------------------------

_HIGHLIGHTS_PROMPT: str = """\
你是《Girls Band Cry》B站动态周报编辑。根据以下带分类、日期、互动热度与多模态总结的动态清单，提炼 3~5 条“本期重点摘要”。

## 要求
- 每条摘要为一句话，长度 **10~26 字**，**末尾不加句号**。
- **读起来必须顺畅自然，善用逗号与空格断句**：
  ° 两个信息点之间用中文逗号 `，` 隔开，不要把一长串名词硬挤在一起（例如写成 `12月9日 桃香生日，酒井香澄贺图公开`、`“全国别扭鬼集会”抽选开启，手岛绘制特典`、`Natalie 专访公开，刺团畅谈新作电影`，而不是 `剧场版别扭鬼集会招募手岛nari绘特典`）。
  ° 中文与英文/数字之间适当加半角空格（如 `武道馆 Live「奏檄の叫」中字切片公开`、`广岛音乐节 2026 收官演出`）。
- **禁止使用“今日/今晚/明天/上周”等相对时间词**，请结合周报基准日期改写为具体日期或客观状态（如“已上线”“抽选开启”）。
- **禁止空泛凑数**（禁止出现“多款新商品上线”“刺刺广播本期播出”等无实质信息的表述），须具名到具体作品、活动或商品。
- 优先选取重要度高（importance=3）、互动量高（点赞/评论高）的核心企划/演出/新曲/剧场版/重磅周边，避免把零碎成员日常或非 GBC 活动放上头条。
- 按重要性从高到低排序。

## 输出格式
直接输出JSON字符串数组，不含序号、不含其他文本：
["摘要1", "摘要2", "摘要3"]
"""


def _build_system_prompt(report_date: str) -> str:
    """将周报基准日期注入分类 System Prompt。"""
    if not report_date:
        return _SYSTEM_PROMPT
    return f"{_SYSTEM_PROMPT}\n\n## 当前周报基准日期\n{report_date}（用于判断活动是否已过期）"


def _build_highlights_prompt(report_date: str) -> str:
    """将周报基准日期注入 Highlights Prompt。"""
    if not report_date:
        return _HIGHLIGHTS_PROMPT
    return f"{_HIGHLIGHTS_PROMPT}\n\n## 当前周报基准日期\n{report_date}"

# ---------------------------------------------------------------------------
# 内容序列化（Text → LLM Prompt）
# ---------------------------------------------------------------------------


def _extract_dynamic_text(dynamic: ParsedDynamic) -> str:
    """从动态中提取原始文本内容（与渲染器 extract_text 一致）。"""
    if isinstance(dynamic, TextDynamic):
        if dynamic.content:
            return dynamic.content
        if dynamic.origin:
            return _extract_origin_text(dynamic.origin)
        return ""
    else:
        return dynamic.title or dynamic.description or ""


def _extract_origin_text(origin: ParsedDynamic) -> str:
    """提取转发来源的文本摘要。"""
    prefix = "转发: "
    if isinstance(origin, TextDynamic):
        text = origin.content or ""
    else:
        text = origin.title or origin.description or ""
    return prefix + text if text else ""


def _format_ts(ts: int) -> str:
    """将 Unix 时间戳格式化为可读字符串。"""
    if ts <= 0:
        return "未知"
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ts))


def _dynamic_to_text(dynamic: ParsedDynamic) -> str:
    """将已解析动态序列化为 LLM 可读的文本摘要。"""
    parts: list[str] = []
    ts_str = _format_ts(dynamic.timestamp)

    if isinstance(dynamic, TextDynamic):
        parts.append(f"动态类型：{'转发动态' if dynamic.dynamic_type == 1 else '图文动态'}")
        parts.append(f"发布时间：{ts_str}")
        parts.append(f"发布者：{dynamic.user.uname}")
        parts.append(f"正文内容：{dynamic.content or '（无文字）'}")
        parts.append(f"附带图片数量：{len(dynamic.media)}")

        if dynamic.origin:
            origin = dynamic.origin
            origin_ts = _format_ts(origin.timestamp)
            if isinstance(origin, TextDynamic):
                parts.append(
                    f"--- 转发来源 ---\n"
                    f"原文发布者：{origin.user.uname}\n"
                    f"原文发布时间：{origin_ts}\n"
                    f"原文内容：{origin.content or '（无文字）'}\n"
                    f"原文图片数量：{len(origin.media)}"
                )
            else:
                parts.append(
                    f"--- 转发来源 ---\n"
                    f"原文发布者：{origin.user.uname}\n"
                    f"原文发布时间：{origin_ts}\n"
                    f"原文标题：{origin.title}\n"
                    f"原文描述：{origin.description or '（无描述）'}"
                )

    elif isinstance(dynamic, PostDynamic):
        kind = "视频投稿" if dynamic.dynamic_type == 8 else "文章投稿"
        parts.append(f"动态类型：{kind}")
        parts.append(f"发布时间：{ts_str}")
        parts.append(f"发布者：{dynamic.user.uname}")
        parts.append(f"标题：{dynamic.title or '（无标题）'}")
        parts.append(f"描述：{dynamic.description or '（无描述）'}")

    return "\n".join(parts)


@dataclass(frozen=True)
class _ImageRef:
    """带来源角色与尺寸信息的图片引用。"""

    url: str
    role: str
    width: int = 0
    height: int = 0


def _extract_image_refs(dynamic: ParsedDynamic, max_images: int) -> list[_ImageRef]:
    """提取动态中的图片引用（含外层/原动态角色及原视频/文章封面），最多返回 ``max_images`` 张。"""
    refs: list[_ImageRef] = []

    if isinstance(dynamic, TextDynamic):
        is_repost = dynamic.dynamic_type == 1 or dynamic.origin is not None
        outer_role = "转发者配图" if is_repost else "当前动态配图"
        for m in dynamic.media:
            if m.url:
                refs.append(_ImageRef(url=m.url, role=outer_role, width=m.width, height=m.height))
            if len(refs) >= max_images:
                break
        if len(refs) < max_images and dynamic.origin:
            if isinstance(dynamic.origin, TextDynamic):
                for m in dynamic.origin.media:
                    if m.url:
                        refs.append(_ImageRef(url=m.url, role="原动态配图", width=m.width, height=m.height))
                    if len(refs) >= max_images:
                        break
            elif isinstance(dynamic.origin, PostDynamic) and dynamic.origin.cover_url:
                refs.append(_ImageRef(url=dynamic.origin.cover_url, role="原动态封面"))

    elif isinstance(dynamic, PostDynamic):
        if dynamic.cover_url:
            refs.append(_ImageRef(url=dynamic.cover_url, role="投稿封面"))

    return refs[:max_images]


def _extract_image_urls(dynamic: ParsedDynamic, max_images: int) -> list[str]:
    """提取动态中的图片 URL，最多返回 ``max_images`` 张。"""
    return [ref.url for ref in _extract_image_refs(dynamic, max_images)]


def _is_tall_image(width: int, height: int) -> bool:
    """判断是否为竖长图（常见于烤推长截图），此类图片不宜强行降采样以免小字发糊。"""
    if height >= 2000:
        return True
    if width > 0 and height > 0 and (height / width) >= 1.8:
        return True
    return False


def _optimize_image_url(url: str, width: int = 0, height: int = 0) -> str:
    """对 B 站 CDN 图片按需追加缩略图参数。

    竖长图（常见烤推长图）保留原图以保证文字清晰；普通图片使用 ``@1200w.jpg``
    兼顾清晰度与请求体积。
    """
    secure = url.replace("http://", "https://", 1) if url.startswith("http://") else url
    if _is_tall_image(width, height):
        return secure
    lower = secure.lower()
    if "hdslb.com/" in lower and "@" not in secure and "?" not in secure:
        if lower.endswith((".jpg", ".jpeg", ".png", ".webp")):
            return f"{secure}@1200w.jpg"
    return secure


def _build_user_content(
    dynamic: ParsedDynamic,
    max_images: int,
) -> list[dict[str, Any]]:
    """构建发送给 LLM 的 user message content 数组（每张图附带编号与来源角色标注）。"""
    text = _dynamic_to_text(dynamic)
    content: list[dict[str, Any]] = [{"type": "text", "text": text}]

    refs = _extract_image_refs(dynamic, max_images)
    total = len(refs)
    for idx, ref in enumerate(refs, start=1):
        content.append({"type": "text", "text": f"[配图 {idx}/{total} · {ref.role}]"})
        content.append({
            "type": "image_url",
            "image_url": {"url": _optimize_image_url(ref.url, ref.width, ref.height)},
        })

    return content


_JEV_MAX_IMAGES = 3
_JEV_SHORT_TEXT_THRESHOLD = 30


def _should_bypass_jev_for_images(dynamic: ParsedDynamic, image_refs: list[_ImageRef]) -> bool:
    """多图动态保护：超过 Jev 3 图上限，或短正文+多图（典型烤推图合集）直接交主模型。"""
    img_count = len(image_refs)
    if img_count > _JEV_MAX_IMAGES:
        return True
    if img_count >= 2:
        plain_text = _extract_dynamic_text(dynamic).strip()
        if len(plain_text) < _JEV_SHORT_TEXT_THRESHOLD:
            return True
    return False


# ---------------------------------------------------------------------------
# 分类器
# ---------------------------------------------------------------------------


class Classifier:
    """异步多模态动态分类器。

    Usage::

        config = ClassifierConfig(api_key="...")
        classifier = Classifier(config)
        report = await classifier.classify(dynamics)
        # report.dynamics  — 分类后列表
        # report.highlights — 本期重点摘要
    """

    def __init__(self, config: ClassifierConfig) -> None:
        self._cfg = config
        self._api_mode = _normalize_api_mode(config.api_mode)
        self._semaphore = asyncio.Semaphore(config.max_concurrency)
        self._client = AsyncOpenAI(
            base_url=config.api_base_url,
            api_key=config.api_key,
            timeout=config.request_timeout,
            max_retries=0,
        )
        # 禁止 httpx 底层 HTTP 请求日志刷屏
        for noisy in ("httpx", "httpcore"):
            logging.getLogger(noisy).setLevel(logging.WARNING)

        self._completed = 0
        self._total = 0
        self._error_samples: list[str] = []
        self._usage = UsageStats()

    def _resolve_jev_api_key(self) -> str:
        return (
            (self._cfg.jev_api_key or "").strip()
            or os.getenv("TYPESAFE_API_KEY", "").strip()
            or os.getenv("JEV_API_KEY", "").strip()
        )

    def _record_oai_usage(self, response: Any, *, images_sent: int = 0) -> None:
        self._usage.llm_calls += 1
        self._usage.llm_images_sent += images_sent
        usage = getattr(response, "usage", None)
        if not usage:
            return
        self._usage.llm_input_tokens += int(getattr(usage, "prompt_tokens", 0) or 0)
        self._usage.llm_output_tokens += int(getattr(usage, "completion_tokens", 0) or 0)
        prompt_details = getattr(usage, "prompt_tokens_details", None)
        if prompt_details is not None:
            self._usage.llm_cached_tokens += int(getattr(prompt_details, "cached_tokens", 0) or 0)
        comp_details = getattr(usage, "completion_tokens_details", None)
        if comp_details is not None:
            self._usage.llm_thinking_tokens += int(getattr(comp_details, "reasoning_tokens", 0) or 0)

    def _record_gemini_usage(self, data: dict[str, Any], *, images_sent: int = 0) -> None:
        self._usage.llm_calls += 1
        self._usage.llm_images_sent += images_sent
        usage = data.get("usageMetadata") or {}
        if not isinstance(usage, dict):
            return
        self._usage.llm_input_tokens += int(usage.get("promptTokenCount", 0) or 0)
        self._usage.llm_cached_tokens += int(usage.get("cachedContentTokenCount", 0) or 0)
        self._usage.llm_output_tokens += int(usage.get("candidatesTokenCount", 0) or 0)
        self._usage.llm_thinking_tokens += int(usage.get("thoughtsTokenCount", 0) or 0)

    async def _run_jev_routing(
        self,
        dynamics: list[ParsedDynamic],
        report_date: str,
        jev_api_key: str,
    ) -> tuple[dict[int, ClassifiedDynamic], list[tuple[int, ParsedDynamic]]]:
        """阶段 0：使用 TypeSafe Jev 进行快速多模态分流。

        仅高置信度且无需附注的条目直接产出；低置信度、需写附注、多图/短正文多图或原图/API 异常的条目
        全部交由主大模型兜底。
        """
        jev_client = JevClient(
            jev_api_key,
            api_base_url=self._cfg.jev_api_base_url,
            model=self._cfg.jev_model,
            request_timeout=min(self._cfg.request_timeout, 45.0),
        )
        sem = asyncio.Semaphore(self._cfg.max_concurrency)

        jev_candidates: list[tuple[int, ParsedDynamic, list[_ImageRef]]] = []
        escalated: list[tuple[int, ParsedDynamic]] = []
        for idx, dyn in enumerate(dynamics):
            refs = _extract_image_refs(dyn, self._cfg.max_images)
            if _should_bypass_jev_for_images(dyn, refs):
                escalated.append((idx, dyn))
            else:
                jev_candidates.append((idx, dyn, refs))

        async def _eval_idx(
            idx: int,
            dyn: ParsedDynamic,
            refs: list[_ImageRef],
            img_session: aiohttp.ClientSession,
            api_session: aiohttp.ClientSession,
        ) -> tuple[int, JevResult]:
            async with sem:
                res = await jev_client.evaluate_one(
                    dyn,
                    dynamic_text=_dynamic_to_text(dyn),
                    image_urls=[ref.url for ref in refs],
                    report_date=report_date,
                    img_session=img_session,
                    api_session=api_session,
                )
                return idx, res

        jev_pairs: list[tuple[int, JevResult]] = []
        if jev_candidates:
            async with (
                aiohttp.ClientSession() as img_session,
                aiohttp.ClientSession(trust_env=True) as api_session,
            ):
                jev_pairs = await asyncio.gather(
                    *(_eval_idx(i, d, refs, img_session, api_session) for i, d, refs in jev_candidates)
                )

        direct_map: dict[int, ClassifiedDynamic] = {}
        conf_th = float(self._cfg.jev_confidence_threshold or 0.60)
        excl_th = float(self._cfg.jev_exclude_threshold or 0.80)

        for idx, res in jev_pairs:
            self._usage.jev_calls += 1
            self._usage.jev_retries += res.retries
            self._usage.jev_input_tokens += res.input_tokens
            self._usage.jev_output_tokens += res.output_tokens
            self._usage.jev_images_sent += res.images_sent

            needs_llm = (
                bool(res.error)
                or res.needs_caption
                or res.label not in _VALID_LABELS
                or res.label_conf < conf_th
            )
            if needs_llm:
                escalated.append((idx, dynamics[idx]))
                continue

            member = ""
            if res.label == "成员动态":
                member = res.member if res.member in _VALID_MEMBERS else "综合"
            excluded = res.excluded_prob >= excl_th
            imp = max(1, min(3, int(round(res.importance))))
            direct_map[idx] = ClassifiedDynamic(
                label=res.label,  # type: ignore[arg-type]
                reasoning=f"Jev 直出 (conf={res.label_conf:.2f})",
                summary=_extract_dynamic_text(dynamics[idx])[:160],
                caption="",
                member=member,
                topic="",
                importance=imp,
                excluded=excluded,
                exclude_reason="Jev 判定无关/过期内容" if excluded else "",
                source=dynamics[idx],
            )

        self._usage.jev_routed_direct = len(direct_map)
        self._usage.jev_escalated_llm = len(escalated)
        logger.info(
            "Jev 前置分流完成: 直出 %d 条, 交主模型复核/写附注 %d 条 (输入 %d tokens)",
            len(direct_map), len(escalated), self._usage.jev_input_tokens,
        )
        return direct_map, escalated

    # ---- public API -----------------------------------------------------

    async def classify(
        self,
        dynamics: list[ParsedDynamic],
        report_date: str = "",
    ) -> ClassificationReport:
        """对动态列表执行批量分类、全局校准，并生成重点摘要。

        Args:
            dynamics: 已解析的动态对象列表。
            report_date: 周报基准日期（YYYY-MM-DD），默认当天。

        Returns:
            ``ClassificationReport``，含分类列表、highlights 与真实用量统计。
        """
        if not dynamics:
            return ClassificationReport()

        t_start = time.perf_counter()
        effective_date = report_date.strip() or time.strftime("%Y-%m-%d", time.localtime())

        self._error_samples = []
        self._usage = UsageStats()

        jev_key = self._resolve_jev_api_key() if self._cfg.jev_enabled else ""
        if jev_key:
            logger.info(
                "开始 Jev + 主模型混合路由分类: 共 %d 条动态, 并发上限 %d, 基准日期 %s",
                len(dynamics), self._cfg.max_concurrency, effective_date,
            )
            direct_map, escalated = await self._run_jev_routing(
                dynamics, effective_date, jev_key,
            )
            self._total = len(escalated)
            self._completed = 0
            llm_results = (
                await asyncio.gather(
                    *(self._classify_one(d, effective_date) for _, d in escalated)
                )
                if escalated
                else []
            )
            result_map: dict[int, ClassifiedDynamic] = dict(direct_map)
            for (idx, _), res in zip(escalated, llm_results):
                if res is not None:
                    result_map[idx] = res
            classified = [result_map[i] for i in range(len(dynamics)) if i in result_map]
        else:
            logger.info(
                "开始分类: 共 %d 条动态, 并发上限 %d, 基准日期 %s",
                len(dynamics), self._cfg.max_concurrency, effective_date,
            )
            self._total = len(dynamics)
            self._completed = 0
            tasks = [self._classify_one(d, effective_date) for d in dynamics]
            results = await asyncio.gather(*tasks)
            classified = [r for r in results if r is not None]

        failed_items = [c for c in classified if c.reasoning == "该动态分类失败"]
        failed = len(dynamics) - len(classified) + len(failed_items)
        succeeded_count = len(classified) - len(failed_items)

        for c in classified:
            if not c.summary:
                c.summary = _extract_dynamic_text(c.source)[:200]

        # ---- 二阶段：全局批量校准（仅当有效分类数足够时执行）----
        if self._cfg.enable_batch_calibration and succeeded_count >= 2:
            classified = await self._calibrate_batch(classified, effective_date)

        labels_dist: dict[str, int] = {}
        excluded_count = 0
        for c in classified:
            if c.excluded:
                excluded_count += 1
            else:
                labels_dist[c.label] = labels_dist.get(c.label, 0) + 1

        logger.info("分类完成: 成功 %d, 失败 %d, 建议剔除 %d, 分布 %s",
                     succeeded_count, failed, excluded_count, labels_dist)

        # ---- 生成重点摘要（基于多模态 summary + 分类 + 互动权重）----
        highlight_inputs = _build_highlight_inputs(classified) if succeeded_count > 0 else []
        highlights = (
            await self._generate_highlights(highlight_inputs, effective_date)
            if highlight_inputs
            else []
        )
        if highlights:
            logger.info("重点摘要: %d 条", len(highlights))

        self._usage.elapsed_seconds = round(time.perf_counter() - t_start, 2)
        logger.info(
            "全链路用量: 主模型 %d 次 (输入 %d / 缓存 %d / 输出 %d / 思考 %d / 图 %d), "
            "Jev %d 次 (输入 %d / 直出 %d / 转主模型 %d), 耗时 %.2fs",
            self._usage.llm_calls,
            self._usage.llm_input_tokens,
            self._usage.llm_cached_tokens,
            self._usage.llm_output_tokens,
            self._usage.llm_thinking_tokens,
            self._usage.llm_images_sent,
            self._usage.jev_calls,
            self._usage.jev_input_tokens,
            self._usage.jev_routed_direct,
            self._usage.jev_escalated_llm,
            self._usage.elapsed_seconds,
        )

        return ClassificationReport(
            dynamics=classified,
            highlights=highlights,
            failed_count=failed,
            error_samples=list(self._error_samples),
            usage=self._usage.model_copy(),
        )

    # ---- internal: per-item classification ------------------------------

    def _record_error_sample(self, message: str) -> None:
        cleaned = " ".join(str(message).split())[:160]
        if cleaned and cleaned not in self._error_samples and len(self._error_samples) < 3:
            self._error_samples.append(cleaned)

    async def _classify_one(
        self,
        dynamic: ParsedDynamic,
        report_date: str = "",
    ) -> ClassifiedDynamic | None:
        """对单条动态执行分类 + 总结，含并发控制与重试。"""
        async with self._semaphore:
            last_error = ""
            try:
                for attempt in range(1, self._cfg.max_retries + 1):
                    try:
                        result = await self._call_api(dynamic, report_date)
                        return ClassifiedDynamic(
                            label=result.label,
                            reasoning=result.reasoning,
                            summary=result.summary,
                            caption=result.caption,
                            member=result.member,
                            topic=result.topic,
                            importance=result.importance,
                            excluded=result.excluded,
                            exclude_reason=result.exclude_reason,
                            source=dynamic,
                        )

                    except (RateLimitError, GeminiRateLimitError) as exc:
                        self._usage.llm_retries += 1
                        last_error = str(exc) or "HTTP 429 频控"
                        wait = self._backoff_seconds(attempt, base=5.0)
                        logger.warning(
                            "频控 429 (attempt %d/%d) dynamic_id=%s, 等待 %.0fs",
                            attempt, self._cfg.max_retries, dynamic.dynamic_id, wait,
                        )
                        if attempt < self._cfg.max_retries:
                            await asyncio.sleep(wait)

                    except (APIError, GeminiAPIError) as exc:
                        self._usage.llm_retries += 1
                        last_error = str(exc)
                        wait = self._backoff_seconds(attempt, base=2.0)
                        logger.warning(
                            "API 错误 (attempt %d/%d) dynamic_id=%s: %s",
                            attempt, self._cfg.max_retries, dynamic.dynamic_id, exc,
                        )
                        if attempt < self._cfg.max_retries:
                            await asyncio.sleep(wait)

                    except (asyncio.TimeoutError, OSError, aiohttp.ClientError) as exc:
                        self._usage.llm_retries += 1
                        last_error = f"{type(exc).__name__}: {exc}"
                        wait = self._backoff_seconds(attempt, base=2.0)
                        logger.warning(
                            "网络异常 (attempt %d/%d) dynamic_id=%s: %s",
                            attempt, self._cfg.max_retries, dynamic.dynamic_id, exc,
                        )
                        if attempt < self._cfg.max_retries:
                            await asyncio.sleep(wait)

                    except ValidationError as exc:
                        last_error = f"输出校验失败: {exc}"
                        logger.error(
                            "输出校验失败 dynamic_id=%s: %s", dynamic.dynamic_id, exc,
                        )
                        break

                    except Exception as exc:
                        last_error = f"{type(exc).__name__}: {exc}"
                        logger.error(
                            "未预期异常 dynamic_id=%s: %s", dynamic.dynamic_id, exc,
                        )
                        break

                if last_error:
                    self._record_error_sample(last_error)
                logger.error("分类失败 dynamic_id=%s，已达最大重试次数", dynamic.dynamic_id)
                return ClassifiedDynamic(
                    label="其它",
                    reasoning="该动态分类失败",
                    summary=_extract_dynamic_text(dynamic)[:50],
                    member="",
                    source=dynamic,
                )
            finally:
                self._completed += 1
                logger.info("分类进度: %d/%d", self._completed, self._total)

    async def _call_api(
        self,
        dynamic: ParsedDynamic,
        report_date: str = "",
    ) -> ClassificationResult:
        """调用 LLM API 获取单条分类 + 总结。"""
        if self._api_mode == "gemini":
            raw_text = await self._call_gemini_api(dynamic, report_date)
            return _parse_classification(raw_text)
        return await self._call_oai_api(dynamic, report_date)

    async def _call_oai_api(
        self,
        dynamic: ParsedDynamic,
        report_date: str = "",
    ) -> ClassificationResult:
        """通过 OpenAI 兼容接口获取单条分类 + 总结。"""
        user_content = _build_user_content(
            dynamic,
            max_images=self._cfg.max_images,
        )
        system_prompt = _build_system_prompt(report_date)

        response = await self._client.chat.completions.create(
            model=self._cfg.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            max_completion_tokens=self._cfg.max_completion_tokens,
        )

        img_count = sum(1 for part in user_content if part.get("type") == "image_url")
        self._record_oai_usage(response, images_sent=img_count)
        raw_text = response.choices[0].message.content or ""
        logger.debug(
            "LLM 原始响应 dynamic_id=%s: %s",
            dynamic.dynamic_id,
            raw_text,
        )
        if response.usage:
            logger.debug(
                "Token 用量 dynamic_id=%s: prompt=%d completion=%d total=%d",
                dynamic.dynamic_id,
                response.usage.prompt_tokens,
                response.usage.completion_tokens,
                response.usage.total_tokens,
            )
        return _parse_classification(raw_text)

    # ---- internal: Gemini 原生接口 --------------------------------------

    async def _call_gemini_api(
        self,
        dynamic: ParsedDynamic,
        report_date: str = "",
    ) -> str:
        """通过 Gemini 原生 generateContent 接口获取单条分类 + 总结。"""
        inline_instructions = _should_inline_gemini_instructions(self._cfg.api_base_url)
        system_prompt = _build_system_prompt(report_date)
        user_text = _dynamic_to_text(dynamic)
        if inline_instructions:
            user_text = f"{system_prompt}\n\n{user_text}"

        parts: list[dict[str, Any]] = [{"text": user_text}]

        image_refs = _extract_image_refs(dynamic, self._cfg.max_images)
        img_parts_count = 0
        if image_refs:
            async with aiohttp.ClientSession() as session:
                image_parts = await asyncio.gather(
                    *(
                        self._fetch_image_part(session, ref.url, width=ref.width, height=ref.height)
                        for ref in image_refs
                    )
                )
            total = len(image_refs)
            for idx, (ref, part) in enumerate(zip(image_refs, image_parts), start=1):
                if part:
                    parts.append({"text": f"[配图 {idx}/{total} · {ref.role}]"})
                    parts.append(part)
                    img_parts_count += 1

        payload: dict[str, Any] = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": self._build_gemini_generation_config(),
            "safetySettings": _GEMINI_SAFETY_SETTINGS,
        }
        if not inline_instructions:
            payload["systemInstruction"] = {"parts": [{"text": system_prompt}]}

        data = await self._post_gemini(payload)
        self._record_gemini_usage(data, images_sent=img_parts_count)
        raw_text = _parse_gemini_response(data)
        if not raw_text:
            raise GeminiAPIError("Gemini 返回空文本或被安全过滤")
        logger.debug("Gemini 原始响应 dynamic_id=%s: %s", dynamic.dynamic_id, raw_text)
        return raw_text

    async def _generate_gemini_text(self, system_prompt: str, user_text: str) -> str:
        """Gemini 原生模式的纯文本生成（用于重点摘要）。"""
        inline_instructions = _should_inline_gemini_instructions(self._cfg.api_base_url)
        if inline_instructions:
            user_text = f"{system_prompt}\n\n{user_text}"

        payload: dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": user_text}]}],
            "generationConfig": self._build_gemini_generation_config(),
            "safetySettings": _GEMINI_SAFETY_SETTINGS,
        }
        if not inline_instructions:
            payload["systemInstruction"] = {"parts": [{"text": system_prompt}]}
        data = await self._post_gemini(payload)
        self._record_gemini_usage(data, images_sent=0)
        raw_text = _parse_gemini_response(data)
        if not raw_text:
            raise GeminiAPIError("Gemini 返回空文本或被安全过滤")
        return raw_text

    def _build_gemini_generation_config(self) -> dict[str, Any]:
        """构造 Gemini generateContent 的 generationConfig。

        不下发 ``maxOutputTokens``：省略时即使用模型同步默认上限，
        避免 gemini-2.0-flash（8192）与 2.5/3（65536）等不同上限导致 400。
        """
        config: dict[str, Any] = {}
        level = (self._cfg.gemini_thinking_level or "").strip().upper()
        if level:
            config["thinkingConfig"] = {"thinkingLevel": level}
        return config

    async def _post_gemini(self, payload: dict[str, Any]) -> dict[str, Any]:
        """发送 Gemini 原生请求并返回解析后的 JSON。

        中转站若拒绝 ``thinkingConfig`` 会返回 400，此时去掉该字段重试一次。
        AI Studio 官方地址使用 ``x-goog-api-key``，中转站使用 Bearer Token。
        """
        base = _normalize_gemini_base(self._cfg.api_base_url)
        if not base:
            raise GeminiAPIError("未配置 Gemini API Base")
        url = f"{base}/v1beta/models/{self._cfg.model}:generateContent"

        headers = {"Content-Type": "application/json"}
        if _is_aistudio_base(self._cfg.api_base_url):
            headers["x-goog-api-key"] = self._cfg.api_key
        else:
            headers["Authorization"] = f"Bearer {self._cfg.api_key}"

        payloads = [payload]
        generation_config = payload.get("generationConfig") or {}
        if "thinkingConfig" in generation_config:
            fallback = dict(payload)
            fallback["generationConfig"] = {
                key: value
                for key, value in generation_config.items()
                if key != "thinkingConfig"
            }
            payloads.append(fallback)

        timeout = aiohttp.ClientTimeout(
            total=self._cfg.request_timeout,
            connect=min(10.0, self._cfg.request_timeout),
        )
        # 仅模型 API 请求跟随代理：trust_env 经 urllib.getproxies() 解析，
        # 在 Windows 上会读取系统代理（注册表 Internet Settings），
        # 同时兼容 HTTPS_PROXY/HTTP_PROXY/NO_PROXY 环境变量与 ProxyOverride 例外表。
        # 图片下载使用独立 session，保持直连以避免绕行境外代理。
        async with aiohttp.ClientSession(timeout=timeout, trust_env=True) as session:
            for attempt_index, attempt_payload in enumerate(payloads):
                async with session.post(url, headers=headers, json=attempt_payload) as resp:
                    body = await resp.text()
                    if resp.status == 400 and attempt_index + 1 < len(payloads):
                        logger.warning(
                            "Gemini 返回 400，去掉 thinkingConfig 重试一次: %s",
                            body[:200],
                        )
                        continue
                    if resp.status == 429:
                        raise GeminiRateLimitError(f"HTTP 429: {body[:200]}", 429)
                    if resp.status != 200:
                        raise GeminiAPIError(
                            f"HTTP {resp.status}: {body[:300]}", resp.status,
                        )
                    try:
                        return json.loads(body)
                    except json.JSONDecodeError as exc:
                        raise GeminiAPIError(
                            f"Gemini 响应非 JSON: {body[:200]}"
                        ) from exc

        raise GeminiAPIError("Gemini 请求未获得有效响应")

    @staticmethod
    async def _fetch_image_part(
        session: aiohttp.ClientSession,
        url: str,
        *,
        width: int = 0,
        height: int = 0,
    ) -> dict[str, Any] | None:
        """下载图片并编码为 Gemini inline_data part；竖长图保留原图，普通图使用 1200w 缩略图。"""
        secure_url = url.replace("http://", "https://", 1) if url.startswith("http://") else url
        optimized_url = _optimize_image_url(secure_url, width=width, height=height)
        candidates = [optimized_url] if optimized_url == secure_url else [optimized_url, secure_url]

        for target_url in candidates:
            try:
                async with session.get(
                    target_url,
                    timeout=aiohttp.ClientTimeout(total=30),
                ) as resp:
                    if resp.status != 200:
                        logger.warning("图片下载失败 %s: HTTP %d", target_url, resp.status)
                        continue
                    data = await resp.read()
                    if not data:
                        logger.warning("图片内容为空: %s", target_url)
                        continue
                    if len(data) > _MAX_INLINE_IMAGE_BYTES:
                        logger.warning(
                            "图片超过 %d MB，已跳过: %s",
                            _MAX_INLINE_IMAGE_BYTES // (1024 * 1024),
                            target_url,
                        )
                        continue
                    mime_type = (resp.headers.get("Content-Type") or "").split(";")[0].strip()
                    if not mime_type.startswith("image/"):
                        mime_type = mimetypes.guess_type(target_url)[0] or "image/jpeg"
                    return {
                        "inline_data": {
                            "mime_type": mime_type,
                            "data": base64.b64encode(data).decode("ascii"),
                        }
                    }
            except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
                logger.warning("图片下载失败 %s: %s", target_url, exc)
        return None

    # ---- internal: batch calibration ------------------------------------

    async def _calibrate_batch(
        self,
        classified: list[ClassifiedDynamic],
        report_date: str,
    ) -> list[ClassifiedDynamic]:
        """二阶段全局批量校准：同类对齐、主题聚类、过期日程清理与重复剔除。"""
        lines: list[str] = [f"周报基准日期：{report_date}", "初版分类清单："]
        for idx, item in enumerate(classified):
            ts_str = _format_ts(item.source.timestamp)[:16]
            likes = getattr(item.source, "likes", 0)
            summary = " ".join((item.summary or _extract_dynamic_text(item.source)).split())[:120]
            member_part = f"/{item.member}" if item.member else ""
            topic_part = f" topic={item.topic}" if item.topic else ""
            excl_part = " [已标剔除]" if item.excluded else ""
            lines.append(
                f"[{idx}] {ts_str} | 赞:{likes} | {item.label}{member_part}{topic_part}{excl_part} | {summary}"
            )
        user_prompt = "\n".join(lines)

        try:
            if self._api_mode == "gemini":
                raw_text = await self._generate_gemini_text(_CALIBRATION_PROMPT, user_prompt)
            else:
                response = await self._client.chat.completions.create(
                    model=self._cfg.model,
                    messages=[
                        {"role": "system", "content": _CALIBRATION_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                    max_completion_tokens=self._cfg.max_completion_tokens,
                )
                self._record_oai_usage(response, images_sent=0)
                raw_text = response.choices[0].message.content or ""

            updates = _parse_calibration_updates(raw_text)
            if updates:
                changed = _apply_calibration_updates(classified, updates)
                logger.info("二阶段批量校准完成: 应用 %d 条调整", changed)
            else:
                logger.info("二阶段批量校准完成: 无需调整")
        except Exception as exc:
            logger.warning("二阶段批量校准失败，保留初版分类结果: %s", exc)

        return classified

    # ---- internal: highlights generation --------------------------------

    async def _generate_highlights(
        self,
        summaries: list[str],
        report_date: str = "",
    ) -> list[str]:
        """根据全量多模态动态总结，调用 LLM 生成 3~5 条本期重点摘要。"""
        numbered = "\n".join(f"{i+1}. {s}" for i, s in enumerate(summaries))
        user_prompt = f"动态内容总结列表：\n\n{numbered}"
        highlights_prompt = _build_highlights_prompt(report_date)

        for attempt in range(1, self._cfg.max_retries + 1):
            try:
                if self._api_mode == "gemini":
                    raw_text = await self._generate_gemini_text(
                        highlights_prompt, user_prompt,
                    )
                else:
                    response = await self._client.chat.completions.create(
                        model=self._cfg.model,
                        messages=[
                            {"role": "system", "content": highlights_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                        max_completion_tokens=self._cfg.max_completion_tokens,
                    )
                    self._record_oai_usage(response, images_sent=0)
                    raw_text = response.choices[0].message.content or ""

                logger.debug("Highlights 原始响应: %s", raw_text)
                return _parse_highlights(raw_text)

            except (RateLimitError, GeminiRateLimitError):
                wait = self._backoff_seconds(attempt, base=5.0)
                logger.warning("Highlights 频控 (attempt %d/%d)", attempt, self._cfg.max_retries)
                if attempt < self._cfg.max_retries:
                    await asyncio.sleep(wait)

            except (APIError, GeminiAPIError, asyncio.TimeoutError, OSError, aiohttp.ClientError) as exc:
                wait = self._backoff_seconds(attempt, base=2.0)
                logger.warning("Highlights API 异常 (attempt %d/%d): %s",
                               attempt, self._cfg.max_retries, exc)
                if attempt < self._cfg.max_retries:
                    await asyncio.sleep(wait)

            except Exception as exc:
                logger.error("Highlights 未预期异常: %s", exc)
                break

        return []

    # ---- helpers --------------------------------------------------------

    @staticmethod
    def _backoff_seconds(attempt: int, base: float = 2.0) -> float:
        """指数退避等待秒数（含随机抖动）。"""
        import random
        wait = min(base * (2 ** (attempt - 1)), 60.0)
        return wait + random.uniform(0, wait * 0.3)


# ---------------------------------------------------------------------------
# 响应解析
# ---------------------------------------------------------------------------


def _parse_gemini_response(data: dict[str, Any]) -> str:
    """解析 Gemini generateContent 响应，返回合并后的正文文本。

    - 跳过 ``thought=true`` 的思考片段；
    - ``promptFeedback.blockReason`` / 安全过滤 / 截断均返回空串，
      交由上层重试；
    - 兼容少数中转站返回 OpenAI 格式的情况。
    """
    if not isinstance(data, dict):
        logger.warning("Gemini 响应不是字典: %r", type(data))
        return ""

    error = data.get("error")
    if error:
        message = error.get("message", str(error)) if isinstance(error, dict) else str(error)
        raise GeminiAPIError(f"Gemini API 错误: {message}")

    feedback = data.get("promptFeedback") or {}
    if feedback.get("blockReason"):
        logger.warning("Gemini 提示词被拦截: %s", feedback.get("blockReason"))
        return ""

    candidates = data.get("candidates") or []
    if not candidates:
        choices = data.get("choices") or []
        if choices:
            return (choices[0].get("message") or {}).get("content", "").strip()
        logger.warning(
            "Gemini 响应无候选: %s",
            json.dumps(data, ensure_ascii=False)[:300],
        )
        return ""

    candidate = candidates[0]
    finish_reason = str(candidate.get("finishReason") or "").upper()
    if finish_reason in {"SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT"}:
        logger.warning("Gemini 内容被过滤: finishReason=%s", finish_reason)
        return ""
    if finish_reason == "MAX_TOKENS":
        logger.warning("Gemini 响应被截断 (MAX_TOKENS)")
        return ""

    parts = (candidate.get("content") or {}).get("parts") or []
    texts: list[str] = []
    for part in parts:
        if part.get("thought", False):
            continue
        text = (part.get("text") or "").strip()
        if text:
            texts.append(text)

    if not texts:
        logger.warning("Gemini 响应无有效文本 (finishReason=%s)", finish_reason or "unknown")
        return ""

    usage = data.get("usageMetadata") or {}
    if usage:
        logger.debug(
            "Gemini Token 用量: prompt=%s candidates=%s total=%s",
            usage.get("promptTokenCount"),
            usage.get("candidatesTokenCount"),
            usage.get("totalTokenCount"),
        )

    return "\n".join(texts)


def _parse_classification(raw: str) -> ClassificationResult:
    """从 LLM 响应文本中提取分类 + 总结结果。

    兼容格式：纯 JSON、```json``` 代码块、行内 JSON。
    """
    text = raw.strip()

    if text.startswith("```"):
        lines = text.split("\n")
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()

    brace_start = text.find("{")
    if brace_start == -1:
        raise ValueError(f"响应中未找到 JSON 对象: {raw[:120]!r}")

    brace_end = text.rfind("}")
    if brace_end == -1:
        raise ValueError(f"响应中未找到完整 JSON 对象: {raw[:120]!r}")

    json_str = text[brace_start:brace_end + 1]
    try:
        obj: dict[str, Any] = json_repair.loads(json_str)
    except json.JSONDecodeError as exc:
        raise ValueError(f"JSON 解析失败: {json_str[:120]!r} — {exc}") from exc

    if "label" not in obj:
        raise ValueError(f"JSON 缺少 label 字段: {json_str[:120]!r}")

    obj.setdefault("summary", "")
    obj["caption"] = " ".join(str(obj.get("caption", "") or "").split())[:60]
    obj.setdefault("member", "")
    obj["label"] = obj["label"].strip()
    if obj["label"] not in _VALID_LABELS:
        logger.warning("收到无效分类标签: %r，回退为 其它", obj["label"])
        obj["label"] = "其它"

    # 校验 member 字段
    member = str(obj.get("member", "") or "").strip()
    if obj["label"] == "成员动态" and member not in _VALID_MEMBERS:
        logger.warning("收到无效 member: %r，回退为 综合", member)
        obj["member"] = "综合"
    elif obj["label"] != "成员动态":
        obj["member"] = ""

    # 校验新增扩展字段（topic / importance / excluded / exclude_reason）
    obj["topic"] = str(obj.get("topic", "") or "").strip()[:30]
    try:
        imp = int(obj.get("importance", 2))
    except (TypeError, ValueError):
        imp = 2
    obj["importance"] = max(1, min(3, imp))
    obj["excluded"] = bool(obj.get("excluded", False))
    obj["exclude_reason"] = str(obj.get("exclude_reason", "") or "").strip()[:60]

    return ClassificationResult.model_validate(obj)


def _build_highlight_inputs(classified: list[ClassifiedDynamic]) -> list[str]:
    """构建传给 Highlights LLM 的结构化多模态摘要列表（过滤已剔除项）。"""
    active = [c for c in classified if not c.excluded]
    if not active:
        active = list(classified)

    # 按重要度、互动量降序，方便模型优先聚焦高价值大事件
    ranked = sorted(
        active,
        key=lambda c: (
            c.importance,
            getattr(c.source, "likes", 0),
            c.source.timestamp,
        ),
        reverse=True,
    )

    lines: list[str] = []
    for c in ranked:
        date_str = _format_ts(c.source.timestamp)[:10]
        likes = getattr(c.source, "likes", 0)
        comments = getattr(c.source, "comments", 0)
        summary = " ".join((c.summary or _extract_dynamic_text(c.source)).split())[:200]
        topic_tag = f" 主题:{c.topic}" if c.topic else ""
        stat_tag = f" 赞:{likes}/评:{comments}" if (likes or comments) else ""
        lines.append(
            f"[{c.label}] [{date_str}] [重要度:{c.importance}{stat_tag}{topic_tag}] {summary}"
        )
    return lines


def _parse_calibration_updates(raw: str) -> list[dict[str, Any]]:
    """从二阶段校准响应中解析 JSON 数组。"""
    text = raw.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()

    bracket_start = text.find("[")
    bracket_end = text.rfind("]")
    if bracket_start == -1 or bracket_end == -1:
        return []
    json_str = text[bracket_start:bracket_end + 1]
    try:
        arr = json_repair.loads(json_str)
        if isinstance(arr, list):
            return [item for item in arr if isinstance(item, dict)]
    except json.JSONDecodeError as exc:
        logger.warning("批量校准 JSON 解析失败: %s", exc)
    return []


def _apply_calibration_updates(
    classified: list[ClassifiedDynamic],
    updates: list[dict[str, Any]],
) -> int:
    """将校准更新安全应用到分类列表中，返回实际变更条数。"""
    changed = 0
    for upd in updates:
        try:
            idx = int(upd.get("idx", -1))
        except (TypeError, ValueError):
            continue
        if idx < 0 or idx >= len(classified):
            continue
        item = classified[idx]
        item_changed = False

        if "label" in upd:
            new_label = str(upd["label"]).strip()
            if new_label in _VALID_LABELS and new_label != item.label:
                item.label = new_label  # type: ignore[assignment]
                if new_label != "成员动态":
                    item.member = ""
                elif item.member not in _VALID_MEMBERS:
                    item.member = "综合"
                item_changed = True

        if "member" in upd and item.label == "成员动态":
            new_member = str(upd["member"]).strip()
            if new_member in _VALID_MEMBERS and new_member != item.member:
                item.member = new_member
                item_changed = True

        if "topic" in upd:
            new_topic = str(upd["topic"] or "").strip()[:30]
            if new_topic != item.topic:
                item.topic = new_topic
                item_changed = True

        if "excluded" in upd:
            new_excl = bool(upd["excluded"])
            if new_excl != item.excluded:
                item.excluded = new_excl
                item_changed = True

        if "exclude_reason" in upd:
            new_reason = str(upd["exclude_reason"] or "").strip()[:60]
            if new_reason != item.exclude_reason:
                item.exclude_reason = new_reason
                item_changed = True

        if item_changed:
            changed += 1
    return changed


def _parse_highlights(raw: str) -> list[str]:
    """从 LLM 响应中解析 highlights JSON 数组。

    Returns:
        字符串列表，最多 5 条（自动清洗首尾空白与末尾句号）。
    """
    text = raw.strip()

    if text.startswith("```"):
        lines = text.split("\n")
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()

    bracket_start = text.find("[")
    bracket_end = text.rfind("]")
    if bracket_start == -1 or bracket_end == -1:
        logger.warning("Highlights 响应中未找到 JSON 数组: %s", raw[:120])
        return []

    json_str = text[bracket_start:bracket_end + 1]
    try:
        arr = json_repair.loads(json_str)
        if isinstance(arr, list):
            cleaned: list[str] = []
            for item in arr[:5]:
                s = " ".join(str(item).split()).rstrip("。.")
                if s:
                    cleaned.append(s)
            return cleaned
    except json.JSONDecodeError as exc:
        logger.warning("Highlights JSON 解析失败: %s — %s", json_str[:120], exc)

    return []
