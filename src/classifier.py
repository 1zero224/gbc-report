"""大模型分类器（Classifier）。

异步多模态分类模块，利用 OpenAI 兼容接口对采集到的 B 站动态进行
六分类标注与内容总结，并基于全量动态生成本期重点摘要。
"""

from __future__ import annotations

import asyncio
import base64
import json
import json_repair
import logging
import mimetypes
import time
from typing import Any, Literal, Union

import aiohttp
from openai import AsyncOpenAI, APIError, RateLimitError
from pydantic import BaseModel, Field, ValidationError

from src.config import ClassifierConfig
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
        description="一句话内容总结",
    )
    member: str = Field(
        default="",
        description="属于哪位成员（仅成员动态），可选：综合/理名/夕莉/朱李/美怜/凪都",
    )


class ClassifiedDynamic(BaseModel):
    """带分类标注与内容总结的动态。"""

    label: ClassificationLabel
    reasoning: str = ""
    summary: str = ""
    member: str = ""
    source: Union[TextDynamic, PostDynamic]


class ClassificationReport(BaseModel):
    """分类阶段完整产出。"""

    dynamics: list[ClassifiedDynamic] = Field(default_factory=list)
    highlights: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# System Prompt（分类 + 总结）
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT: str = """\
你是《Girls Band Cry》B站动态分类助手。将每条动态归入以下分类之一。

## 分类定义

1. **本周日程** — 活动预告、直播时间、广播/节目播出通知等有时效性的日程内容。
   ° 明确提到具体日期/时间的近期活动优先归入此类。

2. **刺团情报** — 乐队"无刺有刺"的音乐活动：新曲/MV发布、演出报道、运营公告、联动合作（非商品）。
   ° 成员转发官方演出/活动信息、分享排练/录音幕后 → 此类。

3. **动画情报** — 动画制作进度、播出信息、漫画连载、设定资料、圣地巡礼。

4. **周边情报** — 仅限商品/BD/特典的发售、预售、价格、购买方式、库存信息，以及 GBC 官方品牌合作、联名活动（例如 Wendy's 联动）。
   ° 品牌联动即使重点是活动体验或宣传，也归入此类，不因没有单独商品价格而改分。

5. **成员动态** — 成员（理名、夕莉、朱李、美怜、凪都）个人日常：自拍、食物、爱好、感言、粉丝互动。

6. **其它** — 以上均不匹配。

## 判断顺序

1. GBC 商品、特典、官方品牌合作/联名活动 → 周边情报
2. 明确近期活动时间/日程 → 本周日程
3. 成员个人日常（非乐队活动）→ 成员动态
4. 乐队官方活动/作品/演出 → 刺团情报
5. 动画/漫画相关 → 动画情报
6. 以上均不匹配 → 其它

## 转发关系

如果输入中出现“已关联的外部推文来源”，必须区分源推文作者、转推者和当前 B 站动态作者；不要把转推者误写成源推文作者。图片只作为内容证据，不用于猜测作者身份。

如果输入中出现“本期手动烤推群来源清单”，它代表同一时间范围内手动烤推群收到烤推 BOT 回图的推文，只作为 GBC 事件、作者和转发关系的背景资料。它不表示清单中的任意推文一定对应当前 B 站动态；只有当前动态文字本身明确支持时，才可在当前动态总结中引用具体来源。不得把背景清单的作者写成当前 B 站动态发布者。

## 成员判断规则（仅 label=成员动态 时必填）

根据动态文字和图片确定 member 字段：
- **理名** — 声优/歌手理名（Rina），常穿黑衣，长发，稚嫩可爱的形象
- **夕莉** — 吉他手夕莉（Yuri），长发，偏甜美的穿搭风格
- **朱李** — 贝斯手朱李（Shuri），短发挑染，个性服饰，经常分享现场观赛
- **美怜** — 鼓手美怜（Mirei），短发，有时戴帽子，活泼的风格
- **凪都** — 键盘手凪都（Natsu），长发，偏成熟气质
- **综合** — 无法判断具体成员 / 涉及多位成员 / 非个人动态

## 输出格式
仅输出合法JSON，不含其他文本：
{"label": "<分类名称>", "reasoning": "<理由，≤30字>", "summary": "<结合动态正文和已关联来源的一句话总结>", "member": ""}

- 仅 label=成员动态 时填写 member 字段（理名/夕莉/朱李/美怜/凪都/综合）
- 其他分类 member 填空字符串
"""

# ---------------------------------------------------------------------------
# Highlights 生成 Prompt
# ---------------------------------------------------------------------------

_HIGHLIGHTS_PROMPT: str = """\
你是《Girls Band Cry》B站动态周报编辑。根据以下动态内容提炼2~5条"本期重点摘要"。

## 要求
- 每条摘要仅为一句话，不超过20字。
- 按重要性从高到低排序。

## 输出格式
直接输出JSON字符串数组，不含序号、不含其他文本：
["摘要1", "摘要2"]
"""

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


def _format_roast_sources(roast_sources: list[dict[str, Any]] | None) -> str:
    if not roast_sources:
        return ""
    lines = ["--- 本期手动烤推群来源清单（仅作背景，不与当前 B 站动态绑定）---"]
    sources = roast_sources[:80]
    for item in sources:
        author = item.get("author", {}) if isinstance(item.get("author"), dict) else {}
        reposter = item.get("reposter", {}) if isinstance(item.get("reposter"), dict) else {}
        tweet_id = str(item.get("tweet_id", "") or "")
        text = " ".join(str(item.get("text", "") or "").split())[:160]
        lines.append(
            f"推文ID：{tweet_id}；源作者：@{author.get('screen_name', '')}；"
            f"转推者：@{reposter.get('screen_name', '')}；关系：{item.get('relation', '')}\n"
            f"正文：{text}"
        )
    if len(roast_sources) > len(sources):
        lines.append(f"另有 {len(roast_sources) - len(sources)} 条来源未展开。")
    return "\n".join(lines)


def _dynamic_to_text(dynamic: ParsedDynamic, roast_context: str = "") -> str:
    """将已解析动态序列化为 LLM 可读的文本摘要。"""
    parts: list[str] = []
    ts_str = _format_ts(dynamic.timestamp)

    if dynamic.provenance_matches:
        parts.append("--- 已关联的外部推文来源（仅作证据，不替代当前动态）---")
        for match in dynamic.provenance_matches[:3]:
            author = match.get("author", {}) if isinstance(match, dict) else {}
            reposter = match.get("reposter", {}) if isinstance(match, dict) else {}
            parts.append(
                f"来源推文ID：{match.get('tweet_id', '')}\n"
                f"来源作者：{author.get('screen_name', '')}\n"
                f"转推者：{reposter.get('screen_name', '')}\n"
                f"来源关系：{match.get('relation', '')}\n"
                f"来源正文：{match.get('text', '')}"
            )

    if roast_context:
        parts.append(roast_context)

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


def _extract_image_urls(dynamic: ParsedDynamic, max_images: int) -> list[str]:
    """提取动态中的图片 URL，最多返回 ``max_images`` 张。"""
    urls: list[str] = []

    if isinstance(dynamic, TextDynamic):
        for m in dynamic.media:
            if m.url:
                urls.append(m.url)
            if len(urls) >= max_images:
                break
        if len(urls) < max_images and dynamic.origin:
            if isinstance(dynamic.origin, TextDynamic):
                for m in dynamic.origin.media:
                    if m.url:
                        urls.append(m.url)
                    if len(urls) >= max_images:
                        break

    elif isinstance(dynamic, PostDynamic):
        if dynamic.cover_url:
            urls.append(dynamic.cover_url)

    return urls[:max_images]


def _build_user_content(
    dynamic: ParsedDynamic,
    max_images: int,
    roast_context: str = "",
) -> list[dict[str, Any]]:
    """构建发送给 LLM 的 user message content 数组。"""
    text = _dynamic_to_text(dynamic, roast_context)
    content: list[dict[str, Any]] = [{"type": "text", "text": text}]

    for url in _extract_image_urls(dynamic, max_images):
        secure_url = url.replace("http://", "https://", 1) if url.startswith("http://") else url
        content.append({
            "type": "image_url",
            "image_url": {"url": secure_url},
        })

    return content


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

    # ---- public API -----------------------------------------------------

    async def classify(
        self,
        dynamics: list[ParsedDynamic],
        roast_sources: list[dict[str, Any]] | None = None,
    ) -> ClassificationReport:
        """对动态列表执行批量分类，并生成重点摘要。

        Args:
            dynamics: 已解析的动态对象列表。

        Returns:
            ``ClassificationReport``，含分类列表与 highlights。
        """
        if not dynamics:
            return ClassificationReport()

        roast_context = _format_roast_sources(roast_sources)

        logger.info("开始分类: 共 %d 条动态, 并发上限 %d",
                     len(dynamics), self._cfg.max_concurrency)

        self._total = len(dynamics)
        self._completed = 0

        tasks = [self._classify_one(d, roast_context) for d in dynamics]
        results = await asyncio.gather(*tasks)

        classified = [r for r in results if r is not None]
        failed = len(dynamics) - len(classified)

        src_texts: list[str] = []
        for c in classified:
            if not c.summary:
                c.summary = _extract_dynamic_text(c.source)[:200]
            src_texts.append(_dynamic_to_text(c.source)[:3000])

        labels_dist: dict[str, int] = {}
        for c in classified:
            labels_dist[c.label] = labels_dist.get(c.label, 0) + 1

        logger.info("分类完成: 成功 %d, 失败 %d, 分布 %s",
                     len(classified), failed, labels_dist)

        # ---- 生成重点摘要 ----
        highlights = await self._generate_highlights(src_texts) if src_texts else []
        if highlights:
            logger.info("重点摘要: %d 条", len(highlights))

        return ClassificationReport(dynamics=classified, highlights=highlights)

    # ---- internal: per-item classification ------------------------------

    async def _classify_one(
        self,
        dynamic: ParsedDynamic,
        roast_context: str = "",
    ) -> ClassifiedDynamic | None:
        """对单条动态执行分类 + 总结，含并发控制与重试。"""
        async with self._semaphore:
            try:
                for attempt in range(1, self._cfg.max_retries + 1):
                    try:
                        result = await self._call_api(dynamic, roast_context)
                        return ClassifiedDynamic(
                            label=result.label,
                            reasoning=result.reasoning,
                            summary=result.summary,
                            member=result.member,
                            source=dynamic,
                        )

                    except (RateLimitError, GeminiRateLimitError):
                        wait = self._backoff_seconds(attempt, base=5.0)
                        logger.warning(
                            "频控 429 (attempt %d/%d) dynamic_id=%s, 等待 %.0fs",
                            attempt, self._cfg.max_retries, dynamic.dynamic_id, wait,
                        )
                        if attempt < self._cfg.max_retries:
                            await asyncio.sleep(wait)

                    except (APIError, GeminiAPIError) as exc:
                        wait = self._backoff_seconds(attempt, base=2.0)
                        logger.warning(
                            "API 错误 (attempt %d/%d) dynamic_id=%s: %s",
                            attempt, self._cfg.max_retries, dynamic.dynamic_id, exc,
                        )
                        if attempt < self._cfg.max_retries:
                            await asyncio.sleep(wait)

                    except (asyncio.TimeoutError, OSError, aiohttp.ClientError) as exc:
                        wait = self._backoff_seconds(attempt, base=2.0)
                        logger.warning(
                            "网络异常 (attempt %d/%d) dynamic_id=%s: %s",
                            attempt, self._cfg.max_retries, dynamic.dynamic_id, exc,
                        )
                        if attempt < self._cfg.max_retries:
                            await asyncio.sleep(wait)

                    except ValidationError as exc:
                        logger.error(
                            "输出校验失败 dynamic_id=%s: %s", dynamic.dynamic_id, exc,
                        )
                        break

                    except Exception as exc:
                        logger.error(
                            "未预期异常 dynamic_id=%s: %s", dynamic.dynamic_id, exc,
                        )
                        break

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
        roast_context: str = "",
    ) -> ClassificationResult:
        """调用 LLM API 获取单条分类 + 总结。"""
        if self._api_mode == "gemini":
            raw_text = await self._call_gemini_api(dynamic, roast_context)
            return _parse_classification(raw_text)
        return await self._call_oai_api(dynamic, roast_context)

    async def _call_oai_api(
        self,
        dynamic: ParsedDynamic,
        roast_context: str = "",
    ) -> ClassificationResult:
        """通过 OpenAI 兼容接口获取单条分类 + 总结。"""
        user_content = _build_user_content(
            dynamic,
            max_images=self._cfg.max_images,
            roast_context=roast_context,
        )

        response = await self._client.chat.completions.create(
            model=self._cfg.model,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
            max_completion_tokens=self._cfg.max_completion_tokens,
        )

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
        roast_context: str = "",
    ) -> str:
        """通过 Gemini 原生 generateContent 接口获取单条分类 + 总结。"""
        inline_instructions = _should_inline_gemini_instructions(self._cfg.api_base_url)
        user_text = _dynamic_to_text(dynamic, roast_context)
        if inline_instructions:
            user_text = f"{_SYSTEM_PROMPT}\n\n{user_text}"

        parts: list[dict[str, Any]] = [{"text": user_text}]

        image_urls = _extract_image_urls(dynamic, self._cfg.max_images)
        if image_urls:
            async with aiohttp.ClientSession() as session:
                image_parts = await asyncio.gather(
                    *(self._fetch_image_part(session, url) for url in image_urls)
                )
            parts.extend(part for part in image_parts if part)

        payload: dict[str, Any] = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": self._build_gemini_generation_config(),
            "safetySettings": _GEMINI_SAFETY_SETTINGS,
        }
        if not inline_instructions:
            payload["systemInstruction"] = {"parts": [{"text": _SYSTEM_PROMPT}]}

        data = await self._post_gemini(payload)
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
        async with aiohttp.ClientSession(timeout=timeout) as session:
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
    ) -> dict[str, Any] | None:
        """下载图片并编码为 Gemini inline_data part；失败返回 None。"""
        secure_url = url.replace("http://", "https://", 1) if url.startswith("http://") else url
        try:
            async with session.get(
                secure_url,
                timeout=aiohttp.ClientTimeout(total=30),
            ) as resp:
                if resp.status != 200:
                    logger.warning("图片下载失败 %s: HTTP %d", secure_url, resp.status)
                    return None
                data = await resp.read()
                if not data:
                    logger.warning("图片内容为空: %s", secure_url)
                    return None
                if len(data) > _MAX_INLINE_IMAGE_BYTES:
                    logger.warning(
                        "图片超过 %d MB，已跳过: %s",
                        _MAX_INLINE_IMAGE_BYTES // (1024 * 1024),
                        secure_url,
                    )
                    return None
                mime_type = (resp.headers.get("Content-Type") or "").split(";")[0].strip()
                if not mime_type.startswith("image/"):
                    mime_type = mimetypes.guess_type(secure_url)[0] or "image/jpeg"
                return {
                    "inline_data": {
                        "mime_type": mime_type,
                        "data": base64.b64encode(data).decode("ascii"),
                    }
                }
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            logger.warning("图片下载失败 %s: %s", secure_url, exc)
            return None

    # ---- internal: highlights generation --------------------------------

    async def _generate_highlights(self, summaries: list[str]) -> list[str]:
        """根据全量动态总结，调用 LLM 生成 2~5 条本期重点摘要。"""
        numbered = "\n".join(f"{i+1}. {s}" for i, s in enumerate(summaries))
        user_prompt = f"动态内容总结列表：\n\n{numbered}"

        for attempt in range(1, self._cfg.max_retries + 1):
            try:
                if self._api_mode == "gemini":
                    raw_text = await self._generate_gemini_text(
                        _HIGHLIGHTS_PROMPT, user_prompt,
                    )
                else:
                    response = await self._client.chat.completions.create(
                        model=self._cfg.model,
                        messages=[
                            {"role": "system", "content": _HIGHLIGHTS_PROMPT},
                            {"role": "user", "content": user_prompt},
                        ],
                        max_completion_tokens=self._cfg.max_completion_tokens,
                    )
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
    obj.setdefault("member", "")
    obj["label"] = obj["label"].strip()
    if obj["label"] not in _VALID_LABELS:
        logger.warning("收到无效分类标签: %r，回退为 其它", obj["label"])
        obj["label"] = "其它"

    # 校验 member 字段
    member = obj.get("member", "").strip()
    if obj["label"] == "成员动态" and member not in _VALID_MEMBERS:
        logger.warning("收到无效 member: %r，回退为 综合", member)
        obj["member"] = "综合"
    elif obj["label"] != "成员动态":
        obj["member"] = ""

    return ClassificationResult.model_validate(obj)


def _parse_highlights(raw: str) -> list[str]:
    """从 LLM 响应中解析 highlights JSON 数组。

    Returns:
        字符串列表，最多 5 条。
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
            return [str(item) for item in arr[:5]]
    except json.JSONDecodeError as exc:
        logger.warning("Highlights JSON 解析失败: %s — %s", json_str[:120], exc)

    return []
