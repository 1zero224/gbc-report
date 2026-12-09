"""TypeSafe Jev (System One) 多模态前置路由客户端。

通过单次 ``POST /v1/systemone`` 请求并行评估 5 个结构化判断
（六分类、成员、剔除、重要度、是否需要附注），用于：
1. 以极低成本快速直出高置信度且无需附注的动态；
2. 将需要写附注、低置信度或原图异常的条目交由主大模型（Gemini / OAI）兜底处理。
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
from dataclasses import dataclass
from typing import Any

import aiohttp

from src.parser import ParsedDynamic

logger = logging.getLogger(__name__)

_DEFAULT_JEV_URL = "https://api.typesafe.ai/v1/systemone"
_MAX_JEV_IMAGES = 3


@dataclass
class JevResult:
    """单条动态的 Jev System One 评估结果。"""

    label: str = ""
    label_conf: float = 0.0
    member: str = ""
    member_conf: float = 0.0
    excluded_prob: float = 0.0
    importance: float = 2.0
    needs_caption_prob: float = 0.0
    needs_caption: bool = False
    input_tokens: int = 0
    output_tokens: int = 0
    images_sent: int = 0
    retries: int = 0
    error: str = ""


def _build_jev_questions(report_date: str) -> dict[str, Any]:
    """构造 Jev 并行评估的 5 个 System One 问题。"""
    date_label = report_date or "当前周报基准日期"
    return {
        "label": {
            "type": "choice",
            "instructions": (
                f"你是《Girls Band Cry》(GBC) B站动态周报分类器（周报基准日期：{date_label}）。"
                "请结合动态正文、转发来源、配图内容与发布时间，将动态归入最准确的唯一分类。"
                "注意：单人成员个人 Instagram（如“理名ins动态”“夕莉ins动态”“朱李ins动态”）发布的自拍或演出后个人感言归入“成员动态”；"
                "官方账号或多人汇总的演出返图/专访/巡演vlog/Live切片/手游新团新曲归入“刺团情报”；"
                "已过期（早于基准日期）的活动/广播预告不得归入“本周日程”。"
            ),
            "criteria": {
                "本周日程": f"仅限活动日期 >= {date_label} 的未来待办活动、节目播出、票务开票或抽选招募预告（不含已过期通知）",
                "刺团情报": "无刺有刺乐队及GBC手游新团（Canna Lily/F-272等）的新曲MV、Live切片、官方/多人汇总演出返图、官方专访、巡演vlog、广播熟肉、电视电台出演、成员转发官推公告",
                "动画情报": "GBC动画/剧场版/舞台剧制作进度、PV、视觉图、角色生日贺图、BD映像特典、官方漫画/汉化、圣地巡礼",
                "周边情报": "GBC商品、手办/景品、立牌、BD/专辑实物特典、快闪店（如Animate）、联动咖啡厅、场贩商品清单、品牌联名",
                "成员动态": "理名、夕莉、朱李、美怜、凪都个人日常（自拍、食物、穿搭、生活感言、ins/X日常互动、生日祝福，以及成员个人ins发布的演出后自拍与感言）",
                "其它": "GBC同人二创（视频/音乐/新春会）、社区活动、已过期单行广播提醒，或非GBC的跨IP内容（如孤独摇滚）",
            },
        },
        "member": {
            "type": "choice",
            "instructions": "若该动态涉及具体乐队成员个人动态，判断属于哪位成员（无法确定或涉及多位/非成员动态则选“综合”）。",
            "criteria": {
                "理名": "主唱理名（Rina）个人动态/自拍/推文/ins",
                "夕莉": "吉他手夕莉（Yuri）个人动态/自拍/推文/ins",
                "朱李": "贝斯手朱李（Shuri）个人动态/自拍/推文/ins",
                "美怜": "鼓手美怜（Mirei）个人动态/自拍/推文/ins",
                "凪都": "键盘手凪都（Natsu）个人动态/自拍/推文/ins",
                "综合": "涉及多位成员、无法判断具体成员，或并非成员个人动态",
            },
        },
        "excluded": {
            "type": "noul",
            "instructions": (
                "这条动态是否应该从GBC周报中剔除？"
                "仅当满足以下任一情况时判为是：(1) 明显与GBC无关的跨IP内容（如《孤独摇滚》结束乐队二创/新春会）；"
                f"(2) 发布早于 {date_label} 的纯过期单行广播/播出提醒（如“今晚是刺刺广播！”）。"
                "正常GBC情报、周边、成员日常、GBC同人二创均不得剔除。"
            ),
        },
        "importance": {
            "type": "score",
            "instructions": "评估这条GBC动态作为周报情报的重要程度。",
            "criteria": [
                "1 - 低：成员零碎日常、同人二创、过期提醒或低信息量动态",
                "2 - 常规：普通周边情报、单场返图、采访花絮、常规节目出演",
                "3 - 重磅：新作剧场版/新曲MV/大型企划招募抽选/重要角色生日官方贺图/大型巡演收官",
            ],
        },
        "needs_caption": {
            "type": "noul",
            "instructions": (
                "在周报卡片上方，是否需要额外补充一句简短附注来解释这条动态在说什么？"
                "仅当该动态是图文动态且正文是玩梗、谜语人、感叹或过于泛泛（如“岛哥哥发话了 我要凯”“梦一个拉刺对邦2nd”“新商品”“可爱捏”“阴间照片...”“还在notes”“三年了”），"
                "读者不点开配图就完全不知道是什么事时，判为是。"
                "以下情况一律判为否：(1) 视频投稿或转发视频（标题已自明）；(2) 正文已直接写明事件（如“桃香生日贺图”“广岛CONTI-NEW FES 2026返图”“世嘉新景品”）；"
                "(3) 成员个人日常（如“早上好”“想吃鸡胗”“理名ins动态”等）。"
            ),
        },
    }


def _jev_image_url(url: str, *, crop: bool = False) -> str:
    """对 B 站图片追加安全尺寸参数，避免长图或 GIF 触发 Jev 图片尺寸校验失败。"""
    secure = url.replace("http://", "https://", 1) if url.startswith("http://") else url
    if "hdslb.com" in secure and "@" not in secure:
        return f"{secure}@800w_800h_1c.jpg" if crop else f"{secure}@800w_1024h.jpg"
    return secure


async def _fetch_jev_image(
    session: aiohttp.ClientSession,
    url: str,
    *,
    crop: bool = False,
) -> tuple[str, str] | None:
    target = _jev_image_url(url, crop=crop)
    try:
        async with session.get(target, timeout=aiohttp.ClientTimeout(total=20)) as resp:
            if resp.status != 200:
                return None
            data = await resp.read()
            if not data:
                return None
            # 拒绝原始 GIF，交由主模型兜底
            if data[:6] in (b"GIF87a", b"GIF89a"):
                return None
            fmt = "png" if data[:8] == b"\x89PNG\r\n\x1a\n" else "jpg"
            return fmt, base64.b64encode(data).decode("ascii")
    except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
        logger.debug("Jev 图片下载失败 %s: %s", target, exc)
        return None


class JevClient:
    """TypeSafe Jev System One 异步客户端。"""

    def __init__(
        self,
        api_key: str,
        *,
        api_base_url: str = _DEFAULT_JEV_URL,
        model: str = "jev-latest",
        request_timeout: float = 45.0,
        max_retries: int = 2,
    ) -> None:
        self._api_key = api_key.strip()
        self._url = (api_base_url or _DEFAULT_JEV_URL).strip()
        self._model = (model or "jev-latest").strip()
        self._timeout = request_timeout
        self._max_retries = max(1, max_retries)

    async def evaluate_one(
        self,
        dynamic: ParsedDynamic,
        *,
        dynamic_text: str,
        image_urls: list[str],
        report_date: str,
        img_session: aiohttp.ClientSession,
        api_session: aiohttp.ClientSession,
    ) -> JevResult:
        """对单条动态发起 Jev 评估；若图片异常则重试一次裁剪图，仍失败则返回 error 交由主模型兜底。"""
        questions = _build_jev_questions(report_date)
        capped_urls = image_urls[:_MAX_JEV_IMAGES]

        async def _build_request(crop: bool) -> tuple[dict[str, Any], dict[str, str], int]:
            assets: dict[str, Any] = {}
            img_refs: list[str] = []
            if capped_urls:
                fetched = await asyncio.gather(
                    *(_fetch_jev_image(img_session, u, crop=crop) for u in capped_urls)
                )
                for idx, item in enumerate(fetched):
                    if item:
                        fmt, b64 = item
                        key = f"img_{idx}"
                        assets[key] = {"type": "image", "format": fmt, "data_base64": b64}
                        img_refs.append(key)

            state: Any = (
                {"dynamic_text": dynamic_text, "images": img_refs}
                if img_refs
                else dynamic_text
            )
            payload: dict[str, Any] = {
                "model": self._model,
                "state": state,
                "questions": questions,
            }
            headers = {
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            }
            if assets:
                payload["assets"] = assets
                headers["TypeSafe-Danger-Zone-Images"] = "true"
            return payload, headers, len(assets)

        payload, headers, img_cnt = await _build_request(crop=False)
        # 若原动态有图但全部下载失败/被拒（如纯 GIF），不做纯文本兜底，直接交主模型处理
        if capped_urls and img_cnt == 0:
            return JevResult(error="Jev 图片不可用，转主模型兜底")

        cropped_tried = False
        retries = 0
        last_err = ""

        for attempt in range(self._max_retries + 2):
            try:
                async with api_session.post(
                    self._url,
                    headers=headers,
                    json=payload,
                    timeout=aiohttp.ClientTimeout(total=self._timeout),
                ) as resp:
                    body = await resp.text()
                    if resp.status == 400 and "image" in body.lower() and not cropped_tried and capped_urls:
                        cropped_tried = True
                        retries += 1
                        payload, headers, img_cnt = await _build_request(crop=True)
                        if img_cnt == 0:
                            return JevResult(retries=retries, error="Jev 裁剪图不可用，转主模型兜底")
                        continue

                    if resp.status == 429 or resp.status >= 500:
                        retries += 1
                        last_err = f"HTTP {resp.status}: {body[:160]}"
                        if attempt < self._max_retries:
                            wait = float(resp.headers.get("retry-after", 2 * (attempt + 1)))
                            await asyncio.sleep(min(wait, 8.0))
                            continue
                        return JevResult(images_sent=img_cnt, retries=retries, error=last_err)

                    if resp.status != 200:
                        return JevResult(
                            images_sent=img_cnt,
                            retries=retries,
                            error=f"HTTP {resp.status}: {body[:200]}",
                        )

                    data = json.loads(body)
                    ans = data.get("answers", {})
                    usage = data.get("usage", {})
                    label_ans = ans.get("label", {})
                    member_ans = ans.get("member", {})
                    excl_ans = ans.get("excluded", {})
                    imp_ans = ans.get("importance", {})
                    cap_ans = ans.get("needs_caption", {})
                    needs_cap_prob = float(cap_ans.get("noul", 0.0) or 0.0)

                    return JevResult(
                        label=str(label_ans.get("choice", "") or "").strip(),
                        label_conf=float(label_ans.get("confidence", 0.0) or 0.0),
                        member=str(member_ans.get("choice", "") or "").strip(),
                        member_conf=float(member_ans.get("confidence", 0.0) or 0.0),
                        excluded_prob=float(excl_ans.get("noul", 0.0) or 0.0),
                        importance=float(imp_ans.get("score", 2.0) or 2.0),
                        needs_caption_prob=needs_cap_prob,
                        needs_caption=needs_cap_prob >= 0.5,
                        input_tokens=int(usage.get("input_tokens", 0) or 0),
                        output_tokens=int(usage.get("output_tokens", 0) or 0),
                        images_sent=img_cnt,
                        retries=retries,
                    )
            except (aiohttp.ClientError, asyncio.TimeoutError, json.JSONDecodeError) as exc:
                retries += 1
                last_err = f"{type(exc).__name__}: {exc}"
                if attempt < self._max_retries:
                    await asyncio.sleep(2 * (attempt + 1))
                    continue

        return JevResult(images_sent=img_cnt, retries=retries, error=last_err or "Jev 调用失败")
