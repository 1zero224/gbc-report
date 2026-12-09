"""B 站动态数据采集器（Scraper）。

通过 Patchwright 浏览器自动化访问用户空间页，拦截聚合物 API 响应，
模拟键盘滚动触发信息流加载，直至覆盖完整回溯窗口或数据耗尽。

键盘策略
--------
随机交替按下 ``End``（跳至底部）与 ``ArrowDown``（小幅滚动），
模拟自然浏览行为以规避风控。
"""

from __future__ import annotations

import asyncio
import logging
import random
import sys
import time
from pathlib import Path
from typing import Any

from patchright.async_api import async_playwright

from src.config import ScraperConfig
from src.parser import (
    FeedItem,
    ParsedDynamic,
    is_pinned,
    is_weekly_report_dynamic,
    parse_item,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

_API_PATH_FRAGMENT = "api.bilibili.com/x/polymer/web-dynamic/v1/feed/space"
_PAGE_URL_TEMPLATE = "https://space.bilibili.com/{host_uid}/dynamic"
_INITIAL_TIMEOUT = 30  # 等待首次 API 响应的超时（秒）
_SCROLL_TIMEOUT = 12   # 等待新响应的超时（秒）
_MAX_STALE = 5         # 连续无新响应的容忍次数
_MAX_SCROLLS = 120     # 安全上限
_PROFILE_DIR_NAME = ".tmp_chrome_profile"


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------


def _get_run_dir() -> Path:
    """获取当前运行目录，适配 PyInstaller 打包。"""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).parent
    return Path.cwd()


def resolve_cutoff_timestamp(config: ScraperConfig, now_ts: int | None = None) -> int:
    """Resolve the scrape cutoff timestamp from exact state or day lookback."""
    if config.since_timestamp > 0:
        return int(config.since_timestamp)
    current_ts = int(now_ts if now_ts is not None else time.time())
    return current_ts - config.lookback_days * 86400


def resolve_profile_dir(config: ScraperConfig, run_dir: Path | None = None) -> Path:
    """Resolve browser profile directory without writing into portable app dir."""
    if config.chrome_profile_dir:
        return Path(config.chrome_profile_dir)
    return (run_dir or _get_run_dir()) / _PROFILE_DIR_NAME


# ---------------------------------------------------------------------------
# Scraper
# ---------------------------------------------------------------------------


class Scraper:
    """异步动态数据采集器（浏览器驱动）。

    使用系统 Chromium 浏览器的持久化上下文，与 cookie_fetcher 共享用户数据目录，
    登录状态可在多次运行间保持。

    Usage::

        config = ScraperConfig(host_uid="524439141", cookie="...")
        async with Scraper(config) as scraper:
            cards = await scraper.fetch_all()
    """

    def __init__(self, config: ScraperConfig) -> None:
        self._cfg = config
        self._playwright = None
        self._context = None
        self._page = None
        self._responses: list[dict[str, Any]] = []
        self._pages_fetched: int = 0
        self._cards_collected: int = 0
        self.last_fetch_incomplete: bool = False
        self.last_fetch_warning: str = ""
        self.last_fetch_stats: dict[str, Any] = {}

    # ---- context manager ------------------------------------------------

    async def __aenter__(self) -> "Scraper":
        profile_dir = resolve_profile_dir(self._cfg)
        profile_dir.mkdir(parents=True, exist_ok=True)

        self._playwright = await async_playwright().start()

        launch_options: dict[str, Any] = {
            "user_data_dir": str(profile_dir),
            "headless": True,
            "user_agent": self._cfg.user_agent,
            "viewport": {"width": 1707, "height": 898},
        }
        if self._cfg.browser_executable_path:
            launch_options["executable_path"] = self._cfg.browser_executable_path
        else:
            launch_options["channel"] = "chrome"

        try:
            self._context = await self._playwright.chromium.launch_persistent_context(
                **launch_options,
            )
        except Exception as exc:
            raise RuntimeError(
                "启动浏览器失败。采集阶段需要已安装的 Google Chrome 或 Microsoft Edge；"
                "已填写 Cookie 时不会再打开浏览器登录，但仍需要浏览器加载 B 站动态页。"
            ) from exc

        if self._cfg.cookie:
            await self._apply_cookies(self._context)

        self._page = await self._context.new_page()
        self._page.on("response", self._on_response)
        return self

    async def __aexit__(self, *args: object) -> None:
        if self._context:
            await self._context.close()
            self._context = None
        if self._playwright:
            await self._playwright.stop()
            self._playwright = None
        self._page = None

    # ---- public API -----------------------------------------------------

    async def fetch_all(self) -> list[ParsedDynamic]:
        """执行浏览器采集，返回时段内的已解析动态列表。

        采集自动终止于以下任一条件：
            1. 已获取的动态覆盖完整回溯窗口
            2. API 返回 ``has_more == false``
            3. 连续多次滚动无新数据
        """
        if not self._page:
            raise RuntimeError("Scraper 未初始化——请使用 async with")

        cutoff_ts = resolve_cutoff_timestamp(self._cfg)
        self._responses.clear()
        self._pages_fetched = 0
        self.last_fetch_incomplete = False
        self.last_fetch_warning = ""
        self.last_fetch_stats = {}

        logger.info(
            "开始采集: uid=%s, lookback_days=%d, cutoff_ts=%d",
            self._cfg.host_uid,
            self._cfg.lookback_days,
            cutoff_ts,
        )

        # ---- 导航至用户空间动态页 ----
        url = _PAGE_URL_TEMPLATE.format(host_uid=self._cfg.host_uid)
        logger.debug("导航至 %s", url)
        await self._page.goto(url, wait_until="domcontentloaded")

        # ---- 等待首次 API 响应 ----
        await self._wait_for_responses(min_total=1, timeout=_INITIAL_TIMEOUT)
        if not self._responses:
            logger.error("页面加载后未捕获到 API 响应")
            return []

        initial_items = len(self._responses[0].get("data", {}).get("items", []))
        logger.debug("首次响应: %d items", initial_items)

        # ---- 滚动循环 ----
        stale_count = 0
        for _ in range(_MAX_SCROLLS):
            all_items = _collect_all_items(self._responses)

            # 终止条件 1：覆盖完整回溯窗口
            oldest_ts = _oldest_timestamp(all_items)
            if oldest_ts > 0 and oldest_ts < cutoff_ts:
                logger.info("已覆盖完整回溯窗口，停止滚动")
                break

            # 终止条件 2：API 无更多数据
            if self._responses and not _last_has_more(self._responses):
                logger.info("API has_more=false，停止滚动")
                break

            # ---- 滚动间随机延迟 ----
            delay = random.uniform(self._cfg.min_delay, self._cfg.max_delay)
            logger.debug("滚动前延迟 %.2fs", delay)
            await asyncio.sleep(delay)

            # ---- 随机滚动 ----
            prev_count = len(self._responses)
            await self._scroll_randomly()

            # ---- 等待新响应 ----
            try:
                await self._wait_for_responses(
                    min_total=prev_count + 1, timeout=_SCROLL_TIMEOUT,
                )
            except asyncio.TimeoutError:
                pass

            if len(self._responses) == prev_count:
                stale_count += 1
                logger.debug("本轮滚动无新响应 (stale=%d)", stale_count)
            else:
                stale_count = 0
                new_items = _count_items_in_last(self._responses)
                logger.debug("新响应: %d items", new_items)

            # 终止条件 3：连续多次无新数据
            if stale_count >= _MAX_STALE:
                logger.info("连续 %d 次无新响应，停止滚动", stale_count)
                break

        # ---- 完整性校验 ----
        all_items = _collect_all_items(self._responses)
        oldest_ts = _oldest_timestamp(all_items)
        has_more = _last_has_more(self._responses)
        if oldest_ts > 0 and oldest_ts >= cutoff_ts and has_more:
            self.last_fetch_incomplete = True
            oldest_str = time.strftime("%Y-%m-%d %H:%M", time.localtime(oldest_ts))
            cutoff_str = time.strftime("%Y-%m-%d %H:%M", time.localtime(cutoff_ts))
            self.last_fetch_warning = (
                f"采集未覆盖完整时间窗口：最旧仅抓到 {oldest_str}，"
                f"未到达目标起点 {cutoff_str}（API 仍有更多数据，可能触发限流或加载超时）。"
            )
            logger.warning(self.last_fetch_warning)

        # ---- 去重并解析 ----
        seen: set[str] = set()
        parsed: list[ParsedDynamic] = []
        skipped_by_time = 0
        skipped_self_reports = 0

        for item_data in all_items:
            id_str = item_data.get("id_str", "")
            if id_str in seen:
                continue
            seen.add(id_str)

            ts = _extract_item_ts(item_data)
            if ts < cutoff_ts:
                skipped_by_time += 1
                continue

            try:
                item = FeedItem.model_validate(item_data)
                if is_pinned(item):
                    logger.debug("跳过置顶动态: %s", item.id_str)
                    continue
                dyn = parse_item(item)
                if is_weekly_report_dynamic(dyn):
                    skipped_self_reports += 1
                    logger.debug("跳过周报自身动态: %s", item.id_str)
                    continue
                parsed.append(dyn)
            except Exception as exc:
                logger.warning("item %s 解析失败: %s", id_str, exc)

        self._cards_collected = len(parsed)
        self.last_fetch_stats = {
            "pages": len(self._responses),
            "parsed": self._cards_collected,
            "skipped_by_time": skipped_by_time,
            "skipped_self_reports": skipped_self_reports,
            "oldest_ts": oldest_ts,
            "cutoff_ts": cutoff_ts,
            "has_more": has_more,
            "incomplete": self.last_fetch_incomplete,
        }
        logger.info(
            "采集完成: pages=%d, parsed=%d, skipped_by_time=%d, skipped_self=%d, incomplete=%s",
            len(self._responses),
            self._cards_collected,
            skipped_by_time,
            skipped_self_reports,
            self.last_fetch_incomplete,
        )
        return parsed

    # ---- internal -------------------------------------------------------

    async def _on_response(self, response: object) -> None:
        """响应拦截回调：捕获匹配的 API 响应。"""
        try:
            if _API_PATH_FRAGMENT in response.url:
                body = await response.json()
                self._responses.append(body)
                items_n = len(body.get("data", {}).get("items", []))
                has_more = body.get("data", {}).get("has_more")
                logger.debug(
                    "截获 API 响应: %d items, has_more=%s",
                    items_n, has_more,
                )
        except Exception as exc:
            logger.debug("解析截获响应失败 (%s): %s", response.url, exc)

    async def _wait_for_responses(
        self, min_total: int, timeout: float,
    ) -> None:
        """轮询等待直到收集到至少 ``min_total`` 个响应或超时。"""
        deadline = time.monotonic() + timeout
        while len(self._responses) < min_total:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise asyncio.TimeoutError(
                    f"等待响应超时 ({timeout}s)，当前 {len(self._responses)}/{min_total}",
                )
            await asyncio.sleep(0.3)

    async def _apply_cookies(self, context: object) -> None:
        """将配置中的 Cookie 字符串注入浏览器上下文。"""
        cookies: list[dict[str, str]] = []
        for part in self._cfg.cookie.split(";"):
            part = part.strip()
            if "=" in part:
                name, value = part.split("=", 1)
                cookies.append({
                    "name": name.strip(),
                    "value": value.strip(),
                    "domain": ".bilibili.com",
                    "path": "/",
                })
        if cookies:
            await context.add_cookies(cookies)
            logger.debug("已注入 %d 个 cookie", len(cookies))

    async def _scroll_randomly(self) -> None:
        """拟真滚动循环：下滑 → End → 上滑，模拟人类反复浏览行为。

        下滑总量始终大于上滑总量至少 200px，确保每次循环有净前进。
        """
        # 1. 下滑若干次
        down_steps = random.randint(2, 4)
        down_total = 0
        for _ in range(down_steps):
            delta = random.randint(80, 200)
            down_total += delta
            await self._page.mouse.wheel(0, delta)
            await asyncio.sleep(random.uniform(0.05, 0.15))

        # 2. 按 End 跳至底部
        await self._page.keyboard.press("End")
        await asyncio.sleep(random.uniform(0.3, 0.8))

        # 3. 上滑若干次，总量不超过下滑量 - 200
        up_steps = random.randint(1, 3)
        up_max = max(0, down_total - 200)
        up_total = 0
        for i in range(up_steps):
            remaining = up_max - up_total
            if remaining <= 0:
                break
            if i == up_steps - 1:
                delta = remaining
            else:
                hi = min(150, remaining)
                delta = random.randint(40, hi) if hi >= 40 else remaining
            up_total += delta
            await self._page.mouse.wheel(0, -delta)
            await asyncio.sleep(random.uniform(0.05, 0.15))

        logger.debug(
            "拟真滚动: 下滑 %dpx (%d步) → End → 上滑 %dpx (%d步)",
            down_total, down_steps, up_total, up_steps,
        )


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------


def _collect_all_items(responses: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """从所有 API 响应中提取全部 item 字典，排除置顶动态。"""
    items: list[dict[str, Any]] = []
    for resp in responses:
        for item in resp.get("data", {}).get("items", []):
            if _is_item_pinned(item):
                continue
            items.append(item)
    return items


def _is_item_pinned(item: dict[str, Any]) -> bool:
    """检查 item 字典是否为置顶动态（无需 Pydantic 解析）。"""
    try:
        tag = item["modules"]["module_tag"]
        if tag and "置顶" in tag.get("text", ""):
            return True
    except (KeyError, TypeError):
        pass
    return False


def _oldest_timestamp(items: list[dict[str, Any]]) -> int:
    """返回 items 中最旧的时间戳；若无有效值返回 0。"""
    ts_list: list[int] = []
    for item in items:
        ts = _extract_item_ts(item)
        if ts > 0:
            ts_list.append(ts)
    return min(ts_list) if ts_list else 0


def _last_has_more(responses: list[dict[str, Any]]) -> bool:
    """返回最后一页的 has_more 值，无响应时默认 True。"""
    if not responses:
        return True
    return bool(responses[-1].get("data", {}).get("has_more", False))


def _extract_item_ts(item: dict[str, Any]) -> int:
    """从 item 字典中提取 Unix 时间戳。"""
    try:
        return int(item["modules"]["module_author"]["pub_ts"])
    except (KeyError, ValueError, TypeError):
        return 0


def _count_items_in_last(responses: list[dict[str, Any]]) -> int:
    """最新一次响应的 item 数量。"""
    if not responses:
        return 0
    return len(responses[-1].get("data", {}).get("items", []))
