"""Chrome Cookie / User-Agent 提取器。

通过 Playwright 启动本地 Chromium 并打开 B 站页面，
由用户手动登录后自动截获 Cookie 与 User-Agent 头。
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
import time
from pathlib import Path

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

_LOGIN_TIMEOUT = 300  # 等待用户登录的超时（秒）
_POLL_INTERVAL = 2    # 轮询间隔（秒）

# B 站登录必需的关键 Cookie 字段（忽略大小写）
_REQUIRED_COOKIE_KEYS = {"sessdata", "bili_jct", "buvid3", "dedeuserid"}


# ---------------------------------------------------------------------------
# 用户数据目录
# ---------------------------------------------------------------------------


def _get_run_dir() -> Path:
    """获取当前运行目录，适配 PyInstaller 打包。"""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).parent
    return Path.cwd()


# ---------------------------------------------------------------------------
# Cookie 校验
# ---------------------------------------------------------------------------


def _is_valid_cookie(cookie_str: str) -> bool:
    """校验 Cookie 是否包含 B 站登录必需的四个关键字段。

    必需字段（忽略大小写）：SESSDATA、bili_jct、buvid3、DedeUserID。
    """
    if not cookie_str:
        return False
    lower = cookie_str.lower()
    for key in _REQUIRED_COOKIE_KEYS:
        if key.lower() not in lower:
            logger.debug("Cookie 缺少必要字段: %s", key)
            return False
    return True


# ---------------------------------------------------------------------------
# 浏览器截获
# ---------------------------------------------------------------------------


async def _launch_and_capture(
    profile_dir: Path, timeout: int = _LOGIN_TIMEOUT,
) -> tuple[str, str]:
    """启动 Chrome，等待用户在浏览器中登录 B 站后截获凭据。

    监听所有指向 ``*.bilibili.com`` 的请求，一旦请求头含非空 Cookie
    即视为登录成功并返回。

    Args:
        profile_dir: Chrome 用户数据目录（空白目录）。
        timeout: 最大等待秒数。

    Returns:
        ``(cookie, user_agent)`` 元组。超时返回空字符串。
    """
    from patchright.async_api import async_playwright

    cookie_str = ""
    user_agent = ""
    last_log_remaining = timeout  # 避免密集刷日志

    async def _on_request(request):
        nonlocal cookie_str, user_agent
        logger.debug("请求: %s %s", request.method, request.url)
        if "bilibili.com" not in request.url:
            return
        c = request.headers.get("cookie", "")
        if c and not cookie_str:
            if _is_valid_cookie(c):
                cookie_str = c
                user_agent = request.headers.get("user-agent", "")
                logger.info("截获有效凭据: Cookie %d 字符, UA=%s",
                             len(cookie_str), user_agent[:80] if user_agent else "N/A")
            else:
                logger.debug("截获 Cookie 不完整（%d 字符），继续等待...", len(c))

    logger.info("启动浏览器（用户数据: %s）", profile_dir)

    async with async_playwright() as p:
        logger.info("打开浏览器窗口...")
        context = await p.chromium.launch_persistent_context(
            user_data_dir=str(profile_dir),
            headless=False,
            channel="chrome",
            no_viewport=True,
        )
        page = await context.new_page()
        page.on("request", _on_request)

        await page.goto("https://www.bilibili.com/", wait_until="domcontentloaded")

        logger.info(
            "请在打开的浏览器窗口中登录 B 站。登录后随意浏览页面，"
            "程序将自动截获凭据（%d 秒超时）。", timeout,
        )

        start = time.monotonic()
        while not cookie_str:
            elapsed = time.monotonic() - start
            if elapsed > timeout:
                logger.warning("等待登录超时（%d 秒）", timeout)
                break
            remaining = int(timeout - elapsed)
            if remaining <= 10 or (remaining > 10 and remaining != last_log_remaining and remaining % 30 == 0):
                logger.debug("等待登录中... 剩余 %d 秒", remaining)
                last_log_remaining = remaining
            await asyncio.sleep(_POLL_INTERVAL)

        await context.close()

    return cookie_str, user_agent


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------


async def fetch_bilibili_credentials() -> dict[str, str]:
    """启动 Chrome 并等待用户登录 B 站以获取凭据。

    在程序运行目录创建临时用户数据目录 ``.tmp_chrome_profile``，
    启动非无头 Chrome 打开 ``www.bilibili.com``，
    用户手动登录后自动截获 Cookie 与 User-Agent。
    结束后清理临时目录。

    Returns:
        ``{"cookie": "...", "user_agent": "..."}``。

    Raises:
        RuntimeError: 登录超时或浏览器启动失败。
    """
    run_dir = _get_run_dir()
    profile_dir = run_dir / ".tmp_chrome_profile"

    # if profile_dir.exists():
    #     logger.debug("清理残留用户数据: %s", profile_dir)
    #     shutil.rmtree(profile_dir, ignore_errors=True)

    profile_dir.mkdir(parents=True, exist_ok=True)

    try:
        cookie, ua = await _launch_and_capture(profile_dir)
    finally:
        pass
        # logger.debug("清理临时用户数据: %s", profile_dir)
        # shutil.rmtree(profile_dir, ignore_errors=True)

    if not cookie:
        raise RuntimeError(
            f"登录超时（{_LOGIN_TIMEOUT} 秒）。请确认已在浏览器中完成登录后重试"
        )

    logger.info("凭据获取成功: Cookie %d 字符", len(cookie))
    return {"cookie": cookie, "user_agent": ua}


async def try_fetch_credentials() -> dict[str, str]:
    """尝试获取凭据，任何异常都返回空字典。"""
    try:
        return await fetch_bilibili_credentials()
    except Exception as exc:
        logger.warning("凭据自动获取失败: %s", exc)
        return {}
