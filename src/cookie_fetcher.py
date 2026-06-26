"""Browser Cookie / User-Agent 提取器。"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
from pathlib import Path

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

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
    profile_dir: Path,
    *,
    browser_executable_path: str = "",
    browser_name: str = "Chrome",
) -> tuple[str, str]:
    """启动浏览器，等待用户在浏览器中登录 B 站后截获凭据。

    监听所有指向 ``*.bilibili.com`` 的请求，一旦请求头含非空 Cookie
    即视为登录成功并返回。

    Args:
        profile_dir: 浏览器用户数据目录（空白目录）。
    Returns:
        ``(cookie, user_agent)`` 元组。用户关闭浏览器后仍未登录则返回空字符串。
    """
    from patchright.async_api import async_playwright

    cookie_str = ""
    user_agent = ""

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

    logger.info("启动浏览器（%s，用户数据: %s）", browser_name, profile_dir)

    async with async_playwright() as p:
        logger.info("打开浏览器窗口...")
        launch_options = {
            "user_data_dir": str(profile_dir),
            "headless": False,
            "no_viewport": True,
        }
        if browser_executable_path:
            launch_options["executable_path"] = browser_executable_path
        else:
            launch_options["channel"] = "chrome"
        context = await p.chromium.launch_persistent_context(**launch_options)
        page = await context.new_page()
        page.on("request", _on_request)

        await page.goto("https://www.bilibili.com/", wait_until="domcontentloaded")

        logger.info(
            "请在打开的浏览器窗口中登录 B 站。登录完成后关闭浏览器窗口，"
            "程序将读取当前登录凭据。",
        )

        while context.pages:
            if not cookie_str:
                cookie_str = await _read_bilibili_cookie_from_context(context)
                if cookie_str:
                    user_agent = user_agent or await _read_user_agent(context)
                    logger.info("已读取有效 Cookie，等待用户关闭浏览器窗口...")
            else:
                # Closing the browser is the explicit handoff signal that login is complete.
                logger.debug("已获取 Cookie，等待用户关闭浏览器窗口...")
            await asyncio.sleep(_POLL_INTERVAL)

        if not cookie_str:
            cookie_str = await _read_bilibili_cookie_from_context(context)
        if cookie_str and not user_agent:
            user_agent = await _read_user_agent(context)

    return cookie_str, user_agent


async def _read_bilibili_cookie_from_context(context: object) -> str:
    cookies = await context.cookies(["https://www.bilibili.com", "https://space.bilibili.com"])
    pairs: list[str] = []
    for cookie in cookies:
        name = str(cookie.get("name", ""))
        value = str(cookie.get("value", ""))
        if name and value:
            pairs.append(f"{name}={value}")
    cookie_str = "; ".join(pairs)
    return cookie_str if _is_valid_cookie(cookie_str) else ""


async def _read_user_agent(context: object) -> str:
    page = context.pages[0] if context.pages else await context.new_page()
    try:
        return str(await page.evaluate("navigator.userAgent"))
    except Exception:
        return ""


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------


async def fetch_bilibili_credentials(
    profile_dir: Path | None = None,
    *,
    browser_executable_path: str = "",
    browser_name: str = "Chrome",
) -> dict[str, str]:
    """启动浏览器并等待用户登录 B 站以获取凭据。

    默认在程序运行目录创建临时用户数据目录 ``.tmp_chrome_profile``，
    启动非无头浏览器打开 ``www.bilibili.com``，
    用户手动登录并关闭浏览器后读取 Cookie 与 User-Agent。
    Returns:
        ``{"cookie": "...", "user_agent": "..."}``。

    Raises:
        RuntimeError: 登录超时或浏览器启动失败。
    """
    run_dir = _get_run_dir()
    profile_dir = profile_dir or (run_dir / ".tmp_chrome_profile")

    # if profile_dir.exists():
    #     logger.debug("清理残留用户数据: %s", profile_dir)
    #     shutil.rmtree(profile_dir, ignore_errors=True)

    profile_dir.mkdir(parents=True, exist_ok=True)

    try:
        cookie, ua = await _launch_and_capture(
            profile_dir,
            browser_executable_path=browser_executable_path,
            browser_name=browser_name,
        )
    finally:
        pass
        # logger.debug("清理临时用户数据: %s", profile_dir)
        # shutil.rmtree(profile_dir, ignore_errors=True)

    if not cookie:
        raise RuntimeError(
            "未获取到有效 Cookie。请确认已在打开的浏览器中登录 B 站，并在登录后关闭浏览器窗口"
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
