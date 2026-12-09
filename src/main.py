"""主入口模块 — 周报全流程自动化流水线。

串联 Scraper → Classifier → Renderer 三大模块，
采集 B 站动态、大模型分类、输出结构化 Markdown 周报。

产出文件存放于 ``reports/{date}/`` 目录：
    - ``classified.json`` — 分类结果（含原始动态数据）
    - ``gbc_report_{date}.md`` — 渲染后的 Markdown 周报

用法::

    python -m src.main --uid <bilibili_uid> --days 7 --cookie "<your_cookie>" --api-key "<llm_key>"

Renderer 也可独立运行::

    python -m src.renderer reports/20260602/classified.json
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
from datetime import datetime

from pathlib import Path

from src.config import ScraperConfig, load_configs, load_report_config
from src.classifier import Classifier
import yaml

from src.cookie_fetcher import try_fetch_credentials
from src.renderer import Renderer, dump_classified_to_json
from src.scraper import Scraper

# ---------------------------------------------------------------------------
# 日志配置
# ---------------------------------------------------------------------------

logger = logging.getLogger(__name__)


def _setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    fmt = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    logging.basicConfig(level=level, format=fmt, datefmt="%Y-%m-%d %H:%M:%S")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="GBC Bilibili 动态周报生成工具 — 采集、分类、渲染全流程",
    )

    # ---- 数据采集参数 ----
    scraper = p.add_argument_group("数据采集")
    scraper.add_argument(
        "--uid",
        dest="host_uid",
        default="",
        help="目标 B 站用户 UID",
    )
    scraper.add_argument(
        "--days",
        type=int,
        default=ScraperConfig.lookback_days,
        help="回溯天数（默认 7）",
    )
    scraper.add_argument(
        "--cookie",
        default="",
        help="B 站账号 Cookie 字符串",
    )
    scraper.add_argument(
        "--min-delay",
        type=float,
        default=ScraperConfig.min_delay,
        help="分页间最小随机延迟（秒，默认 10.0）",
    )
    scraper.add_argument(
        "--max-delay",
        type=float,
        default=ScraperConfig.max_delay,
        help="分页间最大随机延迟（秒，默认 25.0）",
    )

    # ---- 分类器参数 ----
    classifier = p.add_argument_group("大模型分类")
    classifier.add_argument(
        "--api-key",
        default="",
        help="LLM API 密钥（可通过 LLM_API_KEY 环境变量设置）",
    )
    classifier.add_argument(
        "--model",
        default="",
        help="LLM 模型名称（默认 mimo-v2.5）",
    )
    classifier.add_argument(
        "--api-mode",
        default="",
        help="API 模式：oai（OpenAI 兼容接口）或 gemini（Gemini 原生 generateContent）",
    )
    classifier.add_argument(
        "--max-concurrency",
        type=int,
        default=0,
        help="分类并发上限（默认 5）",
    )

    # ---- 输出参数 ----
    output = p.add_argument_group("输出")
    output.add_argument(
        "-c", "--config",
        default="",
        help="YAML 配置文件路径（默认项目根目录 config.yaml）",
    )
    output.add_argument(
        "-o", "--output-dir",
        default="reports",
        help="报告输出根目录（默认 reports/）",
    )
    output.add_argument(
        "--no-clipboard",
        action="store_true",
        help="跳过剪贴板写入",
    )
    output.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="启用 DEBUG 日志",
    )
    return p


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------


async def async_main(args: argparse.Namespace) -> None:
    """异步主流程：采集 → 分类 → 渲染 → 输出。"""

    # ---- 加载配置：YAML → 环境变量 → 命令行 ----
    yaml_path = args.config or str(Path(__file__).resolve().parent.parent / "config.yaml")
    yaml_scraper, yaml_classifier = load_configs(yaml_path)
    report_config = load_report_config(yaml_path)

    # =====================================================================
    # Phase 1 — 数据采集
    # =====================================================================
    scraper_config = yaml_scraper.apply_cli_overrides(
        host_uid=args.host_uid,
        cookie=args.cookie,
        lookback_days=args.days,
        min_delay=args.min_delay,
        max_delay=args.max_delay,
    )

    if not scraper_config.host_uid:
        logger.error("未指定目标 UID（--uid 或 BILI_UID 环境变量）")
        sys.exit(1)

    if not scraper_config.cookie:
        logger.info("未在配置中指定 Cookie，尝试从本地 Chrome 自动获取...")
        creds = await try_fetch_credentials()
        if creds.get("cookie"):
            scraper_config.cookie = creds["cookie"]
            if creds.get("user_agent"):
                scraper_config.user_agent = creds["user_agent"]
            logger.info(
                "已从 Chrome 获取凭据: Cookie %d 字符, UA %s",
                len(creds["cookie"]),
                creds.get("user_agent", "N/A")[:60],
            )
            _save_credentials_to_yaml(
                yaml_path, creds["cookie"], creds.get("user_agent", ""),
            )
        else:
            logger.error(
                "自动获取 Cookie 失败。请确认 Chrome 中已登录 B 站，"
                "关闭所有 Chrome 窗口后重试；"
                "或手动填入 config.yaml 的 scraper.cookie"
            )
            sys.exit(1)

    logger.info(
        "Phase 1/3 数据采集: uid=%s, 回溯 %d 天",
        scraper_config.host_uid,
        scraper_config.lookback_days,
    )

    async with Scraper(scraper_config) as scraper:
        dynamics = await scraper.fetch_all()
        if scraper.last_fetch_incomplete and scraper.last_fetch_warning:
            logger.warning("采集完整性告警: %s", scraper.last_fetch_warning)

    if not dynamics:
        logger.warning("未采集到动态，流程终止")
        return

    logger.info("采集完成: 共 %d 条动态", len(dynamics))

    # =====================================================================
    # Phase 2 — 大模型分类
    # =====================================================================
    classifier_config = yaml_classifier.apply_cli_overrides(
        api_key=args.api_key,
        model=args.model,
        api_mode=args.api_mode,
        max_concurrency=args.max_concurrency,
    )

    if not classifier_config.api_key:
        logger.error("未配置 LLM API Key（--api-key 或 LLM_API_KEY 环境变量）")
        sys.exit(1)

    logger.info(
        "Phase 2/3 大模型分类: mode=%s, model=%s, concurrency=%d",
        classifier_config.api_mode,
        classifier_config.model,
        classifier_config.max_concurrency,
    )

    classifier = Classifier(classifier_config)
    report = await classifier.classify(
        dynamics,
        report_date=datetime.now().strftime("%Y-%m-%d"),
    )
    report.reviewer = report_config.reviewer
    report.show_item_summary = report_config.show_item_summary
    report.group_by_topic = report_config.group_by_topic

    logger.info("分类完成: dynamics=%d, highlights=%d",
                 len(report.dynamics), len(report.highlights))

    # =====================================================================
    # Phase 3 — 持久化 & 渲染输出
    # =====================================================================
    logger.info("Phase 3/3 持久化与渲染输出")

    date_str = datetime.now().strftime("%Y%m%d")
    report_dir = os.path.join(args.output_dir, date_str)
    os.makedirs(report_dir, exist_ok=True)

    # 3a. 保存分类报告 JSON
    json_path = os.path.join(report_dir, "classified_report.json")
    dump_classified_to_json(report, json_path)

    renderer = Renderer()

    # 3b. 渲染 Markdown 报告
    md_path = os.path.join(report_dir, f"gbc_report_{date_str}.md")
    markdown = renderer.render(
        report.dynamics,
        report.highlights,
        issue_title=report.issue_title,
        reviewer=report.reviewer,
        show_item_summary=report.show_item_summary,
        group_by_topic=report.group_by_topic,
    )
    if not markdown:
        logger.error("Markdown 渲染结果为空")
        sys.exit(1)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(markdown)
    logger.info("Markdown 报告已保存至 %s", md_path)

    # 3c. 渲染独立 HTML 页面（浏览器直接打开）
    html_path = os.path.join(report_dir, f"gbc_report_{date_str}.html")
    html_page = renderer.render_html(
        report.dynamics,
        report.highlights,
        issue_title=report.issue_title,
        reviewer=report.reviewer,
        group_by_topic=report.group_by_topic,
    )
    if not html_page:
        logger.error("HTML 页面渲染结果为空")
        sys.exit(1)
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html_page)
    logger.info("HTML 页面已保存至 %s", html_path)

    # 3d. 渲染富文本（剪贴板格式）
    richtext_path = os.path.join(report_dir, f"gbc_report_{date_str}.richtext")
    richtext_content = renderer.render_richtext(
        report.dynamics,
        report.highlights,
        issue_title=report.issue_title,
        reviewer=report.reviewer,
        show_item_summary=report.show_item_summary,
        group_by_topic=report.group_by_topic,
    )
    if not richtext_content:
        logger.error("富文本渲染结果为空")
        sys.exit(1)
    with open(richtext_path, "w", encoding="utf-8") as f:
        f.write(richtext_content)
    logger.info("富文本已保存至 %s", richtext_path)

    # 3e. 写入剪贴板（格式 ID 49462 = HTML Format）
    if not args.no_clipboard:
        _write_clipboard_html(richtext_content)

    # ---- 摘要输出 ----
    label_counts: dict[str, int] = {}
    for c in report.dynamics:
        label_counts[c.label] = label_counts.get(c.label, 0) + 1

    logger.info("---- 分类摘要 ----")
    for label in ["本周日程", "刺团情报", "动画情报", "周边情报", "成员动态", "其它"]:
        count = label_counts.get(label, 0)
        if count > 0:
            logger.info("  %s: %d 条", label, count)


# ---------------------------------------------------------------------------
# 凭据持久化
# ---------------------------------------------------------------------------


def _save_credentials_to_yaml(yaml_path: str, cookie: str, user_agent: str) -> None:
    """将从 Chrome 获取的凭据写回 config.yaml。

    写入失败仅记录 warning，不中断主流程。
    """
    try:
        with open(yaml_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
    except Exception as exc:
        logger.warning("无法读取 config.yaml 以保存凭据: %s", exc)
        return

    data.setdefault("scraper", {})
    data["scraper"]["cookie"] = cookie
    data["scraper"]["user_agent"] = user_agent

    try:
        with open(yaml_path, "w", encoding="utf-8") as f:
            yaml.dump(
                data, f,
                allow_unicode=True,
                default_flow_style=False,
                sort_keys=False,
            )
        logger.info("已将凭据写入 config.yaml（cookie=%d chars）", len(cookie))
    except Exception as exc:
        logger.warning("无法写入 config.yaml: %s", exc)


# ---------------------------------------------------------------------------
# 剪贴板
# ---------------------------------------------------------------------------

_CF_BILIBILI = 49462  # B 站专栏编辑器自定义格式 ID

def _write_clipboard_html(html_content: str) -> None:
    """将 HTML 周报写入 Windows 剪贴板（CF_HTML + B站自定义格式 + 纯文本）。

    粘贴到富文本编辑器即可渲染为带卡片的富文本周报。
    """
    try:
        import win32clipboard
    except ImportError:
        logger.warning("pywin32 未安装，跳过剪贴板写入")
        return

    try:
        html_bytes = html_content.encode("utf-8")

        # 注册标准 CF_HTML 格式（动态获取 ID）
        cf_html = win32clipboard.RegisterClipboardFormat("HTML Format")

        # 提取纯文本做回退
        import re
        plain_text = re.sub(r"<[^>]+>", "", html_content)
        header_end = plain_text.find("<html>")
        if header_end != -1:
            plain_text = plain_text[header_end:]
        plain_text = re.sub(r"<[^>]+>", "", plain_text)
        plain_text = re.sub(r"\n{3,}", "\n\n", plain_text).strip()

        win32clipboard.OpenClipboard()
        win32clipboard.EmptyClipboard()

        # 1. 标准 CF_HTML — Ctrl+V 用这个
        win32clipboard.SetClipboardData(cf_html, html_bytes)

        # 2. 自定义 49462 — B 站"导入"按钮专用
        win32clipboard.SetClipboardData(_CF_BILIBILI, html_bytes)

        # 3. 纯文本回退
        win32clipboard.SetClipboardData(win32clipboard.CF_UNICODETEXT, plain_text)

        win32clipboard.CloseClipboard()
        logger.info("富文本报告已写入剪贴板 (size=%d bytes)，可直接 Ctrl+V 粘贴到B站专栏编辑器",
                     len(html_bytes))
    except Exception as exc:
        logger.warning("剪贴板写入失败: %s", exc)


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    _setup_logging(args.verbose)
    asyncio.run(async_main(args))


if __name__ == "__main__":
    main()
