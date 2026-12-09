"""渲染器子模块。

提供 Markdown 与富文本（剪贴板 HTML）双格式渲染。

用法::

    from src.renderer import Renderer, dump_classified_to_json, load_classified_from_json

    renderer = Renderer()
    md = renderer.render(dynamics, highlights=["...", "..."])
    rt = renderer.render_richtext(dynamics, highlights=["...", "..."])

命令行::

    python -m src.renderer reports/20260602/classified.json              # Markdown
    python -m src.renderer reports/20260602/classified.json --richtext   # 富文本
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from datetime import datetime

from src.classifier import ClassifiedDynamic
from src.renderer._common import dump_classified_to_json, load_classified_from_json
from src.renderer import html as html_render, markdown, richtext

logger = logging.getLogger(__name__)

# ---- 公开 API ------------------------------------------------------------

__all__ = [
    "Renderer",
    "dump_classified_to_json",
    "load_classified_from_json",
]


class Renderer:
    """渲染器外观 — 委托到子模块。

    Usage::

        renderer = Renderer()
        renderer.render(dynamics)           # Markdown
        renderer.render_richtext(dynamics)  # 富文本（剪贴板 HTML）
    """

    # -- Markdown ----------------------------------------------------------

    def render(
        self,
        dynamics: list[ClassifiedDynamic],
        highlights: list[str] | None = None,
        *,
        issue_title: str = "",
        reviewer: str = "",
        show_item_summary: bool = False,
        group_by_topic: bool = False,
    ) -> str:
        """渲染 Markdown 周报。"""
        return markdown.render(
            dynamics,
            highlights,
            issue_title=issue_title,
            reviewer=reviewer,
            show_item_summary=show_item_summary,
            group_by_topic=group_by_topic,
        )

    # -- HTML 页面 ----------------------------------------------------------

    def render_html(
        self,
        dynamics: list[ClassifiedDynamic],
        highlights: list[str] | None = None,
        *,
        issue_title: str = "",
        reviewer: str = "",
        show_item_summary: bool = True,
        group_by_topic: bool = False,
    ) -> str:
        """渲染独立 HTML 页面，可直接在浏览器中打开。"""
        return html_render.render(
            dynamics,
            highlights,
            issue_title=issue_title,
            reviewer=reviewer,
            show_item_summary=show_item_summary,
            group_by_topic=group_by_topic,
        )

    # -- Richtext ----------------------------------------------------------

    def render_richtext(
        self,
        dynamics: list[ClassifiedDynamic],
        highlights: list[str] | None = None,
        *,
        issue_title: str = "",
        reviewer: str = "",
        show_item_summary: bool = False,
        group_by_topic: bool = False,
    ) -> str:
        """渲染剪贴板兼容富文本。"""
        return richtext.render(
            dynamics,
            highlights,
            issue_title=issue_title,
            reviewer=reviewer,
            show_item_summary=show_item_summary,
            group_by_topic=group_by_topic,
        )


# ---- CLI -----------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="GBC 周报渲染器 — 从分类 JSON 生成 Markdown / 富文本周报",
    )
    parser.add_argument("json_path", help="分类结果 JSON 文件路径")
    parser.add_argument(
        "--html", action="store_true",
        help="输出独立 HTML 页面（可在浏览器中打开）",
    )
    parser.add_argument(
        "--richtext", action="store_true",
        help="输出剪贴板兼容富文本格式（默认 Markdown）",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="启用 DEBUG 日志")
    return parser


def main() -> None:
    """CLI 入口: ``python -m src.renderer <classified.json> [--richtext]``"""
    parser = _build_cli_parser()
    args = parser.parse_args()

    level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    if not os.path.isfile(args.json_path):
        logger.error("JSON 文件不存在: %s", args.json_path)
        sys.exit(1)

    report = load_classified_from_json(args.json_path)
    if not report.dynamics:
        logger.warning("JSON 文件中无分类数据")
        return

    renderer = Renderer()
    json_dir = os.path.dirname(os.path.abspath(args.json_path))
    date_str = datetime.now().strftime("%Y%m%d")

    if args.richtext:
        output = renderer.render_richtext(report.dynamics, report.highlights)
        ext = ".richtext"
    elif args.html:
        output = renderer.render_html(report.dynamics, report.highlights)
        ext = ".html"
    else:
        output = renderer.render(report.dynamics, report.highlights)
        ext = ".md"

    if not output:
        logger.error("渲染结果为空")
        sys.exit(1)

    output_path = os.path.join(json_dir, f"gbc_report_{date_str}{ext}")
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(output)

    logger.info("报告已保存至 %s", output_path)


if __name__ == "__main__":
    main()
