"""将 .richtext 文件写入剪贴板（支持多种格式），然后可直接在 B 站专栏 Ctrl+V 粘贴。

用法:
    python scripts/paste_richtext.py reports/20260602/gbc_report_20260602.richtext
"""

from __future__ import annotations

import sys

import win32clipboard

CF_BILIBILI_CUSTOM = 49462  # B 站专栏编辑器自定义格式 ID


def main() -> None:
    if len(sys.argv) < 2:
        print("用法: python scripts/paste_richtext.py <文件路径>")
        sys.exit(1)

    path = sys.argv[1]
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()

    # 注册标准 HTML Format（动态获取当前系统的格式 ID）
    cf_html = win32clipboard.RegisterClipboardFormat("HTML Format")

    # 从内容中提取纯文本（去掉 HTML 标签）作为回退
    import re
    plain_text = re.sub(r"<[^>]+>", "", content)
    # 去掉 CF_HTML 头部
    header_end = plain_text.find("<html>")
    if header_end != -1:
        plain_text = plain_text[header_end:]
    plain_text = re.sub(r"<[^>]+>", "", plain_text)
    plain_text = re.sub(r"\n{3,}", "\n\n", plain_text).strip()

    raw_bytes = content.encode("utf-8")

    win32clipboard.OpenClipboard()
    try:
        win32clipboard.EmptyClipboard()

        # 1. 标准 CF_HTML — B 站 Ctrl+V 用这个
        win32clipboard.SetClipboardData(cf_html, raw_bytes)

        # 2. 自定义 49462 — B 站"导入"按钮专用
        win32clipboard.SetClipboardData(CF_BILIBILI_CUSTOM, raw_bytes)

        # 3. 纯文本回退
        win32clipboard.SetClipboardData(win32clipboard.CF_UNICODETEXT, plain_text)
    finally:
        win32clipboard.CloseClipboard()

    print(f"已写入剪贴板 ({len(raw_bytes)} bytes)")
    print("格式: HTML Format / B站 49462 / 纯文本")
    print("现在去 B 站专栏编辑器 Ctrl+V 即可粘贴")


if __name__ == "__main__":
    main()
