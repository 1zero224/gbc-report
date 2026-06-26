"""Windows clipboard helpers for Bilibili richtext reports."""

from __future__ import annotations

import re


CF_BILIBILI_CUSTOM = 49462


def extract_plain_text(html_content: str) -> str:
    """Build a plain-text clipboard fallback from a CF_HTML document."""
    plain_text = re.sub(r"<[^>]+>", "", html_content)
    header_end = plain_text.find("<html>")
    if header_end != -1:
        plain_text = plain_text[header_end:]
    plain_text = re.sub(r"<[^>]+>", "", plain_text)
    return re.sub(r"\n{3,}", "\n\n", plain_text).strip()


def write_clipboard_html(html_content: str) -> None:
    """Write richtext HTML to Windows clipboard formats used by Bilibili."""
    try:
        import win32clipboard
    except ImportError as exc:
        raise RuntimeError("pywin32 未安装，无法写入剪贴板") from exc

    html_bytes = html_content.encode("utf-8")
    plain_text = extract_plain_text(html_content)
    cf_html = win32clipboard.RegisterClipboardFormat("HTML Format")

    win32clipboard.OpenClipboard()
    try:
        win32clipboard.EmptyClipboard()
        win32clipboard.SetClipboardData(cf_html, html_bytes)
        win32clipboard.SetClipboardData(CF_BILIBILI_CUSTOM, html_bytes)
        win32clipboard.SetClipboardData(win32clipboard.CF_UNICODETEXT, plain_text)
    finally:
        win32clipboard.CloseClipboard()
