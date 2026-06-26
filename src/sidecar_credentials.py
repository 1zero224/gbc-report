"""Credential helpers used by the desktop sidecar."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.sidecar_core import Emit


def save_credentials_to_yaml(config_path: Path, cookie: str, user_agent: str, emit: Emit) -> None:
    try:
        import yaml

        data: dict[str, Any] = {}
        if config_path.exists():
            loaded = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
            if isinstance(loaded, dict):
                data = loaded
        scraper = data.setdefault("scraper", {})
        if not isinstance(scraper, dict):
            scraper = {}
            data["scraper"] = scraper
        scraper["cookie"] = cookie
        scraper["user_agent"] = user_agent
        config_path.write_text(
            yaml.dump(data, allow_unicode=True, default_flow_style=False, sort_keys=False),
            encoding="utf-8",
        )
        emit({"type": "progress", "phase": "auth", "message": "已获取并保存 B 站 Cookie"})
    except Exception:
        emit({"type": "progress", "phase": "auth", "message": "已获取 Cookie，但写回配置失败，本次仍会继续生成。"})
