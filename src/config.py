"""运行时配置管理。

配置可通过多种来源注入，优先级由高到低：
    命令行参数 > config.yaml > 硬编码默认值。

用法::

    scraper = ScraperConfig.from_yaml("config.yaml")
    scraper = scraper.apply_cli_overrides(host_uid="123", days=14)
"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass, field, fields as dc_fields
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# YAML 工具
# ---------------------------------------------------------------------------


def _load_yaml_section(yaml_path: str, section: str) -> dict[str, Any]:
    """从 YAML 文件中读取指定 section，失败返回空字典。"""
    try:
        import yaml
        with open(yaml_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return data.get(section, {}) if isinstance(data, dict) else {}
    except FileNotFoundError:
        logger.debug("配置文件不存在: %s", yaml_path)
    except Exception as exc:
        logger.warning("读取配置文件失败: %s — %s", yaml_path, exc)
    return {}


def _apply_yaml_overrides(cls: type, yaml_section: dict[str, Any]) -> dict[str, Any]:
    """将 YAML section 中的值映射为 dataclass 构造参数。"""
    kwargs: dict[str, Any] = {}
    for f in dc_fields(cls):
        if f.name in yaml_section:
            kwargs[f.name] = yaml_section[f.name]
    return kwargs


# ---------------------------------------------------------------------------
# Scraper 配置
# ---------------------------------------------------------------------------


@dataclass
class ScraperConfig:
    """数据采集器配置。"""

    host_uid: str = ""
    """目标 B 站用户 UID。"""

    cookie: str = ""
    """B 站账号 Cookie（需包含 SESSDATA）。"""

    user_agent: str = (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/148.0.0.0 Safari/537.36"
    )

    chrome_profile_dir: str = ""
    """浏览器持久化 profile 目录；为空时使用运行目录下的临时 profile。"""

    browser_executable_path: str = ""
    """系统 Chromium 浏览器可执行文件路径；为空时回退到 Patchright 默认 Chrome channel。"""

    dynamic_start_at: str = ""
    """动态采集开始时间，ISO 格式，东八区，例如 2026-06-06T12:03:01+08:00。"""

    lookback_days: int = 7
    """回溯天数。"""

    since_timestamp: int = 0
    """精确回溯起点 Unix 时间戳；大于 0 时优先于 lookback_days。"""

    min_delay: float = 2.0
    """滚动操作间最小随机延迟（秒）。"""

    max_delay: float = 5.0
    """滚动操作间最大随机延迟（秒）。"""

    max_retries: int = 3
    """浏览器导航重试次数（暂未使用）。"""

    manifest_api_url: str = ""
    """gbc_bot 只读 manifest API 地址；为空时使用 B 站采集。"""

    manifest_api_token: str = ""
    """gbc_bot manifest API Bearer token。"""

    # ---- 工厂方法 ---------------------------------------------------------

    @classmethod
    def from_yaml(cls, yaml_path: str = "") -> "ScraperConfig":
        """从 YAML 文件的 ``scraper`` 段加载配置。

        Args:
            yaml_path: YAML 文件路径；为空或不存在时使用默认值。
        """
        section = _load_yaml_section(yaml_path, "scraper") if yaml_path else {}
        kwargs = _apply_yaml_overrides(cls, section)
        return cls(**kwargs)

    # ---- 覆写方法 ---------------------------------------------------------

    def apply_cli_overrides(
        self,
        host_uid: str = "",
        cookie: str = "",
        lookback_days: int = 0,
        min_delay: float | None = None,
        max_delay: float | None = None,
    ) -> "ScraperConfig":
        """在已有配置基础上应用命令行参数覆写。

        仅非零/非空参数会覆写当前值。
        """
        return ScraperConfig(
            host_uid=host_uid or self.host_uid,
            cookie=cookie or self.cookie,
            user_agent=self.user_agent,
            chrome_profile_dir=self.chrome_profile_dir,
            browser_executable_path=self.browser_executable_path,
            dynamic_start_at=self.dynamic_start_at,
            lookback_days=lookback_days or self.lookback_days,
            since_timestamp=self.since_timestamp,
            min_delay=min_delay if min_delay is not None else self.min_delay,
            max_delay=max_delay if max_delay is not None else self.max_delay,
            max_retries=self.max_retries,
            manifest_api_url=self.manifest_api_url,
            manifest_api_token=self.manifest_api_token,
        )


# ---------------------------------------------------------------------------
# Classifier 配置
# ---------------------------------------------------------------------------


@dataclass
class ClassifierConfig:
    """大模型分类器配置。"""

    api_mode: str = "oai"
    """API 调用模式：``oai``=OpenAI 兼容接口；``gemini``=Gemini 原生 generateContent。"""

    api_base_url: str = "https://api.xiaomimimo.com/v1"
    """LLM API 基础地址（OpenAI 兼容接口或 Gemini API 根地址）。"""

    api_key: str = ""
    """API 密钥。"""

    model: str = "mimo-v2.5"
    """模型名称。"""

    gemini_thinking_level: str = ""
    """Gemini 原生模式的思考档位（minimal/low/medium/high/xhigh），留空则不下发。"""

    max_concurrency: int = 5
    """并发请求上限。"""

    max_retries: int = 3
    """单条动态分类的最大重试次数。"""

    max_completion_tokens: int = 32768
    """LLM 输出的最大 token 数。"""

    max_images: int = 9
    """单条动态附带的最大图片数。"""

    request_timeout: float = 60.0
    """单次 API 请求超时（秒）。"""

    enable_batch_calibration: bool = True
    """是否启用二阶段批量全局校准（同类对齐、事件聚类、过期日程清理）。"""

    # ---- 工厂方法 ---------------------------------------------------------

    @classmethod
    def from_yaml(cls, yaml_path: str = "") -> "ClassifierConfig":
        """从 YAML 文件的 ``classifier`` 段加载配置。

        Args:
            yaml_path: YAML 文件路径；为空或不存在时使用默认值。
        """
        section = _load_yaml_section(yaml_path, "classifier") if yaml_path else {}
        kwargs = _apply_yaml_overrides(cls, section)
        return cls(**kwargs)

    # ---- 覆写方法 ---------------------------------------------------------

    def apply_cli_overrides(
        self,
        api_key: str = "",
        model: str = "",
        api_mode: str = "",
        max_concurrency: int = 0,
    ) -> "ClassifierConfig":
        """在已有配置基础上应用命令行参数覆写。"""
        return ClassifierConfig(
            api_mode=api_mode or self.api_mode,
            api_base_url=self.api_base_url,
            api_key=api_key or self.api_key,
            model=model or self.model,
            gemini_thinking_level=self.gemini_thinking_level,
            max_concurrency=max_concurrency or self.max_concurrency,
            max_retries=self.max_retries,
            max_completion_tokens=self.max_completion_tokens,
            max_images=self.max_images,
            request_timeout=self.request_timeout,
            enable_batch_calibration=self.enable_batch_calibration,
        )


# ---------------------------------------------------------------------------
# Report 配置
# ---------------------------------------------------------------------------


@dataclass
class ReportConfig:
    """周报排版与审校默认配置。"""

    reviewer: str = ""
    """默认审核人名称（渲染到落款『审核：xxx』）。"""

    show_item_summary: bool = True
    """是否在正文卡片上方显示多模态一句话导读（针对短正文图文尤为有效）。"""

    group_by_topic: bool = True
    """是否将同分类下相同主题（≥2条）的动态按小标题聚合。"""

    strict_preflight: bool = True
    """是否启用发布前质量门禁（窗口不完整时不推进状态、高重合度阻断）。"""

    @classmethod
    def from_yaml(cls, yaml_path: str = "") -> "ReportConfig":
        section = _load_yaml_section(yaml_path, "report") if yaml_path else {}
        kwargs = _apply_yaml_overrides(cls, section)
        return cls(**kwargs)


# ---------------------------------------------------------------------------
# 便捷加载
# ---------------------------------------------------------------------------


_DEFAULT_YAML_PATH = Path(__file__).resolve().parent.parent / "config.yaml"


def load_configs(yaml_path: str | None = None) -> tuple[ScraperConfig, ClassifierConfig]:
    """加载完整配置：YAML → 命令行。

    Args:
        yaml_path: YAML 文件路径；为 ``None`` 时使用项目根目录的 ``config.yaml``。

    Returns:
        ``(ScraperConfig, ClassifierConfig)``。
    """
    path = yaml_path or str(_DEFAULT_YAML_PATH)
    scraper = ScraperConfig.from_yaml(path)
    classifier = ClassifierConfig.from_yaml(path)
    return scraper, classifier


def load_report_config(yaml_path: str | None = None) -> ReportConfig:
    """加载周报排版与审校配置（YAML ``report`` 段）。"""
    path = yaml_path or str(_DEFAULT_YAML_PATH)
    return ReportConfig.from_yaml(path)
