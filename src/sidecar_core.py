"""Shared sidecar state, history, and browser detection helpers."""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any


DEFAULT_FIRST_LOOKBACK_DAYS = 7
HISTORY_LIMIT = 50
PUBLISHED_ID_LIMIT = 2000
PUBLISHED_BVID_LIMIT = 1000
HIGH_OVERLAP_THRESHOLD = 0.5
CHINA_TZ = timezone(timedelta(hours=8))


Emit = Callable[[dict[str, Any]], None]


@dataclass(frozen=True)
class GenerationContext:
    """Filesystem inputs passed by the Tauri host to the Python sidecar."""

    config_path: Path
    state_path: Path
    history_path: Path
    reports_dir: Path


@dataclass(frozen=True)
class GeneratedFiles:
    """Files produced by the scrape/classify/render pipeline."""

    dynamic_count: int
    report_dir: Path
    markdown_path: Path
    html_path: Path
    richtext_path: Path
    json_path: Path
    window_incomplete: bool = False
    published_dynamic_ids: tuple[str, ...] = ()
    published_bvids: tuple[str, ...] = ()
    preflight_warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class BrowserExecutable:
    """Detected Chromium-family browser usable by Patchright."""

    name: str
    path: Path


@dataclass(frozen=True)
class HistoryRecord:
    """One successful generation record shown in the desktop history view."""

    id: str
    created_at: str
    since: str
    until: str
    dynamic_count: int
    report_dir: Path
    markdown_path: Path
    html_path: Path
    richtext_path: Path
    json_path: Path

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "HistoryRecord":
        return cls(
            id=str(data.get("id", "")),
            created_at=str(data.get("created_at", "")),
            since=str(data.get("since", "")),
            until=str(data.get("until", "")),
            dynamic_count=int(data.get("dynamic_count", 0) or 0),
            report_dir=Path(str(data.get("report_dir", ""))),
            markdown_path=Path(str(data.get("markdown_path", ""))),
            html_path=Path(str(data.get("html_path", ""))),
            richtext_path=Path(str(data.get("richtext_path", ""))),
            json_path=Path(str(data.get("json_path", ""))),
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "created_at": self.created_at,
            "since": self.since,
            "until": self.until,
            "dynamic_count": self.dynamic_count,
            "report_dir": str(self.report_dir),
            "markdown_path": str(self.markdown_path),
            "html_path": str(self.html_path),
            "richtext_path": str(self.richtext_path),
            "json_path": str(self.json_path),
        }


Pipeline = Callable[
    [Path, Path, datetime, datetime, str, Emit],
    Awaitable[GeneratedFiles],
]
CopyRichtext = Callable[[Path], None]


def resolve_generation_window(
    state_path: Path,
    now: datetime | None = None,
) -> tuple[datetime, datetime]:
    """Resolve the inclusive generation window from state.

    First run falls back to seven days. Existing valid state resumes from
    ``last_success_generated_at`` exactly, not from a rounded day count.
    """
    until = _normalize_datetime(now or datetime.now(CHINA_TZ))
    since = until - timedelta(days=DEFAULT_FIRST_LOOKBACK_DAYS)

    if not state_path.exists():
        return since, until

    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
        raw = data.get("last_success_generated_at")
        if raw:
            since = _normalize_datetime(datetime.fromisoformat(str(raw)))
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return since, until

    return since, until


def resolve_configured_dynamic_start(config_path: Path) -> datetime | None:
    """Return the user-editable dynamic start from config, if present."""
    raw = _read_config_dynamic_start(config_path)
    if not raw:
        return None
    try:
        return _normalize_datetime(datetime.fromisoformat(raw))
    except ValueError as exc:
        raise ValueError("动态开始时间格式无效，请使用 2026-06-06T12:03:01+08:00 这样的格式。") from exc


def load_history(history_path: Path) -> list[HistoryRecord]:
    """Load history records, returning an empty list for missing/bad files."""
    if not history_path.exists():
        return []
    try:
        data = json.loads(history_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    if not isinstance(data, list):
        return []
    records: list[HistoryRecord] = []
    for item in data:
        if isinstance(item, dict):
            records.append(HistoryRecord.from_json(item))
    return records


def load_published_ids(state_path: Path) -> tuple[set[str], set[str], set[str]]:
    """从 state.json 加载历史已发布动态 ID、视频 BV 号以及上一期动态 ID 集合。"""
    if not state_path.exists():
        return set(), set(), set()
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return set(), set(), set()
    if not isinstance(data, dict):
        return set(), set(), set()

    dyn_ids = {str(x) for x in data.get("published_dynamic_ids", []) if x}
    bvids = {str(x) for x in data.get("published_bvids", []) if x}
    last_ids = {str(x) for x in data.get("last_report_dynamic_ids", []) if x}
    return dyn_ids, bvids, last_ids


def compute_next_issue_title(history_path: Path, now: datetime) -> str:
    """根据当月历史期数自动计算下一期周报标题（统一阿拉伯数字『第N期』）。"""
    normalized = _normalize_datetime(now)
    ym_prefix = normalized.strftime("%Y-%m")
    ym_display = normalized.strftime("%Y/%m")
    same_month_count = 0
    for record in load_history(history_path):
        if record.created_at.startswith(ym_prefix):
            same_month_count += 1
    return f"刺刺周报—{ym_display} 第{same_month_count + 1}期"


def build_preflight_summary(
    *,
    total_scraped: int,
    deduped_count: int,
    overlap_ratio: float,
    window_incomplete: bool,
    window_warning: str,
    total_included: int,
    excluded_count: int,
    video_count: int,
    article_count: int,
    scraped_video_count: int | None = None,
    scraped_article_count: int | None = None,
    window_since: str = "",
    window_until: str = "",
    actual_oldest: str = "",
    actual_newest: str = "",
    failed_count: int = 0,
    error_samples: list[str] | None = None,
) -> dict[str, Any]:
    """生成发布前质量门禁报告（Preflight Check）。"""
    scraped_v = video_count if scraped_video_count is None else scraped_video_count
    scraped_a = article_count if scraped_article_count is None else scraped_article_count
    high_overlap = overlap_ratio >= HIGH_OVERLAP_THRESHOLD

    warnings: list[str] = []
    if failed_count > 0:
        sample_hint = f"（示例错误：{error_samples[0]}）" if error_samples else ""
        warnings.append(
            f"有 {failed_count} 条动态调用模型失败并回退至「其它」{sample_hint}，请检查 API 稳定性或手动改类。"
        )
    if window_incomplete:
        warnings.append(window_warning or "采集未覆盖完整时间窗口，可能存在漏报。")
    if high_overlap:
        warnings.append(
            f"与上一期动态重合度高达 {overlap_ratio * 100:.0f}%，请确认开始时间设置是否重复。"
        )
    if deduped_count > 0:
        warnings.append(f"已自动过滤 {deduped_count} 条历史已发布动态，避免跨期重复。")
    if scraped_v > video_count:
        warnings.append(
            f"本期采集到 {scraped_v} 条视频，当前拟收录 {video_count} 条（有 {scraped_v - video_count} 条被去重或标剔除，请核验）。"
        )
    if scraped_a > article_count:
        warnings.append(
            f"本期采集到 {scraped_a} 篇专栏，当前拟收录 {article_count} 篇（有 {scraped_a - article_count} 篇被去重或标剔除，请核验）。"
        )
    if excluded_count > 0:
        warnings.append(f"模型建议剔除 {excluded_count} 条无关/过期/重复动态，可在审校面板复核。")
    if total_included == 0:
        warnings.append("过滤后无可发布条目，请在审校面板检查剔除项。")

    return {
        "total_scraped": total_scraped,
        "deduped_count": deduped_count,
        "overlap_ratio": round(overlap_ratio, 3),
        "high_overlap": high_overlap,
        "window_incomplete": window_incomplete,
        "window_since": window_since,
        "window_until": window_until,
        "actual_oldest": actual_oldest,
        "actual_newest": actual_newest,
        "total_included": total_included,
        "excluded_count": excluded_count,
        "scraped_video_count": scraped_v,
        "video_count": video_count,
        "scraped_article_count": scraped_a,
        "article_count": article_count,
        "failed_count": failed_count,
        "error_samples": list(error_samples or []),
        "warnings": warnings,
    }


def _load_state_dict(state_path: Path) -> dict[str, Any]:
    if not state_path.exists():
        return {}
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _merge_recent_ids(existing: list[str], incoming: Iterable[str], limit: int) -> list[str]:
    seen: set[str] = set()
    merged: list[str] = []
    for item in list(incoming) + list(existing):
        val = str(item or "").strip()
        if val and val not in seen:
            seen.add(val)
            merged.append(val)
            if len(merged) >= limit:
                break
    return merged


async def generate_with_state(
    context: GenerationContext,
    pipeline: Pipeline,
    copy_richtext: CopyRichtext,
    *,
    now: datetime | None = None,
    emit: Emit | None = None,
) -> HistoryRecord:
    """Run one generation and update history/state only after full success."""
    emitter = emit or (lambda _event: None)
    job_started_at = _normalize_datetime(now or datetime.now(CHINA_TZ))
    auto_since, until = resolve_generation_window(context.state_path, job_started_at)
    since = resolve_configured_dynamic_start(context.config_path)
    if since is None:
        since = auto_since
        write_config_dynamic_start(context.config_path, since)
    report_id = job_started_at.strftime("%Y%m%dT%H%M%S")

    context.reports_dir.mkdir(parents=True, exist_ok=True)
    emitter({
        "type": "progress",
        "phase": "window",
        "message": f"生成范围 {format_for_display(since)} 至 {format_for_display(until)}",
    })

    files = await pipeline(
        context.config_path,
        context.reports_dir,
        since,
        until,
        report_id,
        emitter,
    )

    copy_richtext(files.richtext_path)

    record = HistoryRecord(
        id=report_id,
        created_at=_iso(job_started_at),
        since=_iso(since),
        until=_iso(until),
        dynamic_count=files.dynamic_count,
        report_dir=files.report_dir,
        markdown_path=files.markdown_path,
        html_path=files.html_path,
        richtext_path=files.richtext_path,
        json_path=files.json_path,
    )
    _prepend_history(context.history_path, record)

    state_data = _load_state_dict(context.state_path)
    if files.published_dynamic_ids:
        state_data["published_dynamic_ids"] = _merge_recent_ids(
            list(state_data.get("published_dynamic_ids", [])),
            files.published_dynamic_ids,
            PUBLISHED_ID_LIMIT,
        )
        state_data["last_report_dynamic_ids"] = list(files.published_dynamic_ids)
    if files.published_bvids:
        state_data["published_bvids"] = _merge_recent_ids(
            list(state_data.get("published_bvids", [])),
            files.published_bvids,
            PUBLISHED_BVID_LIMIT,
        )

    if files.window_incomplete:
        emitter({
            "type": "progress",
            "phase": "preflight",
            "message": "警告：本次采集未覆盖完整时间窗口，已保留原开始时间以便重试补采。",
        })
        if state_data:
            _write_json_atomic(context.state_path, state_data)
    else:
        state_data["last_success_generated_at"] = _iso(job_started_at)
        _write_json_atomic(context.state_path, state_data)
        write_config_dynamic_start(context.config_path, job_started_at)

    return record


def find_chrome_executable(
    *,
    candidates: Iterable[Path] | None = None,
    exists: Callable[[Path], bool] | None = None,
) -> Path | None:
    """Return the first detected Google Chrome executable."""
    return _find_first_existing(
        candidates or _default_chrome_candidates(),
        exists=exists,
    )


def find_edge_executable(
    *,
    candidates: Iterable[Path] | None = None,
    exists: Callable[[Path], bool] | None = None,
) -> Path | None:
    """Return the first detected Microsoft Edge executable."""
    return _find_first_existing(
        candidates or _default_edge_candidates(),
        exists=exists,
    )


def find_chromium_browser_executable(
    *,
    chrome_candidates: Iterable[Path] | None = None,
    edge_candidates: Iterable[Path] | None = None,
    exists: Callable[[Path], bool] | None = None,
) -> BrowserExecutable | None:
    """Return a system Chromium browser, preferring Chrome and falling back to Edge."""
    chrome = find_chrome_executable(candidates=chrome_candidates, exists=exists)
    if chrome:
        return BrowserExecutable(name="Google Chrome", path=chrome)

    edge = find_edge_executable(candidates=edge_candidates, exists=exists)
    if edge:
        return BrowserExecutable(name="Microsoft Edge", path=edge)

    return None


def format_for_display(value: datetime) -> str:
    return _normalize_datetime(value).strftime("%Y-%m-%d %H:%M:%S")


def write_config_dynamic_start(config_path: Path, value: datetime) -> None:
    data = _load_yaml_mapping(config_path)
    scraper = data.setdefault("scraper", {})
    if not isinstance(scraper, dict):
        scraper = {}
        data["scraper"] = scraper
    scraper["dynamic_start_at"] = _iso(value)
    _write_yaml_mapping(config_path, data)


def _read_config_dynamic_start(config_path: Path) -> str:
    data = _load_yaml_mapping(config_path)
    scraper = data.get("scraper", {})
    if not isinstance(scraper, dict):
        return ""
    value = scraper.get("dynamic_start_at", "")
    return str(value).strip() if value else ""


def _load_yaml_mapping(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        import yaml

        loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, TypeError):
        return {}
    if not isinstance(loaded, dict):
        return {}
    return loaded


def _write_yaml_mapping(path: Path, payload: dict[str, Any]) -> None:
    import yaml

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        yaml.dump(payload, allow_unicode=True, default_flow_style=False, sort_keys=False),
        encoding="utf-8",
    )
    tmp.replace(path)


def _prepend_history(history_path: Path, record: HistoryRecord) -> None:
    records = [record] + load_history(history_path)
    payload = [item.to_json() for item in records[:HISTORY_LIMIT]]
    _write_json_atomic(history_path, payload)


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    tmp.replace(path)


def _normalize_datetime(value: datetime) -> datetime:
    if value.tzinfo is None:
        value = value.replace(tzinfo=CHINA_TZ)
    return value.astimezone(CHINA_TZ)


def _iso(value: datetime) -> str:
    return _normalize_datetime(value).isoformat(timespec="seconds")


def _default_chrome_candidates() -> list[Path]:
    candidates: list[Path] = []

    for command in ("chrome.exe", "chrome"):
        found = shutil.which(command)
        if found:
            candidates.append(Path(found))

    candidates.extend(_registry_chrome_candidates())

    for env_name in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA"):
        root = os.environ.get(env_name)
        if root:
            candidates.append(
                Path(root) / "Google" / "Chrome" / "Application" / "chrome.exe",
            )

    return _dedupe_paths(candidates)


def _default_edge_candidates() -> list[Path]:
    candidates: list[Path] = []

    for command in ("msedge.exe", "msedge", "microsoft-edge"):
        found = shutil.which(command)
        if found:
            candidates.append(Path(found))

    candidates.extend(_registry_app_path_candidates("msedge.exe"))

    for env_name in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA"):
        root = os.environ.get(env_name)
        if root:
            candidates.append(
                Path(root) / "Microsoft" / "Edge" / "Application" / "msedge.exe",
            )

    return _dedupe_paths(candidates)


def _registry_chrome_candidates() -> list[Path]:
    return _registry_app_path_candidates("chrome.exe")


def _registry_app_path_candidates(executable_name: str) -> list[Path]:
    if os.name != "nt":
        return []
    try:
        import winreg
    except ImportError:
        return []

    keys = [
        (winreg.HKEY_CURRENT_USER, rf"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\{executable_name}"),
        (winreg.HKEY_LOCAL_MACHINE, rf"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\{executable_name}"),
        (winreg.HKEY_LOCAL_MACHINE, rf"SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\App Paths\{executable_name}"),
    ]
    candidates: list[Path] = []
    for root, key_path in keys:
        try:
            with winreg.OpenKey(root, key_path) as key:
                value, _ = winreg.QueryValueEx(key, None)
                if value:
                    candidates.append(Path(str(value)))
        except OSError:
            continue
    return candidates


def _find_first_existing(
    candidates: Iterable[Path],
    *,
    exists: Callable[[Path], bool] | None = None,
) -> Path | None:
    path_exists = exists or (lambda path: path.is_file())
    for candidate in candidates:
        if candidate and path_exists(candidate):
            return candidate
    return None


def _dedupe_paths(paths: Iterable[Path]) -> list[Path]:
    seen: set[str] = set()
    result: list[Path] = []
    for path in paths:
        key = str(path).lower()
        if key not in seen:
            seen.add(key)
            result.append(path)
    return result
