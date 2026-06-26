"""Scraper time-window helpers."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import ScraperConfig
from src.scraper import resolve_cutoff_timestamp, resolve_profile_dir


def test_since_timestamp_overrides_lookback_days() -> None:
    config = ScraperConfig(lookback_days=7, since_timestamp=1_717_200_000)

    assert resolve_cutoff_timestamp(config, now_ts=1_800_000_000) == 1_717_200_000


def test_lookback_days_used_without_since_timestamp() -> None:
    config = ScraperConfig(lookback_days=7, since_timestamp=0)

    assert resolve_cutoff_timestamp(config, now_ts=1_800_000_000) == 1_799_395_200


def test_configured_profile_dir_overrides_run_dir() -> None:
    config = ScraperConfig(chrome_profile_dir="D:/appdata/gbc-report/chrome_profile")

    assert resolve_profile_dir(config, Path("D:/portable")) == Path(
        "D:/appdata/gbc-report/chrome_profile",
    )


def main() -> None:
    test_since_timestamp_overrides_lookback_days()
    test_lookback_days_used_without_since_timestamp()
    test_configured_profile_dir_overrides_run_dir()
    print("scraper window tests passed")


if __name__ == "__main__":
    main()
