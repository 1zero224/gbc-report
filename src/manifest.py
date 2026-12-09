"""Client and conversion helpers for the gbc_bot provenance manifest."""

from __future__ import annotations

import asyncio
import json
from urllib.parse import urlencode
from datetime import datetime
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from typing import Any

from src.parser import MediaItem, TextDynamic, User


def _fetch_page(url: str, token: str, since: datetime, until: datetime, cursor: str = "") -> dict[str, Any]:
    query = urlencode({
        "since": since.isoformat(),
        "until": until.isoformat(),
        "limit": 5000,
        "cursor": cursor,
    })
    separator = "&" if "?" in url else "?"
    target = f"{url}{separator}{query}"
    request = Request(target, headers={"Authorization": f"Bearer {token}"})
    try:
        with urlopen(request, timeout=30) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        raise RuntimeError(f"manifest API HTTP {exc.code}") from exc
    except (URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"manifest API request failed: {exc}") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("items"), list):
        raise RuntimeError("manifest API returned an invalid payload")
    return payload


async def fetch_manifest(url: str, token: str, since: datetime, until: datetime) -> dict[str, Any]:
    if not url.strip() or not token.strip():
        raise ValueError("manifest_api_url and manifest_api_token are required")
    endpoint = url.strip().rstrip("/")
    items: list[dict[str, Any]] = []
    roast_sources: list[dict[str, Any]] = []
    cursor = ""
    for _page in range(50):
        page = await asyncio.to_thread(_fetch_page, endpoint, token.strip(), since, until, cursor)
        items.extend(item for item in page["items"] if isinstance(item, dict))
        if not cursor and isinstance(page.get("roast_sources"), list):
            roast_sources = [item for item in page["roast_sources"] if isinstance(item, dict)]
        cursor = str(page.get("next_cursor", "") or "")
        if not cursor:
            return {
                **page,
                "items": items,
                "source_count": len(items),
                "roast_sources": roast_sources,
                "next_cursor": "",
            }
    raise RuntimeError("manifest API exceeded the 50-page safety limit")


def _media(items: Any) -> list[MediaItem]:
    if not isinstance(items, list):
        return []
    return [MediaItem(url=str(item["url"]), width=0, height=0)
            for item in items if isinstance(item, dict) and item.get("url")]


def _source(item: dict[str, Any]) -> TextDynamic:
    author = item.get("author") if isinstance(item.get("author"), dict) else {}
    reposter = item.get("reposter") if isinstance(item.get("reposter"), dict) else {}
    source = TextDynamic(
        dynamic_id=str(item.get("tweet_id", "")),
        dynamic_type=2,
        timestamp=int(item.get("timestamp", 0) or 0),
        content=str(item.get("text", "") or ""),
        media=_media(item.get("media")),
        user=User(
            uid=int(author.get("uid", 0) or 0) if str(author.get("uid", "")).isdigit() else 0,
            uname=str(author.get("name") or author.get("screen_name") or ""),
        ),
        external_url=str(item.get("tweet_url", "") or ""),
        provenance_matches=[item],
    )
    if reposter.get("screen_name"):
        source.content = (
            f"[源推文作者 @{author.get('screen_name', '')}]\n"
            f"[转推者 @{reposter.get('screen_name', '')}]\n"
            f"{source.content}"
        )
    return source


def manifest_to_dynamics(payload: dict[str, Any]) -> list[TextDynamic]:
    return [_source(item) for item in payload.get("items", []) if isinstance(item, dict)]
