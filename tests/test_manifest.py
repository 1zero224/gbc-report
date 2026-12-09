import asyncio
from datetime import datetime, timezone

from src.classifier import _dynamic_to_text, _format_roast_sources
from src.manifest import fetch_manifest, manifest_to_dynamics
from src.parser import TextDynamic


def test_manifest_conversion_keeps_repost_roles_and_source_url():
    dynamics = manifest_to_dynamics({"items": [{
        "tweet_id": "1",
        "tweet_url": "https://x.com/source/status/1",
        "text": "商品联动",
        "timestamp": 100,
        "author": {"name": "Source", "screen_name": "source", "uid": "1"},
        "relation": "repost",
        "reposter": {"name": "Relay", "screen_name": "relay", "uid": "2"},
        "media": [{"owner": "source", "url": "https://img/1"}],
    }]})
    assert dynamics[0].external_url.endswith("/1")
    assert "源推文作者 @source" in dynamics[0].content
    assert "转推者 @relay" in dynamics[0].content
    assert dynamics[0].provenance_matches[0]["tweet_id"] == "1"


def test_fetch_manifest_preserves_roast_sources_as_period_context(monkeypatch):
    from src import manifest

    source = {"tweet_id": "1", "text": "烤推来源", "roast_image_count": 1}
    monkeypatch.setattr(manifest, "_fetch_page", lambda *_args: {
        "items": [{"tweet_id": "feed-1"}],
        "roast_sources": [source],
        "next_cursor": "",
    })
    result = asyncio.run(fetch_manifest(
        "https://example.test/manifest",
        "token",
        datetime(2026, 10, 1, tzinfo=timezone.utc),
        datetime(2026, 10, 8, tzinfo=timezone.utc),
    ))
    assert result["items"] == [{"tweet_id": "feed-1"}]
    assert result["roast_sources"] == [source]


def test_roast_context_is_background_not_bilibili_dynamic_attribution():
    context = _format_roast_sources([{
        "tweet_id": "42",
        "tweet_url": "https://x.com/source/status/42",
        "text": "GBC live announcement",
        "author": {"screen_name": "source"},
        "reposter": {"screen_name": "relay"},
        "relation": "repost",
    }])
    text = _dynamic_to_text(TextDynamic(dynamic_id="opus-1", content="本周动态"), context)
    assert "仅作背景，不与当前 B 站动态绑定" in text
    assert "源作者：@source" in text
    assert "转推者：@relay" in text
    assert "GBC live announcement" in text
    assert "来源推文ID：42" not in text
