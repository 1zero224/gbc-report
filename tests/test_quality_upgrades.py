"""Tests covering P0, P1, and P2 weekly report quality upgrades."""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.classifier import (
    ClassificationReport,
    ClassifiedDynamic,
    _SYSTEM_PROMPT,
    _apply_calibration_updates,
    _build_highlight_inputs,
    _parse_classification,
    _parse_highlights,
)
from src.parser import (
    FeedItem,
    PostDynamic,
    TextDynamic,
    User,
    is_weekly_report_dynamic,
    parse_item,
)
from src.renderer import Renderer, dump_classified_to_json, load_classified_from_json
from src.sidecar import apply_review_and_rerender
from src.sidecar_core import (
    CHINA_TZ,
    GeneratedFiles,
    GenerationContext,
    HistoryRecord,
    build_preflight_summary,
    compute_next_issue_title,
    generate_with_state,
    load_published_ids,
)


def test_parser_word_common_stats_and_self_filter() -> None:
    word_item = FeedItem.model_validate({
        "id_str": "2001",
        "type": "DYNAMIC_TYPE_WORD",
        "modules": {
            "module_author": {"mid": 1, "name": "GirlsBandCry非公式", "pub_ts": "1781481601"},
            "module_dynamic": {"desc": {"text": "点击预约按钮，不错过直播"}},
            "module_stat": {
                "like": {"count": 120},
                "comment": {"count": 15},
                "forward": {"count": 8},
            },
        },
    })
    parsed_word = parse_item(word_item)
    assert isinstance(parsed_word, TextDynamic)
    assert parsed_word.dynamic_type == 4
    assert "预约" in parsed_word.content
    assert parsed_word.likes == 120
    assert parsed_word.comments == 15
    assert parsed_word.reposts == 8
    assert not is_weekly_report_dynamic(parsed_word)

    common_item = FeedItem.model_validate({
        "id_str": "2002",
        "type": "DYNAMIC_TYPE_COMMON_VERTICAL",
        "modules": {
            "module_author": {"mid": 1, "name": "GirlsBandCry非公式", "pub_ts": "1781481602"},
            "module_dynamic": {
                "desc": {"text": "现已上线！！！"},
                "major": {
                    "type": "MAJOR_TYPE_COMMON",
                    "common": {
                        "title": "GBC 韩漫上线",
                        "desc": "官方正版连载",
                        "cover": "https://example.com/c.jpg",
                    },
                },
            },
        },
    })
    parsed_common = parse_item(common_item)
    assert isinstance(parsed_common, TextDynamic)
    assert parsed_common.dynamic_type == 2048
    assert "GBC 韩漫上线" in parsed_common.content
    assert len(parsed_common.media) == 1

    weekly_article = PostDynamic(
        dynamic_id="2003",
        dynamic_type=64,
        title="刺刺周报—2026/11 第3期",
        description="刺刺们好，欢迎收看本期刺刺周报！",
    )
    normal_article = PostDynamic(
        dynamic_id="2004",
        dynamic_type=64,
        title="【剧场版 全新简介】无刺有刺",
        description="剧场版官网简介",
    )
    assert is_weekly_report_dynamic(weekly_article)
    assert not is_weekly_report_dynamic(normal_article)


def test_classifier_extended_fields_calibration_and_highlights() -> None:
    res = _parse_classification(json.dumps({
        "label": "刺团情报",
        "reasoning": "手游新团单曲",
        "summary": "Canna Lily 第二张单曲上线",
        "member": "",
        "topic": "手游新团新曲",
        "importance": 3,
        "excluded": False,
        "exclude_reason": "",
    }, ensure_ascii=False))
    assert res.label == "刺团情报"
    assert res.topic == "手游新团新曲"
    assert res.importance == 3
    assert res.excluded is False

    d1 = ClassifiedDynamic(
        label="本周日程",
        summary="上周二刺刺广播提醒",
        importance=1,
        source=TextDynamic(dynamic_id="1", content="今晚是刺刺广播！", timestamp=1781000000, likes=30),
    )
    d2 = ClassifiedDynamic(
        label="成员动态",
        member="夕莉",
        summary="夕莉东南亚巡演vlog中字",
        importance=3,
        source=PostDynamic(dynamic_id="2", dynamic_type=8, bvid="BV1", title="夕莉vlog", timestamp=1781000100, likes=500),
    )
    changed = _apply_calibration_updates(
        [d1, d2],
        [
            {"idx": 0, "excluded": True, "exclude_reason": "已过期广播提醒"},
            {"idx": 1, "label": "刺团情报", "topic": "东南亚巡演vlog"},
        ],
    )
    assert changed == 2
    assert d1.excluded is True
    assert d2.label == "刺团情报"
    assert d2.member == ""
    assert d2.topic == "东南亚巡演vlog"

    hl_inputs = _build_highlight_inputs([d1, d2])
    assert len(hl_inputs) == 1
    assert "夕莉东南亚巡演vlog中字" in hl_inputs[0]
    assert "赞:500" in hl_inputs[0]

    cleaned = _parse_highlights('["新剧场版定档2027年5月。", "手游主题曲公开。"]')
    assert cleaned == ["新剧场版定档2027年5月", "手游主题曲公开"]


def test_renderer_topic_grouping_captions_exclusions_and_review() -> None:
    items = [
        ClassifiedDynamic(
            label="刺团情报",
            summary="港刺专访 Part 1 上线",
            topic="港刺专访系列",
            source=PostDynamic(dynamic_id="10", dynamic_type=8, bvid="BV10", title="港刺专访 Part 1"),
        ),
        ClassifiedDynamic(
            label="刺团情报",
            summary="港刺专访 Part 2 上线",
            topic="港刺专访系列",
            source=PostDynamic(dynamic_id="11", dynamic_type=8, bvid="BV11", title="港刺专访 Part 2"),
        ),
        ClassifiedDynamic(
            label="周边情报",
            summary="仁菜可动拼装模型正式开启预售",
            source=TextDynamic(dynamic_id="12", dynamic_type=2, content="冲冲冲！", user=User(uname="GirlsBandCry非公式")),
        ),
        ClassifiedDynamic(
            label="其它",
            summary="孤独摇滚新春会小游戏",
            excluded=True,
            exclude_reason="非GBC内容",
            source=TextDynamic(dynamic_id="13", dynamic_type=2, content="孤独摇滚新春会"),
        ),
    ]

    renderer = Renderer()
    md = renderer.render(
        items,
        ["港刺专访系列上线"],
        issue_title="刺刺周报—2026/12 第2期",
        reviewer="A2u7",
        show_item_summary=True,
        group_by_topic=True,
    )
    assert "# 刺刺周报—2026/12 第2期" in md
    assert "## 港刺专访系列" in md
    assert "> 仁菜可动拼装模型正式开启预售" in md
    assert "孤独摇滚" not in md
    assert "审核：A2u7" in md

    rt = renderer.render_richtext(
        items,
        ["港刺专访系列上线"],
        issue_title="刺刺周报—2026/12 第2期",
        reviewer="A2u7",
        show_item_summary=True,
        group_by_topic=True,
    )
    assert "刺刺周报—2026/12 第2期" in rt
    assert "港刺专访系列" in rt
    assert "仁菜可动拼装模型正式开启预售" in rt
    assert "审核：A2u7" in rt
    assert "孤独摇滚" not in rt

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        json_path = tmp / "classified_report.json"
        md_path = tmp / "report.md"
        html_path = tmp / "report.html"
        rt_path = tmp / "report.richtext"

        report = ClassificationReport(
            dynamics=items,
            highlights=["港刺专访系列上线"],
            issue_title="刺刺周报—2026/12 第2期",
            reviewer="A2u7",
        )
        dump_classified_to_json(report, str(json_path))
        loaded = load_classified_from_json(str(json_path))
        assert loaded.issue_title == "刺刺周报—2026/12 第2期"
        assert loaded.dynamics[3].excluded is True

        res = apply_review_and_rerender(
            json_path,
            {
                "issue_title": "刺刺周报—2026/12 第3期",
                "reviewer": "PlutoQiu",
                "highlights": ["审校后的重点摘要"],
                "show_item_summary": True,
                "group_by_topic": True,
                "items": [
                    {"dynamic_id": "12", "label": "动画情报", "excluded": False, "summary": "改后摘要"},
                ],
            },
            markdown_path=md_path,
            html_path=html_path,
            richtext_path=rt_path,
            copy_to_clipboard=False,
        )
        assert res["active_count"] == 3
        assert "刺刺周报—2026/12 第3期" in md_path.read_text(encoding="utf-8")
        assert "审核：PlutoQiu" in rt_path.read_text(encoding="utf-8")


def test_sidecar_state_incomplete_window_and_issue_number() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        config_path = tmp / "config.yaml"
        state_path = tmp / "state.json"
        history_path = tmp / "history.json"
        reports_dir = tmp / "reports"
        config_path.write_text(
            "scraper:\n  dynamic_start_at: '2026-12-01T00:00:00+08:00'\n",
            encoding="utf-8",
        )
        history_path.write_text(
            json.dumps([
                HistoryRecord(
                    id="20261202T100000",
                    created_at="2026-12-02T10:00:00+08:00",
                    since="2026-11-25T10:00:00+08:00",
                    until="2026-12-02T10:00:00+08:00",
                    dynamic_count=20,
                    report_dir=reports_dir,
                    markdown_path=reports_dir / "a.md",
                    html_path=reports_dir / "a.html",
                    richtext_path=reports_dir / "a.richtext",
                    json_path=reports_dir / "a.json",
                ).to_json()
            ]),
            encoding="utf-8",
        )

        next_title = compute_next_issue_title(
            history_path,
            datetime(2026, 12, 9, 12, 0, tzinfo=CHINA_TZ),
        )
        assert next_title == "刺刺周报—2026/12 第2期"

        preflight = build_preflight_summary(
            total_scraped=30,
            deduped_count=5,
            overlap_ratio=0.6,
            window_incomplete=True,
            window_warning="窗口未覆盖",
            total_included=20,
            excluded_count=5,
            video_count=4,
            article_count=1,
        )
        assert preflight["window_incomplete"] is True
        assert len(preflight["warnings"]) >= 3

        async def _fake_pipeline(_cfg, rdir, _since, _until, rid, _emit):
            out = rdir / rid
            out.mkdir(parents=True, exist_ok=True)
            rt = out / "r.richtext"
            rt.write_text("ok", encoding="utf-8")
            return GeneratedFiles(
                dynamic_count=2,
                report_dir=out,
                markdown_path=out / "r.md",
                html_path=out / "r.html",
                richtext_path=rt,
                json_path=out / "r.json",
                window_incomplete=True,
                published_dynamic_ids=("id1", "id2"),
                published_bvids=("BV1",),
            )

        ctx = GenerationContext(
            config_path=config_path,
            state_path=state_path,
            history_path=history_path,
            reports_dir=reports_dir,
        )
        asyncio.run(
            generate_with_state(
                ctx,
                _fake_pipeline,
                lambda _p: None,
                now=datetime(2026, 12, 9, 12, 0, tzinfo=CHINA_TZ),
            )
        )
        # 采集不完整时，不应推进 dynamic_start_at
        assert "2026-12-01T00:00:00+08:00" in config_path.read_text(encoding="utf-8")
        # 但已发布 ID 应正确持久化
        dyn_ids, bvids, last_ids = load_published_ids(state_path)
        assert dyn_ids == {"id1", "id2"}
        assert bvids == {"BV1"}
        assert last_ids == {"id1", "id2"}


def test_few_shot_member_antispam_and_preflight_coverage() -> None:
    # 1. 验证 4 条真实 Few-Shot 示例已注入 Prompt
    for kw in ("今晚是刺刺广播", "Canna Lily", "东南亚巡演vlog", "孤独摇滚新春会"):
        assert kw in _SYSTEM_PROMPT

    # 2. 验证成员动态按 importance/赞数排序 + 同日高频(>=3条)聚合防刷屏
    base_ts = 1794556800  # 2026-11-13
    member_items = [
        ClassifiedDynamic(
            label="成员动态",
            member="朱李",
            summary="普通日常1",
            importance=1,
            source=TextDynamic(dynamic_id="m1", content="日常1", timestamp=base_ts + 100, likes=20),
        ),
        ClassifiedDynamic(
            label="成员动态",
            member="朱李",
            summary="普通日常2",
            importance=1,
            source=TextDynamic(dynamic_id="m2", content="日常2", timestamp=base_ts + 200, likes=50),
        ),
        ClassifiedDynamic(
            label="成员动态",
            member="朱李",
            summary="普通日常3",
            importance=2,
            source=TextDynamic(dynamic_id="m3", content="日常3", timestamp=base_ts + 300, likes=80),
        ),
        ClassifiedDynamic(
            label="成员动态",
            member="朱李",
            summary="高赞重磅生日祝福",
            importance=3,
            source=TextDynamic(dynamic_id="m4", content="生日快乐", timestamp=base_ts + 50, likes=999),
        ),
    ]
    md = Renderer().render(
        member_items,
        ["朱李重磅动态"],
        issue_title="刺刺周报—2026/11 第4期",
        group_by_topic=True,
    )
    assert "动态合集（共 3 条）" in md
    # 高重要度(importance=3) 应排在同日合集标题之前
    assert md.index("生日快乐") < md.index("动态合集（共 3 条）")

    # 3. 验证 Preflight 视频/专栏覆盖率核验与时间覆盖字段
    pf = build_preflight_summary(
        total_scraped=50,
        deduped_count=2,
        overlap_ratio=0.55,
        window_incomplete=False,
        window_warning="",
        total_included=40,
        excluded_count=8,
        video_count=5,
        article_count=1,
        scraped_video_count=7,
        scraped_article_count=2,
        window_since="2026-11-01 00:00:00",
        window_until="2026-11-12 00:00:00",
        actual_oldest="2026-11-01 12:00",
        actual_newest="2026-11-11 23:00",
    )
    assert pf["high_overlap"] is True
    assert pf["scraped_video_count"] == 7
    assert pf["scraped_article_count"] == 2
    assert any("视频" in w for w in pf["warnings"])
    assert any("专栏" in w for w in pf["warnings"])

    # 4. 验证 sidecar generate --no-copy CLI 参数
    from src.sidecar import _build_parser
    args = _build_parser().parse_args([
        "generate", "--config", "c.yaml", "--state", "s.json",
        "--history", "h.json", "--reports-dir", "r", "--no-copy",
    ])
    assert args.no_copy is True

