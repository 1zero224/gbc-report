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
            summary="港刺专访 Part 1 内部摘要不应泄露",
            caption="",
            topic="港刺专访系列",
            source=PostDynamic(dynamic_id="10", dynamic_type=8, bvid="BV10", title="港刺专访 Part 1"),
        ),
        ClassifiedDynamic(
            label="刺团情报",
            summary="港刺专访 Part 2 内部摘要不应泄露",
            caption="",
            topic="港刺专访系列",
            source=PostDynamic(dynamic_id="11", dynamic_type=8, bvid="BV11", title="港刺专访 Part 2"),
        ),
        ClassifiedDynamic(
            label="刺团情报",
            summary="独立条目内部摘要",
            caption="拉刺对邦一周年",
            topic="",
            source=TextDynamic(dynamic_id="11b", dynamic_type=2, content="梦一个拉刺对邦2nd", user=User(uname="GirlsBandCry非公式")),
        ),
        ClassifiedDynamic(
            label="周边情报",
            summary="仁菜可动拼装模型正式开启预售的内部摘要",
            caption="仁菜拼装模型预售开启",
            source=TextDynamic(dynamic_id="12", dynamic_type=2, content="冲冲冲！", user=User(uname="GirlsBandCry非公式")),
        ),
        ClassifiedDynamic(
            label="其它",
            summary="孤独摇滚新春会小游戏",
            caption="",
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
    assert "> 仁菜拼装模型预售开启" in md
    assert "内部摘要不应泄露" not in md
    # 未分组条目应排在命名主题之前，避免被最后一个小标题吞并
    assert md.index("梦一个拉刺对邦2nd") < md.index("## 港刺专访系列")
    assert "孤独摇滚" not in md
    assert "审核：A2u7" in md

    html_out = renderer.render_html(
        items,
        ["港刺专访系列上线"],
        issue_title="刺刺周报—2026/12 第2期",
        reviewer="A2u7",
        show_item_summary=True,
        group_by_topic=True,
    )
    assert "仁菜拼装模型预售开启" in html_out
    assert "内部摘要不应泄露" not in html_out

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
    assert "仁菜拼装模型预售开启" in rt
    assert "内部摘要不应泄露" not in rt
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
        assert loaded.dynamics[4].excluded is True
        assert loaded.dynamics[3].caption == "仁菜拼装模型预售开启"

        res = apply_review_and_rerender(
            json_path,
            {
                "issue_title": "刺刺周报—2026/12 第3期",
                "reviewer": "PlutoQiu",
                "highlights": ["审校后的重点摘要"],
                "show_item_summary": True,
                "group_by_topic": True,
                "items": [
                    {"dynamic_id": "12", "label": "动画情报", "excluded": False, "caption": "改后附注"},
                ],
            },
            markdown_path=md_path,
            html_path=html_path,
            richtext_path=rt_path,
            copy_to_clipboard=False,
        )
        assert res["active_count"] == 4
        md_after = md_path.read_text(encoding="utf-8")
        assert "刺刺周报—2026/12 第3期" in md_after
        assert "> 改后附注" in md_after
        assert "审核：PlutoQiu" in rt_path.read_text(encoding="utf-8")


def test_self_repost_origin_not_duplicated() -> None:
    origin = TextDynamic(
        dynamic_id="orig_1",
        dynamic_type=2,
        content="阴间照片...",
        user=User(uname="GirlsBandCry非公式"),
    )
    repost = TextDynamic(
        dynamic_id="repost_1",
        dynamic_type=1,
        content="专访正文节选翻译",
        origin=origin,
        user=User(uname="GirlsBandCry非公式"),
    )
    items = [
        ClassifiedDynamic(label="刺团情报", summary="专访节选", caption="", source=repost),
        ClassifiedDynamic(label="刺团情报", summary="专访合照", caption="Natalie专访合照", source=origin),
    ]
    renderer = Renderer()
    md = renderer.render(items, show_item_summary=True)
    assert "原动态：" not in md
    assert md.count("阴间照片...") == 1
    html_out = renderer.render_html(items, show_item_summary=True)
    assert "原动态" not in html_out
    rt = renderer.render_richtext(items, show_item_summary=True)
    assert "原动态：" not in rt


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


def test_jev_hybrid_routing_and_usage_stats(monkeypatch) -> None:
    import asyncio
    from src.classifier import ClassificationResult, Classifier
    from src.config import ClassifierConfig
    from src.jev_client import JevClient, JevResult

    d_direct = PostDynamic(dynamic_id="j1", dynamic_type=8, bvid="BVj1", title="武道馆Live切片")
    d_caption = TextDynamic(dynamic_id="j2", dynamic_type=2, content="岛哥哥发话了 我要凯")
    d_lowconf = TextDynamic(dynamic_id="j3", dynamic_type=2, content="新节目 出演")
    d_imgerr = TextDynamic(dynamic_id="j4", dynamic_type=2, content="长图异常")

    jev_responses = {
        "j1": JevResult(
            label="刺团情报", label_conf=0.92, member="综合",
            excluded_prob=0.05, importance=2.1, needs_caption=False,
            input_tokens=1500, output_tokens=50, images_sent=1,
        ),
        "j2": JevResult(
            label="本周日程", label_conf=0.88, member="综合",
            excluded_prob=0.02, importance=2.9, needs_caption=True,
            input_tokens=2000, output_tokens=50, images_sent=2,
        ),
        "j3": JevResult(
            label="刺团情报", label_conf=0.45, member="综合",
            excluded_prob=0.10, importance=2.0, needs_caption=False,
            input_tokens=1800, output_tokens=50, images_sent=1,
        ),
        "j4": JevResult(
            error="HTTP 400: Invalid image dimensions.",
            input_tokens=0, output_tokens=0, images_sent=1, retries=1,
        ),
    }

    async def fake_jev_eval(self, dynamic, **_kwargs):
        return jev_responses[dynamic.dynamic_id]

    monkeypatch.setattr(JevClient, "evaluate_one", fake_jev_eval)

    cfg = ClassifierConfig(
        api_mode="gemini",
        api_key="dummy-llm",
        model="gemini-test",
        enable_batch_calibration=False,
        jev_enabled=True,
        jev_api_key="dummy-jev",
        jev_confidence_threshold=0.60,
        jev_exclude_threshold=0.80,
    )
    clf = Classifier(cfg)

    escalated_ids: list[str] = []

    async def fake_call_api(dynamic, report_date=""):
        escalated_ids.append(dynamic.dynamic_id)
        clf._record_gemini_usage(
            {
                "usageMetadata": {
                    "promptTokenCount": 3000,
                    "cachedContentTokenCount": 500,
                    "candidatesTokenCount": 120,
                    "thoughtsTokenCount": 200,
                }
            },
            images_sent=1,
        )
        return ClassificationResult(
            label="本周日程",
            reasoning="主模型兜底",
            summary="主模型总结",
            caption="全国别扭鬼集会抽选开启" if dynamic.dynamic_id == "j2" else "",
        )

    async def fake_highlights(summaries, report_date=""):
        clf._record_gemini_usage(
            {"usageMetadata": {"promptTokenCount": 800, "candidatesTokenCount": 40}},
            images_sent=0,
        )
        return ["测试重点摘要"]

    monkeypatch.setattr(clf, "_call_api", fake_call_api)
    monkeypatch.setattr(clf, "_generate_highlights", fake_highlights)

    report = asyncio.run(clf.classify([d_direct, d_caption, d_lowconf, d_imgerr], report_date="2026-12-09"))

    # j1 直接由 Jev 产出，不进主模型；j2(需附注)、j3(低置信度)、j4(原图异常) 均由主模型兜底
    assert escalated_ids == ["j2", "j3", "j4"]
    assert len(report.dynamics) == 4
    assert report.dynamics[0].label == "刺团情报"
    assert report.dynamics[0].caption == ""
    assert report.dynamics[1].caption == "全国别扭鬼集会抽选开启"

    u = report.usage
    assert u.jev_calls == 4
    assert u.jev_routed_direct == 1
    assert u.jev_escalated_llm == 3
    assert u.jev_input_tokens == 5300
    assert u.jev_retries == 1
    assert u.llm_calls == 4  # 3 escalated + 1 highlights
    assert u.llm_input_tokens == 9800
    assert u.llm_cached_tokens == 1500
    assert u.llm_output_tokens == 400
    assert u.llm_thinking_tokens == 600
    assert u.llm_images_sent == 3


def test_multi_image_limit_and_tall_image_quality():
    """默认 max_images 覆盖 B 站多图上限，且竖长烤推图保留原图不强压。"""
    from src.classifier import _build_user_content, _optimize_image_url
    from src.config import ClassifierConfig
    from src.parser import MediaItem, TextDynamic, User

    cfg = ClassifierConfig()
    assert cfg.max_images >= 18

    media = [
        MediaItem(
            url=f"https://i0.hdslb.com/bfs/new_dyn/img_{i}.png",
            width=800,
            height=2400 if i == 0 else 600,
        )
        for i in range(12)
    ]
    dyn = TextDynamic(
        dynamic_id="multi12",
        dynamic_type=2,
        timestamp=1700000000,
        content="演出返图合集",
        media=media,
        user=User(uid=1, uname="GirlsBandCry非公式"),
    )
    content = _build_user_content(dyn, max_images=cfg.max_images)
    image_parts = [p["image_url"]["url"] for p in content if p.get("type") == "image_url"]
    assert len(image_parts) == 12
    # 第 1 张为竖长图，保留原图不降采样；第 2 张为普通图，使用 @1200w.jpg
    assert image_parts[0] == "https://i0.hdslb.com/bfs/new_dyn/img_0.png"
    assert image_parts[1] == "https://i0.hdslb.com/bfs/new_dyn/img_1.png@1200w.jpg"
    assert _optimize_image_url("http://i0.hdslb.com/bfs/a.jpg", width=900, height=2200) == "https://i0.hdslb.com/bfs/a.jpg"


def test_repost_image_roles_and_origin_post_cover():
    """转发动态的图片带有编号与来源角色标注，转发视频/文章时包含原封面。"""
    from src.classifier import _build_user_content, _extract_image_refs
    from src.parser import MediaItem, PostDynamic, TextDynamic, User

    origin_text = TextDynamic(
        dynamic_id="orig_t",
        dynamic_type=2,
        timestamp=1700000000,
        content="原动态正文",
        media=[MediaItem(url="https://i0.hdslb.com/bfs/orig.jpg", width=1000, height=800)],
        user=User(uid=2, uname="官推搬运"),
    )
    repost_text = TextDynamic(
        dynamic_id="rep_t",
        dynamic_type=1,
        timestamp=1700000100,
        content="转发附言",
        media=[MediaItem(url="https://i0.hdslb.com/bfs/outer.jpg", width=1000, height=800)],
        user=User(uid=1, uname="GirlsBandCry非公式"),
        origin=origin_text,
    )
    content = _build_user_content(repost_text, max_images=20)
    text_labels = [p["text"] for p in content if p.get("type") == "text"]
    assert "[配图 1/2 · 转发者配图]" in text_labels
    assert "[配图 2/2 · 原动态配图]" in text_labels

    origin_video = PostDynamic(
        dynamic_id="orig_v",
        dynamic_type=8,
        timestamp=1700000000,
        bvid="BV1xx411c7mD",
        title="新曲MV",
        cover_url="https://i0.hdslb.com/bfs/cover.jpg",
        user=User(uid=3, uname="官方账号"),
    )
    repost_video = TextDynamic(
        dynamic_id="rep_v",
        dynamic_type=1,
        timestamp=1700000200,
        content="快看",
        user=User(uid=1, uname="GirlsBandCry非公式"),
        origin=origin_video,
    )
    refs = _extract_image_refs(repost_video, max_images=20)
    assert len(refs) == 1
    assert refs[0].role == "原动态封面"
    assert refs[0].url == "https://i0.hdslb.com/bfs/cover.jpg"


def test_jev_bypasses_multi_image_and_short_text_multi_image():
    """超过 3 图或短正文+多图的动态应跳过 Jev，直接交主模型处理。"""
    from src.classifier import _extract_image_refs, _should_bypass_jev_for_images
    from src.parser import MediaItem, TextDynamic, User

    imgs_4 = [MediaItem(url=f"https://i0.hdslb.com/bfs/{i}.jpg", width=800, height=800) for i in range(4)]
    dyn_4 = TextDynamic(
        dynamic_id="d4",
        dynamic_type=2,
        timestamp=1700000000,
        content="这是一段很长的正文描述，用来说明本次演出的详细情报与安排内容",
        media=imgs_4,
        user=User(uid=1, uname="GirlsBandCry非公式"),
    )
    assert _should_bypass_jev_for_images(dyn_4, _extract_image_refs(dyn_4, 20)) is True

    imgs_2 = [MediaItem(url=f"https://i0.hdslb.com/bfs/{i}.jpg", width=800, height=800) for i in range(2)]
    dyn_short_2 = TextDynamic(
        dynamic_id="d2_short",
        dynamic_type=2,
        timestamp=1700000000,
        content="烤推合集",
        media=imgs_2,
        user=User(uid=1, uname="GirlsBandCry非公式"),
    )
    assert _should_bypass_jev_for_images(dyn_short_2, _extract_image_refs(dyn_short_2, 20)) is True

    dyn_long_2 = TextDynamic(
        dynamic_id="d2_long",
        dynamic_type=2,
        timestamp=1700000000,
        content="理名ins动态：广岛CONTI-NEW FES 2026收官演出非常感谢大家的支持，明年也会继续努力的！！",
        media=imgs_2,
        user=User(uid=1, uname="GirlsBandCry非公式"),
    )
    assert _should_bypass_jev_for_images(dyn_long_2, _extract_image_refs(dyn_long_2, 20)) is False



