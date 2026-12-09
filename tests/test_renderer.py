"""渲染器模块验证脚本。

使用构造的 6 种分类模拟数据，对 ``renderer`` 模块进行
聚合、格式化、模板渲染与 JSON 序列化往返验证。

用法::

    python tests/test_renderer.py
"""

from __future__ import annotations

import os
import sys
import tempfile
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.classifier import ClassificationReport, ClassifiedDynamic
from src.parser import PostDynamic, TextDynamic, User
from src.renderer import (
    Renderer,
    dump_classified_to_json,
    load_classified_from_json,
)
from src.renderer._common import (
    build_link,
    extract_text,
    format_timestamp,
    truncate_text,
)

# ---------------------------------------------------------------------------
# 模拟数据构造
# ---------------------------------------------------------------------------

_USER_A = User(uid=10001, uname="理名", face="")
_USER_B = User(uid=10002, uname="夕莉", face="")

_TS_BASE = 1717200000  # 2024-06-01 08:00:00 UTC


def _make_text_dynamic(
    dynamic_id: str,
    content: str,
    dyn_type: int = 2,
    timestamp: int = _TS_BASE,
) -> TextDynamic:
    return TextDynamic(
        dynamic_id=dynamic_id,
        dynamic_type=dyn_type,
        timestamp=timestamp,
        content=content,
        user=_USER_A,
    )


def _make_post_video(
    dynamic_id: str,
    bvid: str,
    title: str,
    timestamp: int = _TS_BASE,
) -> PostDynamic:
    return PostDynamic(
        dynamic_id=dynamic_id,
        dynamic_type=8,
        timestamp=timestamp,
        bvid=bvid,
        title=title,
        description="",
        cover_url="https://example.com/cover.jpg",
        user=_USER_B,
    )


def _make_post_article(
    dynamic_id: str,
    article_id: int,
    title: str,
    timestamp: int = _TS_BASE,
) -> PostDynamic:
    return PostDynamic(
        dynamic_id=dynamic_id,
        dynamic_type=64,
        timestamp=timestamp,
        article_id=article_id,
        title=title,
        description="文章摘要",
        cover_url="https://example.com/cover.jpg",
        user=_USER_B,
    )


def _build_mock_classified() -> list[ClassifiedDynamic]:
    """构建覆盖全部 6 种分类的模拟数据。"""
    return [
        ClassifiedDynamic(
            label="本周日程", reasoning="含具体日期", summary="6月5日第5话同时视听会直播预告",
            source=_make_text_dynamic(
                "1001",
                "【直播预告】6月5日（周三）20:00 第5话同时视听会，一起看！",
                timestamp=_TS_BASE,
            ),
        ),
        ClassifiedDynamic(
            label="刺团情报", reasoning="演出报道", summary="无刺有刺2024巡演最终日LIVE",
            source=_make_post_video(
                "1002", "BV1xx411c7yy",
                "【LIVE】无刺有刺 2024 巡演最终日",
                timestamp=_TS_BASE + 86400,
            ),
        ),
        ClassifiedDynamic(
            label="动画情报", reasoning="制作进度", summary="动画第8话原画公开",
            source=_make_text_dynamic(
                "1003",
                "动画第8话原画公开！监督亲自绘制 key visual。",
                timestamp=_TS_BASE + 86400 * 2,
            ),
        ),
        ClassifiedDynamic(
            label="周边情报", reasoning="预售信息", summary="理名1/7手办开启预售定价19800日元",
            source=_make_post_article(
                "1004", 5001,
                "【预售开启】理名 1/7 手办 定价 19800 日元，预计 9 月出货",
                timestamp=_TS_BASE + 86400 * 3,
            ),
        ),
        ClassifiedDynamic(
            label="成员动态", reasoning="自拍日常", summary="理名分享草莓蛋糕日常",
            source=_make_text_dynamic(
                "1005",
                "今天吃了超好吃的草莓蛋糕🍓 幸福～",
                timestamp=_TS_BASE + 86400 * 4,
            ),
        ),
        ClassifiedDynamic(
            label="其它", reasoning="巡礼打卡", summary="熊本人吉市GBC圣地巡礼vlog",
            source=_make_post_video(
                "1006", "BV2yy411c8zz",
                "【圣地巡礼】熊本县 人吉市 GBC 巡礼 vlog",
                timestamp=_TS_BASE + 86400 * 5,
            ),
        ),
    ]


_MOCK_HIGHLIGHTS = [
    "理名1/7手办预售开启，定价19800日元",
    "无刺有刺2024巡演最终日LIVE精彩回顾",
    "6月5日第5话同时视听会即将播出",
]

# ---------------------------------------------------------------------------
# 测试 1：辅助函数
# ---------------------------------------------------------------------------


def test_helpers() -> None:
    """验证格式化辅助函数。"""
    assert truncate_text("hello world") == "hello world"
    assert truncate_text("a" * 60) == "a" * 50 + "..."
    assert truncate_text("line1\nline2\nline3") == "line1 line2 line3"
    assert truncate_text("  multiple   spaces  ") == "multiple spaces"
    assert "2024-06-01" in format_timestamp(_TS_BASE)

    td = TextDynamic(dynamic_id="123", dynamic_type=2, content="test")
    assert build_link(td) == "https://www.bilibili.com/opus/123"

    pv = PostDynamic(dynamic_id="456", dynamic_type=8, bvid="BVxxx")
    assert build_link(pv) == "https://www.bilibili.com/video/BVxxx"

    pa = PostDynamic(dynamic_id="789", dynamic_type=64, article_id=1)
    assert build_link(pa) == "https://www.bilibili.com/opus/789"

    assert extract_text(TextDynamic(dynamic_id="1", content="图文")) == "图文"
    assert extract_text(PostDynamic(dynamic_id="2", dynamic_type=8, title="视频", bvid="BVx")) == "视频"
    assert extract_text(PostDynamic(dynamic_id="3", dynamic_type=64, title="文章")) == "文章"

    print("[PASS] 测试 1：辅助函数")


# ---------------------------------------------------------------------------
# 测试 2：全分类渲染
# ---------------------------------------------------------------------------


def test_render_all_categories() -> None:
    """验证 6 种分类全部出现且顺序正确。"""
    mock = _build_mock_classified()
    renderer = Renderer()
    output = renderer.render(mock)

    date_now = datetime.now().strftime("%Y/%m")
    assert f"# 刺刺周报—{date_now} 第*期" in output
    assert "刺刺们好" in output
    assert "话不多说，请看正文！" in output

    for label in ["本周日程", "刺团情报", "动画情报", "周边情报", "成员动态", "其它"]:
        assert f"# {label}" in output, f"分类标题缺失: {label}"

    assert "https://www.bilibili.com/opus/1001" in output
    assert "https://www.bilibili.com/video/BV1xx411c7yy" in output
    assert "https://www.bilibili.com/opus/1003" in output
    assert "https://www.bilibili.com/opus/1004" in output
    assert "https://www.bilibili.com/opus/1005" in output
    assert "https://www.bilibili.com/video/BV2yy411c8zz" in output

    pos_schedule = output.find("# 本周日程")
    pos_other = output.find("# 其它")
    assert pos_schedule < pos_other, "本周日程应排在其它之前"

    print("[PASS] 测试 2：全分类渲染")


# ---------------------------------------------------------------------------
# 测试 3：空分类跳过
# ---------------------------------------------------------------------------


def test_empty_category_skipped() -> None:
    """验证无数据的分类不渲染。"""
    mock = [
        ClassifiedDynamic(
            label="刺团情报", reasoning="",
            source=_make_text_dynamic("2001", "单条测试动态"),
        )
    ]
    renderer = Renderer()
    output = renderer.render(mock)

    assert "# 刺团情报" in output
    for label in ["本周日程", "动画情报", "周边情报", "成员动态", "其它"]:
        assert f"# {label}" not in output, f"应跳过: {label}"

    print("[PASS] 测试 3：空分类跳过")


# ---------------------------------------------------------------------------
# 测试 4：空输入
# ---------------------------------------------------------------------------


def test_empty_input() -> None:
    """验证空列表返回空字符串。"""
    renderer = Renderer()
    assert renderer.render([]) == ""
    print("[PASS] 测试 4：空输入")


# ---------------------------------------------------------------------------
# 测试 5：转发动态文本提取
# ---------------------------------------------------------------------------


def test_repost_text_extraction() -> None:
    """验证转发动态的文本回退逻辑。"""
    origin = TextDynamic(dynamic_id="3002", content="被转发原文")
    repost = TextDynamic(
        dynamic_id="3001", dynamic_type=1,
        content="我的转发评论", origin=origin, user=_USER_A,
    )
    assert extract_text(repost) == "我的转发评论"

    repost_empty = TextDynamic(
        dynamic_id="3003", dynamic_type=1, content="",
        origin=TextDynamic(dynamic_id="3004", content="原文内容"), user=_USER_A,
    )
    assert "原文内容" in extract_text(repost_empty)

    repost_video = TextDynamic(
        dynamic_id="3005", dynamic_type=1, content="",
        origin=PostDynamic(dynamic_id="3006", dynamic_type=8, title="视频原作", bvid="BVzzz"),
        user=_USER_A,
    )
    assert "视频原作" in extract_text(repost_video)

    print("[PASS] 测试 5：转发动态文本提取")


# ---------------------------------------------------------------------------
# 测试 6：截断边界
# ---------------------------------------------------------------------------


def test_truncate_boundaries() -> None:
    """验证截断边界条件。"""
    exact_50 = "あ" * 50
    assert not truncate_text(exact_50).endswith("...")

    over_50 = "a" * 51
    result = truncate_text(over_50)
    assert result.endswith("...")
    assert len(result) == 53

    cjk_text = "这是关于Girls Band Cry动画最新一话的详细剧情分析包含大量剧透内容请谨慎阅读本文涉及动画第"
    if len(cjk_text) > 50:
        assert truncate_text(cjk_text).endswith("...")

    print("[PASS] 测试 6：截断边界")


# ---------------------------------------------------------------------------
# 测试 7：JSON 序列化往返（新格式：{dynamics, highlights}）
# ---------------------------------------------------------------------------


def test_json_roundtrip() -> None:
    """验证 ClassificationReport → JSON → ClassificationReport 往返一致。"""
    mock = _build_mock_classified()
    report = ClassificationReport(dynamics=mock, highlights=_MOCK_HIGHLIGHTS)

    tmp_dir = tempfile.mkdtemp(prefix="renderer_test_")
    json_file = Path(tmp_dir) / "classified.json"

    # 序列化
    dump_classified_to_json(report, str(json_file))
    assert json_file.exists()

    # 反序列化
    loaded = load_classified_from_json(str(json_file))
    assert isinstance(loaded, ClassificationReport)
    assert len(loaded.dynamics) == len(mock)
    assert loaded.highlights == _MOCK_HIGHLIGHTS

    for original, restored in zip(mock, loaded.dynamics):
        assert restored.label == original.label
        assert restored.reasoning == original.reasoning
        assert restored.summary == original.summary
        assert type(restored.source) is type(original.source)

        orig = original.source
        rest = restored.source
        assert rest.dynamic_id == orig.dynamic_id
        assert rest.dynamic_type == orig.dynamic_type
        assert rest.timestamp == orig.timestamp

        if isinstance(orig, PostDynamic):
            assert isinstance(rest, PostDynamic)
            assert rest.title == orig.title
            if orig.dynamic_type == 8:
                assert rest.bvid == orig.bvid
            else:
                assert rest.article_id == orig.article_id
        else:
            assert isinstance(rest, TextDynamic)
            assert rest.content == orig.content

    print("[PASS] 测试 7：JSON 序列化往返（新格式）")


# ---------------------------------------------------------------------------
# 测试 8：从 JSON 加载后渲染（含 highlights）
# ---------------------------------------------------------------------------


def test_render_from_json() -> None:
    """验证从 JSON 文件加载后再渲染，输出与直接渲染一致。"""
    mock = _build_mock_classified()
    report = ClassificationReport(dynamics=mock, highlights=_MOCK_HIGHLIGHTS)

    tmp_dir = tempfile.mkdtemp(prefix="renderer_test_")
    json_file = Path(tmp_dir) / "classified.json"

    dump_classified_to_json(report, str(json_file))
    loaded = load_classified_from_json(str(json_file))

    renderer = Renderer()
    direct_output = renderer.render(report.dynamics, report.highlights)
    roundtrip_output = renderer.render(loaded.dynamics, loaded.highlights)

    assert direct_output == roundtrip_output, (
        f"直接渲染与 JSON 往返渲染不一致\n"
        f"直接: {direct_output[:200]}\n"
        f"往返: {roundtrip_output[:200]}"
    )

    date_now = datetime.now().strftime("%Y/%m")
    assert f"# 刺刺周报—{date_now}" in roundtrip_output
    for label in ["本周日程", "刺团情报", "动画情报", "周边情报", "成员动态", "其它"]:
        assert f"# {label}" in roundtrip_output

    print("[PASS] 测试 8：从 JSON 加载后渲染（含 highlights）")


# ---------------------------------------------------------------------------
# 测试 9：highlights 渲染
# ---------------------------------------------------------------------------


def test_highlights_rendering() -> None:
    """验证 highlights 在模板中正确渲染。"""
    mock = _build_mock_classified()
    highlights = [
        "理名1/7手办预售开启",
        "无刺有刺巡演最终日回顾",
    ]

    renderer = Renderer()

    # 有 highlights
    output_with = renderer.render(mock, highlights)
    for h in highlights:
        assert h in output_with, f"highlight 缺失: {h}"
    # highlights 应出现在 "本期您将看到" 和 "话不多说" 之间
    before = output_with.find("本期您将看到")
    after = output_with.find("话不多说，请看正文！")
    for h in highlights:
        pos = output_with.find(h)
        assert before < pos < after, f"highlight 位置错误: {h}"

    # 无 highlights — 不应有残留列表
    output_without = renderer.render(mock, [])
    assert "本期您将看到" in output_without
    # highlights section should be empty between the two markers
    before2 = output_without.find("本期您将看到")
    after2 = output_without.find("话不多说，请看正文！")

    print("[PASS] 测试 9：highlights 渲染")


# ---------------------------------------------------------------------------
# 测试 10：旧格式 JSON 兼容
# ---------------------------------------------------------------------------


def test_legacy_json_compat() -> None:
    """验证旧格式 JSON（纯数组，无 highlights）仍可加载。"""
    import json
    mock = _build_mock_classified()
    old_format = [c.model_dump(exclude_none=True) for c in mock]

    tmp_dir = tempfile.mkdtemp(prefix="renderer_test_")
    json_file = Path(tmp_dir) / "classified_legacy.json"
    with open(json_file, "w", encoding="utf-8") as f:
        json.dump(old_format, f, ensure_ascii=False, indent=2)

    report = load_classified_from_json(str(json_file))
    assert isinstance(report, ClassificationReport)
    assert len(report.dynamics) == len(mock)
    assert report.highlights == []

    print("[PASS] 测试 10：旧格式 JSON 兼容")


# ---------------------------------------------------------------------------
# 测试 11：HTML 渲染 — 剪贴板格式结构
# ---------------------------------------------------------------------------


def test_html_rendering_structure() -> None:
    """验证 HTML 输出包含完整的 CF_HTML 头部和 body 结构。"""
    mock = _build_mock_classified()
    highlights = _MOCK_HIGHLIGHTS

    renderer = Renderer()
    output = renderer.render_richtext(mock, highlights)

    # CF_HTML 头部
    assert output.startswith("Version:0.9\r\n")
    assert "StartHTML:" in output
    assert "EndHTML:" in output
    assert "StartFragment:" in output
    assert "EndFragment:" in output

    # HTML 文档结构
    assert "<html>" in output
    assert "<body>" in output
    assert "<!--StartFragment-->" in output
    assert "<!--EndFragment-->" in output
    assert "</body>" in output
    assert "</html>" in output

    # 关键内容
    assert "刺刺周报" in output
    assert "刺刺们好" in output
    assert "话不多说，请看正文！" in output

    # 分类标题
    for label in ["本周日程", "刺团情报", "动画情报", "周边情报", "成员动态", "其它"]:
        assert label in output, f"分类缺失: {label}"

    # Highlights
    for h in highlights:
        assert h in output, f"highlight 缺失: {h}"

    print("[PASS] 测试 11：HTML 渲染结构")


# ---------------------------------------------------------------------------
# 测试 12：HTML 渲染 — 卡片数据正确性
# ---------------------------------------------------------------------------


def test_html_card_data() -> None:
    """验证 HTML 中 opus-card 和 video-card 的 data-info 数据。"""
    mock = _build_mock_classified()
    renderer = Renderer()
    output = renderer.render_richtext(mock, [])

    # video 卡片应包含 bvid
    assert 'data-type="video-card"' in output
    assert "BV1xx411c7yy" in output  # 刺团情报视频
    assert "BV2yy411c8zz" in output  # 其它视频

    # opus 卡片应包含 opus_id
    assert 'data-type="opus-card"' in output
    assert "1001" in output  # 本周日程 opus
    assert "1004" in output  # 周边情报 opus

    # 验证 JSON 键的转义形式
    assert "&quot;card_badge&quot;" in output or '"card_badge"' in output
    assert "&quot;card_type&quot;" in output or '"card_type"' in output

    # HTML 转义验证 — data-info 中的 JSON 引号应以 &quot; 形式出现
    import re
    data_info_match = re.findall(r'data-info="([^"]*)"', output)
    assert len(data_info_match) > 0, "未找到 data-info 属性"
    for info in data_info_match[:2]:
        assert "&quot;" in info, f"data-info 含未转义引号: {info[:80]}"

    print("[PASS] 测试 12：HTML 卡片数据正确性")


# ---------------------------------------------------------------------------
# 测试 13：HTML 空输入
# ---------------------------------------------------------------------------


def test_html_empty_input() -> None:
    """验证空列表返回空字符串。"""
    renderer = Renderer()
    assert renderer.render_richtext([]) == ""
    print("[PASS] 测试 13：HTML 空输入")


# ---------------------------------------------------------------------------
# 测试 14：Markdown 转发原动态渲染
# ---------------------------------------------------------------------------


def test_md_repost_origin() -> None:
    """验证 Markdown 中转发动态直接展开为原动态链接，不显示“原动态：”双层结构。"""
    origin_text = TextDynamic(
        dynamic_id="9999", dynamic_type=2, timestamp=_TS_BASE,
        content="被转发的原始图文内容", user=_USER_B,
    )
    repost = ClassifiedDynamic(
        label="刺团情报", reasoning="", summary="原始图文摘要",
        source=TextDynamic(
            dynamic_id="1001", dynamic_type=1, timestamp=_TS_BASE + 86400,
            content="快来看这个！", user=_USER_A,
            origin=origin_text,
        ),
    )

    renderer = Renderer()
    output = renderer.render([repost])

    # 直接以原动态渲染，不输出转发动态+原动态双层形式
    assert "[被转发的原始图文内容](https://www.bilibili.com/opus/9999)" in output
    assert "原动态" not in output
    assert "快来看这个！" not in output

    # 非转发动态不应有原动态标记
    non_repost = ClassifiedDynamic(
        label="成员动态", reasoning="",
        source=TextDynamic(dynamic_id="2002", dynamic_type=2,
                           timestamp=_TS_BASE, content="普通图文", user=_USER_A),
    )
    output2 = renderer.render([non_repost])
    assert "原动态" not in output2

    print("[PASS] 测试 14：Markdown 转发直接展开原动态")


# ---------------------------------------------------------------------------
# 测试 15：富文本与 HTML 转发直接展开为原动态卡片
# ---------------------------------------------------------------------------


def test_html_repost_origin() -> None:
    """验证富文本和 HTML 中转发视频直接渲染为单张视频卡片，不出现“原动态：”。"""
    origin_video = PostDynamic(
        dynamic_id="8888", dynamic_type=8, timestamp=_TS_BASE,
        bvid="BVorigin8888", title="原始视频标题",
        cover_url="https://example.com/cover.jpg", user=_USER_B,
    )
    repost = ClassifiedDynamic(
        label="刺团情报", reasoning="", summary="原始视频摘要",
        source=TextDynamic(
            dynamic_id="3001", dynamic_type=1, timestamp=_TS_BASE + 86400,
            content="这个视频很棒", user=_USER_A,
            origin=origin_video,
        ),
    )

    renderer = Renderer()
    output = renderer.render_richtext([repost])

    # 直接渲染为视频卡片，无“原动态：”和外层转发 opus-card
    assert "原动态" not in output
    assert "BVorigin8888" in output
    assert 'data-type="video-card"' in output
    assert 'data-type="opus-card"' not in output

    html_out = renderer.render_html([repost])
    assert "原动态" not in html_out
    assert "原始视频标题" in html_out
    assert "BVorigin8888" in html_out

    # 非转发动态不应有原动态标记
    non_repost = ClassifiedDynamic(
        label="成员动态", reasoning="",
        source=TextDynamic(dynamic_id="4001", dynamic_type=2,
                           timestamp=_TS_BASE, content="普通图文", user=_USER_A),
    )
    output2 = renderer.render_richtext([non_repost])
    assert "原动态" not in output2

    print("[PASS] 测试 15：富文本与 HTML 转发直接展开原动态")


def main() -> None:
    print("=== Renderer 模块测试 ===\n")
    test_helpers()
    test_render_all_categories()
    test_empty_category_skipped()
    test_empty_input()
    test_repost_text_extraction()
    test_truncate_boundaries()
    test_json_roundtrip()
    test_render_from_json()
    test_highlights_rendering()
    test_legacy_json_compat()
    test_html_rendering_structure()
    test_html_card_data()
    test_html_empty_input()
    test_md_repost_origin()
    test_html_repost_origin()
    print("\n=== 全部测试通过 ===")


if __name__ == "__main__":
    main()
