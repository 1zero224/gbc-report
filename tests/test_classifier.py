"""分类器模块验证脚本。

使用 ``example/space_history_api_resp/`` 中的示例 JSON 数据，
对 ``classifier`` 模块进行端到端分类测试。

用法::

    set LLM_API_KEY=<your_key>
    python tests/test_classifier.py

若未配置 API Key，脚本仍会验证模块导入、内容序列化与 Prompt 构建。
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.classifier import (
    ClassificationLabel,
    ClassificationReport,
    ClassificationResult,
    ClassifiedDynamic,
    Classifier,
    GeminiAPIError,
    _build_user_content,
    _dynamic_to_text,
    _is_aistudio_base,
    _normalize_api_mode,
    _normalize_gemini_base,
    _parse_gemini_response,
    _should_inline_gemini_instructions,
    _parse_highlights,
    _SYSTEM_PROMPT,
)
from src.config import ClassifierConfig
from src.parser import (
    ParsedDynamic,
    PostDynamic,
    TextDynamic,
    parse_item,
    parse_response,
)


# ---------------------------------------------------------------------------
# 测试 1：模块导入与模型校验
# ---------------------------------------------------------------------------


def test_imports() -> None:
    """验证所有核心符号可导入。"""
    assert Classifier is not None
    assert ClassifiedDynamic is not None
    assert ClassificationReport is not None
    assert ClassificationResult is not None
    assert _dynamic_to_text is not None
    assert _build_user_content is not None
    assert _SYSTEM_PROMPT
    # 验证 ClassifiedDynamic 新增 summary 字段
    from src.parser import User
    td = TextDynamic(dynamic_id="1", content="test", user=User())
    cd = ClassifiedDynamic(label="刺团情报", reasoning="r", summary="s", source=td)
    assert cd.summary == "s"
    assert cd.model_dump()["summary"] == "s"
    print("[PASS] 测试 1：模块导入与模型校验")


# ---------------------------------------------------------------------------
# 测试 2：System Prompt 完整性
# ---------------------------------------------------------------------------


def test_system_prompt() -> None:
    """验证 System Prompt 包含所有必要元素（含 summary 输出）。"""
    required = [
        "本周日程", "刺团情报", "动画情报", "周边情报", "成员动态", "其它",
        "判断顺序", "仅限",
        '{"label":', '"reasoning":', '"summary":',
    ]
    for keyword in required:
        assert keyword in _SYSTEM_PROMPT, f"System Prompt 缺少关键词: {keyword}"
    print("[PASS] 测试 2：System Prompt 完整性")


# ---------------------------------------------------------------------------
# 测试 3：内容序列化
# ---------------------------------------------------------------------------


def test_content_serialization(items: list) -> None:
    """验证动态 → 文本 + 图片 URL 的序列化管线。"""
    for item in items[:5]:
        parsed = parse_item(item)
        text = _dynamic_to_text(parsed)
        assert text, f"序列化文本为空: id={parsed.dynamic_id}"
        assert len(text) > 10, f"序列化文本过短: {text[:50]}"

        user_content = _build_user_content(parsed, max_images=9)
        assert isinstance(user_content, list)
        assert any(block["type"] == "text" for block in user_content)
        text_block = next(b for b in user_content if b["type"] == "text")
        assert text_block["text"] == text
    print("[PASS] 测试 3：内容序列化")


# ---------------------------------------------------------------------------
# 测试 4：LLM 分类（须配置 API Key）
# ---------------------------------------------------------------------------


async def test_classification_async(items: list) -> None:
    """端到端分类验证（需 LLM_API_KEY 环境变量）。"""
    api_key = os.getenv("LLM_API_KEY", "")
    if not api_key:
        print("[SKIP] 测试 4：未配置 LLM_API_KEY，跳过 LLM 分类")
        return

    config = ClassifierConfig(
        api_key=api_key,
        max_concurrency=5,
        max_retries=2,
    )

    classifier = Classifier(config)
    dynamics: list[ParsedDynamic] = [parse_item(c) for c in items[:10]]

    report = await classifier.classify(dynamics)
    assert isinstance(report, ClassificationReport)
    assert len(report.dynamics) > 0, "分类结果为空"

    for r in report.dynamics:
        assert r.label in {
            "本周日程", "刺团情报", "动画情报", "周边情报", "成员动态", "其它",
        }, f"无效标签: {r.label}"
        print(f"  [{r.label}] id={r.source.dynamic_id} "
              f"reasoning={r.reasoning[:30]} summary={r.summary[:30]}")

    if report.highlights:
        print(f"  highlights ({len(report.highlights)}):")
        for h in report.highlights:
            print(f"    - {h}")

    print(f"[PASS] 测试 4：LLM 分类 "
          f"成功 {len(report.dynamics)}/{len(dynamics)} 条, "
          f"highlights {len(report.highlights)} 条")


# ---------------------------------------------------------------------------
# 测试 5：配置构建
# ---------------------------------------------------------------------------


def test_config() -> None:
    """验证配置默认值与工厂方法。"""
    cfg = ClassifierConfig.from_yaml("config.yaml")
    assert cfg.max_concurrency == 5
    assert cfg.max_retries == 3
    assert cfg.model == "mimo-v2.5"
    assert cfg.max_completion_tokens == 32768
    assert cfg.api_mode in {"oai", "gemini"}
    print("[PASS] 测试 5：配置构建")


# ---------------------------------------------------------------------------
# 测试 6：_parse_highlights 单元测试
# ---------------------------------------------------------------------------


def test_parse_highlights() -> None:
    """验证 highlights 响应解析的容错性。"""
    # 正常 JSON 数组
    assert _parse_highlights('["摘要一", "摘要二"]') == ["摘要一", "摘要二"]

    # 代码块包裹
    assert _parse_highlights('```json\n["A", "B"]\n```') == ["A", "B"]

    # 无数组
    assert _parse_highlights("no array here") == []

    # 超 5 条截断
    result = _parse_highlights(json.dumps([f"item{i}" for i in range(10)]))
    assert len(result) == 5

    print("[PASS] 测试 6：_parse_highlights 单元测试")


# ---------------------------------------------------------------------------
# 测试 7：Gemini 原生模式辅助函数
# ---------------------------------------------------------------------------


def test_gemini_support() -> None:
    """验证 api_mode 归一化、base 处理与 Gemini 响应解析。"""
    assert _normalize_api_mode("gemini") == "gemini"
    assert _normalize_api_mode("gemini-proxy") == "gemini"
    assert _normalize_api_mode("google") == "gemini"
    assert _normalize_api_mode("") == "oai"
    assert _normalize_api_mode("openai") == "oai"
    assert _normalize_api_mode("unknown-mode") == "oai"

    assert _is_aistudio_base("https://generativelanguage.googleapis.com")
    assert not _is_aistudio_base("https://proxy.example.com")
    assert (
        _normalize_gemini_base("https://generativelanguage.googleapis.com/v1beta")
        == "https://generativelanguage.googleapis.com"
    )
    assert (
        _normalize_gemini_base("https://proxy.example.com/v1beta/openai")
        == "https://proxy.example.com"
    )

    assert not _should_inline_gemini_instructions("https://generativelanguage.googleapis.com")
    assert not _should_inline_gemini_instructions("http://127.0.0.1:8080")
    assert _should_inline_gemini_instructions("https://proxy.example.com")

    raw = '{"label": "其它", "reasoning": "r", "summary": "s", "member": ""}'
    assert _parse_gemini_response({
        "candidates": [{
            "content": {"parts": [{"text": raw}]},
            "finishReason": "STOP",
        }],
    }) == raw

    # 跳过 thought 片段
    assert _parse_gemini_response({
        "candidates": [{
            "content": {"parts": [
                {"text": "thinking...", "thought": True},
                {"text": raw},
            ]},
            "finishReason": "STOP",
        }],
    }) == raw

    # 安全拦截 / 截断
    assert _parse_gemini_response({"promptFeedback": {"blockReason": "SAFETY"}}) == ""
    assert _parse_gemini_response({
        "candidates": [{"content": {"parts": [{"text": raw}]}, "finishReason": "MAX_TOKENS"}],
    }) == ""

    # OpenAI 兼容兜底
    assert _parse_gemini_response({
        "choices": [{"message": {"content": raw}}],
    }) == raw

    # 错误响应抛出 GeminiAPIError
    try:
        _parse_gemini_response({"error": {"message": "bad key", "code": 400}})
    except GeminiAPIError as exc:
        assert "bad key" in str(exc)
    else:
        raise AssertionError("错误响应应抛出 GeminiAPIError")

    # generationConfig 构造
    cfg = ClassifierConfig(
        api_mode="gemini",
        api_key="dummy",
        model="gemini-2.0-flash",
        gemini_thinking_level="high",
    )
    gen_config = Classifier(cfg)._build_gemini_generation_config()
    assert "maxOutputTokens" not in gen_config
    assert gen_config["thinkingConfig"] == {"thinkingLevel": "HIGH"}

    no_thinking = Classifier(ClassifierConfig(api_mode="gemini", api_key="dummy"))
    assert no_thinking._build_gemini_generation_config() == {}

    print("[PASS] 测试 7：Gemini 原生模式辅助函数")


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------


def main() -> None:
    samples: list = []
    for name in ["1.json", "2.json"]:
        path = Path(__file__).parent.parent / "example" / "dynamic_api_resp" / name
        with open(path, "r", encoding="utf-8") as f:
            resp = parse_response(json.load(f))
            samples.extend(resp.data.items)

    samples = samples[:3]

    print(f"已加载 {len(samples)} 条示例动态\n")

    test_imports()
    test_system_prompt()
    test_config()
    test_content_serialization(samples)
    test_parse_highlights()
    test_gemini_support()
    asyncio.run(test_classification_async(samples))


if __name__ == "__main__":
    main()
