# 刺刺周报 — GBC Bilibili 动态周报生成工具

自动采集 B 站指定用户的动态，通过多模态大模型分类整理，生成结构化周报，支持 Markdown / HTML / 剪贴板富文本三种输出格式。

## 工作流程

```
Scraper（采集） → Classifier（分类） → Renderer（渲染）
```

1. **Scraper** — 通过 patchright（Playwright 分支）模拟浏览器访问 B 站动态页，拦截 API 响应获取动态数据
2. **Classifier** — 调用多模态 LLM（mimo-v2.5），对每条动态进行六分类标注 + 内容总结，并识别具体成员
3. **Renderer** — 生成 Markdown 周报、独立 HTML 页面、B 站专栏兼容的剪贴板富文本

## 快速开始

### 安装

```bash
pip install -r requirements.txt
```

### 配置

编辑 `config.yaml`，填写以下信息：

```yaml
scraper:
  host_uid: '524439141'          # 目标 B 站用户 UID
  # cookie 可选，不填则自动从 Chrome 获取

classifier:
  api_mode: oai                    # oai=OpenAI 兼容接口；gemini=Gemini 原生 generateContent
  api_base_url: https://token-plan-cn.xiaomimimo.com/v1
  api_key: your_api_key_here      # LLM API 密钥
  model: mimo-v2.5                # 模型名称
```

使用 Gemini 原生接口时：

```yaml
classifier:
  api_mode: gemini
  api_base_url: https://generativelanguage.googleapis.com  # 官方地址；中转站填其根地址
  api_key: your_gemini_api_key
  model: gemini-2.0-flash
  # gemini_thinking_level: high   # 可选：minimal/low/medium/high/xhigh
```

- 官方地址自动使用 `x-goog-api-key`，中转站使用 `Authorization: Bearer`
- 图片会下载并转为 `inline_data` 内联上传（单张上限 10 MB）
- 中转站拒绝 `thinkingConfig` 时自动去掉该字段重试一次

### 运行

```bash
python -m src.main --uid 524439141
```

参数：

| 参数 | 说明 |
|------|------|
| `--uid` | B 站用户 UID（必填） |
| `--days` | 回溯天数，默认 7 |
| `--api-key` | LLM API 密钥（也可设环境变量 `LLM_API_KEY`） |
| `--model` | 模型名，默认 `mimo-v2.5` |
| `--api-mode` | API 模式：`oai`（默认）或 `gemini` |
| `--cookie` | B 站 Cookie，不填则自动从 Chrome 获取 |
| `-v` | 开启 DEBUG 日志 |
| `--no-clipboard` | 跳过剪贴板写入 |

也可通过环境变量配置：

```bash
set LLM_API_KEY=your_key_here
set BILI_UID=524439141
python -m src.main
```

### 仅重新渲染（跳过采集和分类）

```bash
python -m src.renderer reports/20260603/classified_report.json
python -m src.renderer reports/20260603/classified_report.json --richtext
python -m src.renderer reports/20260603/classified_report.json --html
```

## 输出文件

运行后在 `reports/{YYYYMMDD}/` 目录生成：

| 文件 | 格式 | 用途 |
|------|------|------|
| `classified_report.json` | JSON | 原始分类结果，包含每条的标签、成员、summary |
| `gbc_report_{date}.md` | Markdown | 可在任何 Markdown 编辑器中查看 |
| `gbc_report_{date}.html` | HTML | 自包含页面，浏览器直接打开 |
| `gbc_report_{date}.richtext` | CF_HTML | B 站专栏剪贴板格式，配合脚本导入 |

程序运行完毕后会自动将富文本写入剪贴板，直接去 B 站专栏编辑器 Ctrl+V 即可。

若需从保存的 `.richtext` 文件重新写入剪贴板：

```bash
python scripts/paste_richtext.py reports/20260603/gbc_report_20260603.richtext
```

## 分类体系

| 分类 | 说明 |
|------|------|
| 本周日程 | 活动预告、直播时间、节目播出通知等有时效性的日程内容 |
| 刺团情报 | 无刺有刺乐队的音乐活动、新曲/MV 发布、演出报道、幕后花絮 |
| 动画情报 | 动画制作进度、播出信息、漫画连载、设定资料、圣地巡礼 |
| 周边情报 | 商品、BD、特典、预售、发售、购买方式、价格、缺补货信息，以及 Wendy's 等官方品牌联动 |
| 成员动态 | 成员个人日常，按成员分组：综合 / 理名 / 夕莉 / 朱李 / 美怜 / 凪都 |
| 其它 | 以上均不匹配 |

## 项目结构

```
gbc-report/
├── config.yaml                 # 运行配置
├── requirements.txt            # Python 依赖
├── src/
│   ├── main.py                 # 主入口（CLI + 全流程编排）
│   ├── config.py               # 配置管理（YAML + 环境变量 + CLI）
│   ├── scraper.py              # B 站动态采集（patchright）
│   ├── manifest.py             # gbc_bot 烤推背景来源清单客户端
│   ├── cookie_fetcher.py       # Chrome Cookie 自动获取
│   ├── parser.py               # API 响应解析（Pydantic）
│   ├── classifier.py           # 大模型分类（OpenAI 兼容接口）
│   └── renderer/
│       ├── __init__.py         # Renderer 外观类
│       ├── _common.py          # 共享工具：条目聚合、JSON 序列化
│       ├── markdown.py         # Markdown 渲染
│       ├── html.py             # HTML 页面渲染
│       └── richtext.py         # B 站专栏剪贴板富文本渲染
├── templates/
│   ├── report.md.j2            # Markdown 模板
│   ├── report.html.j2          # HTML 模板
│   └── report.richtext.j2      # 剪贴板富文本模板
├── scripts/
│   └── paste_richtext.py       # 将 .richtext 文件写入剪贴板
├── reports/                    # 输出目录（自动生成）
└── tests/                      # 测试
```

## 依赖

- `patchright` — Chromium 自动化（Playwright 分支，支持拦截 API 请求）
- `openai` — LLM API 客户端
- `jinja2` — 模板渲染
- `pydantic` — 数据模型校验
- `pywin32` — Windows 剪贴板写入（仅 Windows）
- `aiohttp` / `json-repair` / `pyyaml` / `python-dotenv`

## 注意

- Cookie 自动获取需要 Chrome 中已登录 B 站，且关闭所有 Chrome 窗口
- LLM 模型需要支持多模态（图片输入）以获得最佳分类效果
- 剪贴板功能仅支持 Windows（依赖 pywin32）
