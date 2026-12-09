GBC Report Portable

运行要求：
1. Windows 10/11
2. 已安装 Google Chrome
3. 无需安装 Python
4. 首次运行请填写 UID、API Key 和 B 站 Cookie

使用方式：
1. 解压 gbc-report-portable.zip
2. 双击 gbc-report.exe
3. 填写配置后点击“生成并复制到剪贴板”
4. 生成完成后可在 B 站专栏编辑器直接粘贴

运行时数据位置：
gbc-report.exe 所在目录

目录中包含：
- config.yaml：GUI 保存的配置
- state.json：上次成功生成时间
- history.json：历史生成记录
- chrome_profile：采集使用的 Chrome profile
- reports：Markdown、HTML、富文本和 JSON 报告

如果配置了 `scraper.manifest_api_url` 和 `scraper.manifest_api_token`，程序会从 gbc_bot 的只读 Manifest API 读取本期手动烤推群中已收到烤推 BOT 回图的推文，作为背景资料。来源按手动群烤制命令及其回图记录关联，不从自动烤推工作流推断；原推照片只用于插件原有的补发流程。烤推来源只用于辅助理解 B 站动态，不会自动绑定到某条 B 站动态，也不会用于图像匹配。

说明：
- 程序不会内置或自动下载浏览器。
- 删除 state.json 后，下次生成会按首次运行回溯 7 天。
- 不要把程序放到只读目录运行；配置、历史记录和报告会写入 gbc-report.exe 所在目录。
