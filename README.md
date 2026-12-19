# DeepSeek Harness CLI (`dsh`)

一个**零第三方依赖**（纯 Python 标准库）的终端 Agent，逐项对齐
[api-docs.deepseek.com](https://api-docs.deepseek.com/zh-cn/) 的全部公开能力：
Chat Completions / Responses / Anthropic Messages 三套协议、工具调用循环、图像理解、
Files、Search / Fetch、TTS（含 WebSocket 流式）/ ASR，以及安全审查、会话标题、
上下文缓存计费与高峰/空闲分时价格。

```
dsh                    # 交互 REPL（默认）
dsh chat "..."         # 单次 Agent 调用（带工具循环）
dsh ask "..."          # 单次原始对话补全
dsh search / fetch     # Search / Fetch 接口
dsh files ...          # Files API
dsh say / tts-ws       # 语音合成（整段 / WebSocket 流式）
dsh asr FILE           # 语音识别
dsh read last          # 朗读上一轮回答（REPL 内 /read、/reading 更直接）
--review / --title     # 内容安全审查（safety_check=high）/ 会话标题
dsh fim / prefix       # Beta：FIM 补全 / 对话前缀续写
dsh json               # JSON Output
dsh responses          # Responses API
dsh anthropic          # Anthropic 兼容 /v1/messages
dsh models / usage / config / doctor
```

## 安装

```sh
git clone https://github.com/OutoriNemuri/deepseek-harness-cli.git
cd deepseek-harness-cli
./install.sh                 # 在 ~/.local/bin 放一个 dsh 启动器
export DEEPSEEK_API_KEY=sk-...
dsh doctor                   # 自检
```

依赖：Python 3.8+，没有任何 pip 包。可选：`ffmpeg`（`dsh asr --fix` 转码用）。

## 界面（1.3）

REPL 现在是一块常驻底部的终端界面：

```
│ 滚动区：对话、工具调用、思维链，只往底部追加
│ …
├─ deepseek-flash · effort=high · dsh        ⏎ 发送 · ⇧⏎ 换行 · ^C 中断 …
└─ › 光标始终在这里
```

- 状态行固定在输入框上方，显示模型 / 思考强度 / 工具开关 / 工作区，`/model`、`/effort`、`/yolo` 等改了会立刻反映。
- 输入框支持软换行、↑↓ 历史、Ctrl-U/Ctrl-K/Ctrl-W/Ctrl-A/E、括号粘贴；整段粘贴里的换行不会误提交。
- 生成期间底部变成一行状态条：`⠸ 输出中…  12s  ↑1.2k ↓340`，Ctrl-C 只打断当前生成。
- 审批（`run_shell` / `write_file`）也复用同一行输入框，不再另起一行 `input()`。
- 只在 stdout/stdin 都是 TTY 时启用；管道、重定向、`--json` 自动退化为原来的纯文本输出。
- 环境变量 `DSH_TUI=0` 强制关掉底部界面（适合在 IDE 终端里嫌花）。
- **历史回看（1.5）**：所有输出存在内存缓冲里（上限 4000 行），不再只有一屏：
  `PgUp` / `PgDn`（或 `Shift+↑/↓`、`Ctrl-P` / `Ctrl-N`）翻页，状态行右侧显示 `↑ 回看 N 行`，翻到底自动跟随新输出；
  没有 PgUp/PgDn 的键盘（手机软键盘）：用 `Ctrl-P` / `Ctrl-N`，或先按 `Esc` 再按 `k` / `j`（`g` 跳到最顶）；
  退出时会把历史写回主屏，终端自己的 scrollback 也留一份。

### Markdown 渲染（1.4）

模型回答在流式阶段就实时渲染成彩色终端文本（`dsh/mdterm.py`，仍零依赖）：

| 写法 | 渲染效果 |
|---|---|
| `# 标题` | 亮蓝加粗（h1 带下划线），h2 亮蓝，h3+ 亮青 |
| `**粗体**` `*斜体*` `~~删除~~` | 对应字重 / 删除线 |
| `` `行内代码` `` | 亮青 |
| ` ```lang ` 代码块 | `┌─ lang ──` 框 + 左侧 `│` 竖线 + 亮青正文 |
| `-` / `1.` 列表 | 亮青圆点 / 序号，支持嵌套缩进与 `- [x]` 任务项（☑/☐） |
| `> 引用` | 黄色竖线 + 灰色斜体 |
| `\| 表格 \|` | 带边框的等宽表格（中文宽字符对齐） |
| `---` | 灰色分隔线 |
| `[文字](url)` | 下划线蓝色 + 灰色 `<url>` |
| 思考过程 | 整段暗灰，与正式回答区分 |

- `dsh chat/ask` 等一次性命令用 `render_md` 走同一套渲染器。
- 配色开关：`DSH_COLOR=1` 强制上色（盖过 `NO_COLOR`）、`DSH_COLOR=0` 彻底关闭；
  Minis 这类环境默认注入 `NO_COLOR=1`，启动器里默认带 `DSH_COLOR=1`。
- 表格/代码块/多行内容在底部界面里按显示宽度自动软换行，ANSI 转义不会被算进宽度。

跑测试：`python3 tests/tui_test.py`（界面合成）与 `python3 tests/repl_test.py`（真 REPL + mock 服务）。

## 思考强度（实测 2026-12）

接口实际接受的取值（`reasoning_effort` 传非法值会 422 并列出枚举）：

```
none, minimal, low, medium, high, xhigh, ultra, max
```

- `none` = 关闭思考（等价于 `thinking.type = disabled`）。
- 官方文档的映射表把 `minimal→low / medium,xhigh→high / ultra→max` 折叠成 3 档，
  但三种协议（Chat / Anthropic / Responses）都原样接受上述 7 档，且实测同一道题
  `reasoning_tokens` 随档位明显变化（minimal < low < medium ≈ high < xhigh < max ≈ ultra），
  所以 dsh 直接透传，不再折叠。
- `/models` 目前仍上报 `supported_levels: low/high/max`，属于服务端元数据滞后。
- 默认 `high`；`max`/`ultra` 时默认 `max_tokens` 提到 128k（其余 64k）。

## 文档能力对齐表

| 文档条目 | 实现位置 | 说明 |
|---|---|---|
| 首次调用 / 模型 & 价格 | `usage.py` | 内置价目表，按北京时间自动区分**高峰/空闲**，含缓存命中价 |
| 思考模式 | `params.py` | `thinking.type` + `reasoning_effort` / `output_config.effort` / `reasoning.effort`，档位原样透传（见下） |
| 多轮对话拼接 | `agent.py` | 带 tools 时**完整回传 reasoning_content**（文档硬性要求，否则 400） |
| Tool Calls | `agent.py` / `tools.py` | 多轮循环、并行 tool_calls、参数 JSON 校验、工具消息支持内容块 |
| strict 模式（Beta） | `params.py:to_strict_schema` | 自动补 `required` 与 `additionalProperties:false`，走 `/beta` |
| JSON Output | `cli.py:cmd_json` | 自动补 "json" 提示词，检测 `finish_reason=length` 与空 content |
| 对话前缀续写（Beta） | `cli.py:cmd_prefix` | 末尾 assistant + `prefix:true`，支持 `reasoning_content` 入参 |
| FIM 补全（Beta） | `cli.py:cmd_fim` | `prompt` + `suffix`，`--code` 直接拼接输出 |
| 上下文硬盘缓存 | `usage.py` | 统计 `prompt_cache_hit_tokens` / `miss`，并按命中价计费 |
| 图像理解 | `content.py` | 三种传图方式：本地 base64 / http(s) URL / Files `file_id`；`detail` 四档；按**真实字节**嗅探格式 |
| Files API | `client.py` | multipart 上传、列表分页、查询、删除；含 Anthropic 兼容端点 |
| Responses API | `cli.py:cmd_responses` | 语义事件流（`response.output_text.delta` 等）、`input_image`、usage |
| Anthropic API | `cli.py:cmd_anthropic` | `/anthropic/v1/messages`、`output_config.effort`、thinking/text delta |
| 网页搜索与抓取 | `client.py` | Search 全字段 + 全部搜索语法；Fetch 返回 Markdown（含转义清理） |
| 限速与隔离 | `client.py` | 408/429/5xx 指数退避重试，402/400/401/403/404 不重试并给出中文提示 |
| 错误码 | `client.py:HTTP_HINTS` | 每个状态码对应文档描述 |
| 语音合成 TTS | `client.py:tts` / `speech.py` / `ws.py` | 整段 `POST /v1/tools/tts`（音频边合成边返回）+ WebSocket 流式；wav/pcm/opus |
| 语音识别 ASR | `client.py:asr` / `speech.py` | `POST /v1/tools/asr` multipart；格式/大小/时长预检 + `--fix` 本地转码 |
| 模型内容安全 | `params.py` + `chatbot.py` | `--review` → `safety_check={"level":"high"}`；拒答识别（stop_reason/refusal）、审核 Token 单列 |
| 会话标题 | `params.py` + `chatbot.py` | `--title` → `title.enabled`；流式取 `delta.title`，非流式取 `message.title` |
| 用户元信息标记 | `chatbot.py` | 每轮注入 `latest_reminder` + 把日期写进 system；客户端预检避免必然 400 |
| 边说边读 / 读出上轮 | `live.py` + `cli.py` | `/live on` 边生成边朗读；`/read`、`/reading` 随时朗读 |
| user_id | `params.py` | Chat `user_id` / Anthropic `metadata.user_id` / Responses `user` |

## 常用示例

```sh
# Agent：自动搜索 + 抓取 + 汇总
dsh chat "调研 DeepSeek V4 的上下文长度和定价，给出来源链接"

# 直接搜索（支持 site:/lang:/after: 等语法）
dsh search "DeepSeek lang:zh after:2026-01-01 site:api-docs.deepseek.com" --count 5

# 抓取整页存成 Markdown
dsh fetch https://example.com/article --out page.md

# 图片（三种方式都行）
dsh ask "这张图里有什么？" --image ./shot.png
dsh ask "这张图里有什么？" --image https://example.com/a.jpg
dsh files upload shot.png          # 得到 file-api-xxxx
dsh ask "这张图里有什么？" --file file-api-xxxx

# 外部图片 URL 极限利用：先上传再引用，避免 32 MiB 内联上限
dsh files upload big.png --expires 86400

# FIM / 前缀续写
dsh fim "def fib(a):" --suffix "    return fib(a-1) + fib(a-2)" --code
dsh prefix "写快排" --prefix '```python
' --stop '```'

# 语音合成（整段）
dsh say "你好，我是 DeepSeek"                  # -> dsh-tts.wav（stella 女声）
dsh say --file README.md --voice tide -o read.wav --play
cat answer.md | dsh say --stdin --format pcm     # PCM 自动套 WAV 头
dsh voice --set tide                            # 记住默认音色

# 语音合成（WebSocket 流式：文字边发、音频边收）
dsh tts-ws "第一句。" "第二句边生成边合成。" --chunk 20 -o live.wav
dsh tts-ws "opus 输出" --format opus -o o.bin    # 自动封装成 o.bin.ogg

# 语音识别（16 位 PCM WAV / Ogg Opus，≤8 MiB，≤120s）
dsh asr speech.wav               # 自动识别语种，返回文本
dsh asr memo.m4a --fix -q        # 任意格式 → ffmpeg 转 16k 单声道后识别，只输出文本
dsh asr long.wav --fix --out t.txt   # 超 120s 自动截断

# 分时价格估算 / 当前时段
dsh usage --tokens 100000
python3 scripts/peak.py          # IDLE/PEAK + 北京时间 + 下一次切换（退出码 0=空闲 3=高峰）

# 结构化输出
dsh json "解析这句话输出 JSON：Which mountain? Everest." --out out.json

# 其他协议
dsh responses "介绍一下你自己"
dsh anthropic "介绍一下你自己"
dsh models
```

## REPL 命令

| 命令 | 作用 |
|---|---|
| `/model [name]` | 切换模型（会写入配置） |
| `/effort [none\|minimal\|low\|medium\|high\|xhigh\|max\|ultra]` | 思考强度（默认 `high`），`none` 关闭思考模式 |
| `/think on\|off` | 思考模式开关 |
| `/tools on\|off` | 内置工具开关 |
| `/shell on\|off` | 是否允许 `run_shell` |
| `/yolo on\|off` | 免审批（危险） |
| `/image <path\|url\|file-id>` | 给下一条消息附加图片 |
| `/say <text>` | 朗读文本，存到当前目录的 `dsh-tts.wav` |
| `/listen <path>` | 语音识别（自动 `--fix`） |
| `/read [last]` | **读出上一轮回答**（TTS 边走边播，Ctrl-C 停止） |
| `/reading` | **读出当前正在输出的内容**（生成中也能触发） |
| `/live on\|off` | 边说边读：回答每成一句就朗读一句 |
| `/stop` | 立即停止朗读 |
| `/safety on\|off` | 内容安全审查 |
| `/title on\|off` | 会话标题 |
| `/file <file-id>` | 附加 Files API 文件 |
| `/usage` | 本会话 token 与费用 |
| `/memory [on\|off\|show\|search <词>]` | 长期记忆目录状态 / 开关注入 / 查看 GLOBAL.md / 检索 |
| `/remember <内容>` | 追加一条到今日记忆日志 |
| `/skills [on\|off\|show <name>]` | 技能目录列表 / 开关注入 / 查看某个技能 |
| `/acp [on\|off\|status\|prune <start> <end> <摘要>\|decompress <bN>\|search <词>\|reset]` | ACP-lite：模型驱动的上下文压缩（开关 / 状态 / 手动操作） |
| `/cost` | **分模型费用明细表**（请求数 / tokens / 费用 + 输入命中明细） |
| `/undo [n]` | **回滚到上一轮之前**（每轮发送前自动存检查点，可连续回滚，上限 50 步） |
| `/compact [n]` | **压缩上下文**：把早期消息摘要成一段，只保留最近 n 条 user 消息（默认 2） |
| `/search` `/fetch` | 不进模型直接调接口 |
| `/history` `/save` `/load` `/new` | 会话管理 |
| `/!<cmd>` | 直接执行 shell |

## 工具与审批

Agent 可调用：`web_search`、`web_fetch`、`read_file`、`write_file`、`list_dir`、`run_shell`，
以及 `read_image`（把工作区图片作为内容块交给视觉模型查看，deepseek-flash 支持）、
`ask_user`（信息不足时向用户提问/给选项，终端里等一行回答，回答作为工具结果回给模型）、
`memory_write` / `memory_get`（长期记忆目录）、`load_skill`（读取技能说明），
以及开启 ACP-lite 后的 `compress` / `decompress` / `search_context` / `acp_status`。
`run_shell` 与 `write_file` 默认**每次执行前询问**（`y` 允许、`a` 本次会话总是允许）。
`--yes` / `/yolo on` 可关闭审批，仅建议在沙箱中使用。

## 配置

`~/.config/dsh/config.json`（可用 `DSH_CONFIG` 覆盖）：

```sh
dsh config set api_key sk-...      # 或直接用环境变量
dsh config set model deepseek-v4-pro
dsh config set effort high
dsh config set base_url https://api.deepseek.com
dsh config list
```

API Key 也会从 `DEEPSEEK_API_KEY` 读取，优先级：环境变量 > 配置文件。

## 架构

```
dsh/
  client.py   HTTP/SSE/解压/重试/错误映射、Search、Fetch、Files
  params.py   三套协议（Chat / Anthropic / Responses）的请求构造 + strict 转换
  agent.py    Agent 循环：reasoning_content 回传、tool_calls 累积与执行
  tools.py    内置工具与审批
  content.py  图片/文件内容块（三种传图方式、大小与格式校验）
  usage.py    token 统计、缓存命中、价格与高峰/空闲判定
  render.py   终端渲染（Markdown、表格、spinner）
  screen.py   常驻底部 TUI（状态行 / 输入框 / 流式状态条 / 历史回看）
  mdterm.py   流式 Markdown → ANSI
  session.py  上下文压缩、/undo 检查点、分模型费用报告
  memory.py   长期记忆目录（GLOBAL.md + YYYY-MM-DD.md）
  skills.py   技能目录（SKILL.md frontmatter 解析 + 索引/加载）
  acp.py      ACP-lite：压缩块账本 / 表面投影 / 范围校验 / nudge / 四个工具
  cli.py      子命令 + REPL
```

## 会话管理（/undo · /compact · /cost）

- **`/undo [n]`**：每轮发送前把 `messages` 快照到 `~/.config/dsh/undo.json`（`DSH_UNDO` 可覆盖），
  `/undo` 弹出最后一个检查点并恢复；`/undo 3` 连退 3 步。上限 50 个检查点。
- **`/compact [n]`**：把「最近 n 条 user 消息之前」的旧对话（含工具结果）拼成一段，
  让模型生成 ≤600 字摘要，替换成一条 `【早期对话摘要】` assistant 消息；尾部从 user 消息起
  连续保留，避免 assistant/tool 顺序错位。压缩前的完整上下文会先存一份检查点，可用 `/undo` 撤回。
- **`/cost`**：按模型汇总本会话的请求数、token、费用（空闲/高峰按当前时段估算）。
  命令行等价物：`dsh cost <session.json>`，读 `/save`（或 `chat --save`）保存的会话及其同名
  `.usage.json` 侧车；`--json` 输出机读结果，`--model` 可覆盖模型。

## 记忆与技能目录

目录默认都在 `~/.config/dsh/` 下，也可以用环境变量或 `config.json` 覆盖：

| 目录 | 默认路径 | 覆盖方式 | 布局 |
|---|---|---|---|
| 记忆 | `~/.config/dsh/memory/` | `DSH_MEMORY_DIR` / config `memory_dir` | `GLOBAL.md`（长期约定）+ `YYYY-MM-DD.md`（每日日志，北京时间） |
| 技能 | `~/.config/dsh/skills/` | `DSH_SKILLS_DIR` / config `skills_dir` | `<name>/SKILL.md`（frontmatter `name`/`description` + 正文） |

- 记忆：`GLOBAL.md` 与今日日志（各截断到 6k / 4k 字符）自动拼进 system；模型用
  `memory_write` 追加今日日志、`memory_get` 关键词检索。`/remember` 手动记一条。
- 技能：启动时只把「名称 + ≤140 字描述」的索引放进 system，模型需要时调 `load_skill(name)`
  读全文再照做（与 Minis 技能目录同格式，可直接软链过来）。项目级 `<workspace>/.dsh/skills/` 也会扫描。
- 开关：`--no-memory` / `--no-skills`、配置 `{"memory": false}` / `{"skills": false}`、
  环境变量 `DSH_MEMORY=0` / `DSH_SKILLS=0`，REPL 内 `/memory on|off`、`/skills on|off`。
- 状态行会显示上下文占用（如 `ctx 3%`，≥80% 时带 `!` 提示该 `/compact` 了）；
  流式输出按 50ms 合并重绘，换行结果带缓存。

## ACP-lite：模型驱动的上下文压缩（默认关）

借鉴 [billion-context](https://github.com/ranxianglei/billion-context) / [acp-kernel](https://github.com/ranxianglei/acp-kernel)
的 ACP（Active Context Pruning）思路：**压缩什么时候发生、压什么、写成什么摘要，都由模型决定**；
harness 只在上下文吃紧时给一条 nudge 提示，从不自动压缩。原文永远保留在 `messages` 日志里。

```
/acp on       启动 ACP-lite（也可 --acp / 配置 {"acp": true} / DSH_ACP=1）
```

- **账本**：每压一次记一个块 `b1, b2 …`（覆盖 1 起始的消息序号 `mN…mM`，含两端）；发给模型的
  messages 由 `Ledger.surface()` 投影：块区间替换成一条「模型自写摘要」节点（带 `[模型自写摘要]` 来源标注），
  其余原文不动。
- **模型工具**：
  - `compress(start, end, summary)`：把旧消息压成模型自己写的摘要。边界自动对齐 tool_calls / tool 结果；
    拒绝 system、最新一条用户消息及其之后（当前回合）、与已有块重叠的范围。
  - `decompress(id, offset, limit)`：只读恢复原文，按字符预算分页。
  - `search_context(query, limit)`：在块摘要与原文里按关键词（空格 = AND）搜索。
  - `acp_status()`：占用分解（text / tool / summary）、块账本、阈值状态、当前可压缩范围（mN）。
- **nudge（只建议）**：每个 Agent 请求前按 `估算 tokens / 上下文窗口` 判阈值
  （默认 min 0.45 / max 0.70 / emergency 0.85）；命中时把提示临时追加到**本次请求的 system 副本**，
  不写进历史；普通提示每回合最多 1 次，紧急提示每回合最多 3 次。
- **命令**：`/acp on|off`（开关注入与工具）、`/acp status`、`/acp prune <start> <end> <摘要>`、
  `/acp decompress <bN>`、`/acp search <词>`、`/acp reset`（清空账本）。
- **配置**：`{"acp": true}` 开关、`{"acp_window": 128000}` 覆盖窗口（默认取模型 context_window，
  如 1048576）、`{"acp_pcts": {"min":0.45,"max":0.70,"emergency":0.85}}`。
- **持久化**：`/save` 同时写 `<会话>.acp.json` 侧车，`/load` 还原；`/undo` 的检查点也带账本；
  `/compact`、`/new` 会清空账本（消息序号重排后旧块失效）。
- **状态行**：开启后显示 `acp` 或 `acp×块数`；`ctx N%` 也按投影后的表面计算。
- **未实现（phase 2）**：tier-2/3 蒸馏、上下文超窗自动救援、可配置提示词模板、运行时热改设置、
  AGENTS/skill 注入行屏障（本 CLI 没有宿主注入这类行）。

## 已知边界

- 纯标准库实现，**不支持 HTTP 代理环境变量**（如需可自行给 `urllib` 装 handler）。
- 服务端内置工具 `deepseek_web_search` / `deepseek_read_url`（模型自主联网）尚未暴露为命令行开关，
  目前可用独立的 Search / Fetch 接口替代，或自行构造请求体。
- OCR（`/v1/tools/ocr`）与余额查询（`/user/balance`）尚未实现。
- Search/Fetch 按次数计费，`count` 不影响单价，所以默认一次多拿结果。
- 高峰时段（北京时间工作日 9:00–12:00 / 14:00–18:00，不含法定节假日）单价为空闲的 2 倍，
  `usage.py` 内置的节假日表需要按国务院公告更新。

## 许可证

[MIT](LICENSE)
