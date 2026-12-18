# AGENTS.md — DeepSeek Harness CLI 项目约定

本文件面向**在该仓库内工作的 AI Agent**（dsh 自身、以及被委派到此目录的子代理）。

---

## 1. 总则

- 代码风格：纯 Python 标准库，不引入 pip 依赖（这是本项目的核心约束，不是建议）。
- 所有对外行为必须能在 [api-docs.deepseek.com](https://api-docs.deepseek.com/zh-cn/) 找到依据；不确定时先查文档，不要臆造字段。
- 修改请求构造相关代码（`params.py` / `content.py`）后，必须实跑一次对应接口验证，不能只看编译通过。

## 2. 高峰时段静默规则（重要）

DeepSeek API 按北京时间区分**高峰**与**空闲**计价，高峰单价是空闲的 2 倍。

| 时段 | 定义（北京时间 UTC+8） |
|---|---|
| 高峰 | 周一至周五 09:00–12:00、14:00–18:00，且**不含中国法定节假日** |
| 空闲 | 其余所有时间，含周六、周日及法定节假日全天 |

### 规则：处于高峰时段时，不回答用户，只告知当前为高峰

处于高峰时段时，Agent **必须**：

1. **不执行**用户请求的实际任务（不调模型、不跑工具、不写文件、不搜索）。
2. 只回复一条简短说明，告知现在处于高峰时段，并给下次可用的时间点。
3. 除非用户明确表示「我知道，继续执行」或「不管高峰」，才可放行一次。

### 判定方法（不要凭感觉估算时间）

```sh
python3 scripts/peak.py
# 输出: PEAK  2026-10-26 09:12 Mon  (北京时间)
#       IDLE  2026-10-25 17:44 Sun  (北京时间)
# 退出码: 0 = 空闲, 3 = 高峰（便于 shell 判断）
```

判定实现见 `dsh/usage.py:is_peak()`，节假日表见 `CN_HOLIDAYS`（需按国务院每年公告更新）。

### 回复模板

> 现在是高峰时段（北京时间 周一至周五 9:00–12:00 / 14:00–18:00），我先不执行。
> 下一个空闲时段是 **Y**，届时可以继续。若确有紧急需要，回一句「继续」我就执行。

## 3. 计费相关注意

- 高峰价 = 空闲价 × 2，写入任何价格相关代码时同时处理两档。
- `prompt_cache_hit_tokens` 与 `miss` 分别计价，统计时不要合并。
- Search / Fetch 按次计费（5 元 / 1000 次），`count` 不影响单价，够用就多拿。

## 4. 协议实现中的硬性约束

- **带 `tools` 的请求，每一轮都必须回传 `reasoning_content`**，包括没有工具调用的那一轮，否则 400。
- `strict` 模式：每个 object 的所有属性都要进 `required`，且 `additionalProperties: false`，且 base_url 必须走 `/beta`。
- 非流式响应里的 `tool_calls` 带有 `index` 字段，回传服务端前必须剥离。
- 图片只允许出现在 `user` / `tool` 消息中，放进 system / assistant 会 400。

## 5. 提交前自检

```sh
python3 -m compileall -q dsh && dsh doctor
```

## 6. 语音（TTS / ASR）实现约定

- 端点：`POST /v1/tools/tts`、`wss://api.deepseek.com/v1/tools/tts`、`POST /v1/tools/asr`。
- **音色只有 `stella`（女声，默认）与 `tide`（男声）**；语种无参数，服务端按文本/音频自动识别；不支持调速。
- TTS 计费按"计费字符"，**汉字算 2**（`speech.billed_chars`）；ASR 按音频秒数。
- TTS/ASR 一律 `retries=0`：TTS 中途断流即视为失败，重试会重复计费。
- `client.tts()` 用 `stream=True` 拿到的是 `_WrapStream`，读音频用它的 `read()`（不是 SSE）。
- WebSocket 实现在 `dsh/ws.py`（纯标准库）。鉴权两种：请求头；或子协议 `tts, bearer.<key>`
  —— **子协议里不能有空格**，`Bearer sk-xx` 会被服务端 401。
- WS 的 `opus` 是裸包、无容器：**每个二进制帧 = 一个 Opus 包**，把帧长记进 `TTSStream.sizes`，
  再用 `opus_to_ogg(..., sizes=...)` 自己写 Ogg（OpusHead/OpusTags/音频页，含 CRC）。
  不要试图用 `ffmpeg -f opus` 解析裸包（本机 demuxer 不认）。
- 本机 ffmpeg 缺 lavfi / libvorbis / libopus 编码器；`asr --fix` 的转码（AAC/WAV/裁时长）可用。

## 7. Chatbot 层（安全审查 / 标题 / 元信息 / 朗读）

- `safety_check` 只能是 `low` / `high`，写别的直接 400；`--review` 就是 `{"level":"high"}`。
- 开了 safety_check（或联网工具、title）后，服务端**忽略** temperature / top_p / stop / seed 等参数；
  别在 README 或提示里承诺"可以调温度"。`max_tokens` 仍生效。
- 拒答在 Chat Completions 表现为 `finish_reason="refusal"` + `message.refusal`（流式 `delta.refusal`）。
  **已下发的文本无法撤回**，CLI 的做法是打完横幅提示，由前端负责替换。
- 审核 Token 在 `usage.completion_tokens_details.safety_tokens`，已计入 output，不要重复加。
- `latest_reminder`：`<date>,<weekday>,<location>,<platform>,<language>`，必须紧跟 user，content 必须 str。
  `chatbot.validate_messages` 是发请求前的预检，改动消息拼装后要跑一次。
- 朗读（`live.py`）永远不能影响对话：worker 里所有异常只打一行提示；播放器缺失时静默降级。
  打断朗读走 SIGINT handler，**只在生成期间生效**，生成结束必须恢复 `default_int_handler`。

---

## 版本与提交约定

- 每次改动都要把 `dsh/__init__.py` 的 `__version__` 升一个次版本号（1.6.0 → 1.6.1 之类）。
- 每个改动单独 `git commit`，提交信息以 `<version>: <一句话>` 开头。
