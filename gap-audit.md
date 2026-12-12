# DSH CLI 与 DeepSeek 文档的对齐审计（2026-11-15，dsh 1.2.0）

审计范围：`api-docs.deepseek.com/sitemap.xml` 中除 news 与 agent_integrations 外的全部页面
（15 个 API 参考页 + 35 个指南/快速开始页），逐页对照 `dsh/` 实现。

## 已对齐

| 文档 | 实现 |
|---|---|
| api/create-chat-completion | client.py / params.py（thinking、reasoning_effort、response_format、stop、logprobs、top_logprobs、user_id、stream_options、safety_check、title、latest_reminder） |
| api/create-message（Anthropic） | cli.py:cmd_anthropic + content.to_anthropic_content |
| api/create-response（Responses） | cli.py:cmd_responses + content.to_responses_input |
| api/create-completion（FIM） | cli.py:cmd_fim |
| api/search、api/fetch | client.search / client.fetch，全语法 |
| api/list-files、create-file、retrieve-file、delete-file | Files API，含 Anthropic 兼容端点 |
| api/list-models | dsh models |
| api/tts | dsh say / dsh tts-ws（含 WS 流式、Ogg 自封装） |
| api/asr | dsh asr（+ --fix 转码） |
| guides/safety、conversation_title、latest_reminder | params.py + chatbot.py |
| guides/kv_cache、quick_start/token_usage | usage.py 计费与缓存命中统计 |
| quick_start/rate_limit | client.py 429 退避、user_id 隔离参数 |

## 缺口（按优先级）

### P1 — 有命令级能力缺口

1. **OCR：`POST /v1/tools/ocr` 完全没实现**
   用途：PDF/Word/PPT/图片 → 逐页文本（可选 rich_layout，返回带 `<｜ref｜><｜box｜>` 坐标）。
   要点：multipart `file` + `purpose`（`text_recognition` / `rich_layout_recognition`），**只接受这两个字段**；
   ≤100 MiB / ≤1000 页；总耗时 180 s；响应前会先发换行保活，所以整个 body 可直接 json 解析；
   **开跑后 HTTP 已是 200，失败要看 body 里有没有 `error`**；按成功页数 $0.225/千页 计费，失败不计费；
   并发 15 个识别（断开也占位）。
   计划命令：`dsh ocr FILE [--layout] [--pages 1-20] [--out x.md] [--json]`。

2. **文件解析上传：`POST /files` 的 `purpose` 只能是 `user_data`**
   `upload_file()` 硬编码 `purpose="user_data"`，因此无法上传 PDF/Word/PPT 并让模型“看文档”（文档问答）。
   需要：`dsh files upload x.pdf --purpose text_recognition|rich_layout_recognition`，
   并且 **purpose 字段必须排在 file 字段之前**（文档明确：purpose 在 file 之后返回 400）。
   现在 `client.upload_file` 里 `field("purpose")` 已经在 file 之前，顺序是对的，只差把参数暴露出来。

3. **文档块（document）在三种协议里没有被区分**
   `content.py` 把附件一律当图片：Anthropic 生成 `{"type":"image","source":{"type":"file"}}`，
   Responses 生成 `input_image`，Chat 生成 `{"type":"file","file_id"}`。
   文档附件的正确形状是 Anthropic `{"type":"document",...}` / Responses `{"type":"input_file"}`；
   还应支持 Anthropic 直接传文本 `{"type":"document","source":{"type":"text",...}}`。
   限制要校验：单请求 ≤20 个文档、正文合计 ≤8 MiB。

4. **余额查询 `GET /user/balance` 没有实现**
   `is_available` + `balance_infos[]{currency,total_balance,granted_balance,topped_up_balance}`。
   计划：`dsh balance`（顺手在 `dsh doctor` 里也报一次）。

### P2 — 服务端联网工具（模型自主搜网）

5. `deepseek_web_search` / `deepseek_read_url` 未暴露。
   这不是 Search/Fetch API，而是模型自己决定上网；Chat Completions 下：
   `tools: [{type:"deepseek_web_search",name:...}]`，结果在 `message.server_tool_calls`（每步的推理 + 调用），
   引用在 `message.annotations`（`url_citation` + `start_index/end_index`），流式进度在 `choice.server_tool_event`。
   多轮回传时必须原样带回 `server_tool_calls`，否则先前读过的页面会丢上下文。
   README 里写的“未暴露、需要时用 --raw 改请求体”其实没有 `--raw` 参数，这句要改。
   计划：`dsh chat --web on`（下 `deepseek_web_search` + `deepseek_read_url`），并且
   `agent.py` 要能识别 `server_tool_calls` 并原样回传（它不是 function tool_calls，不要走本地执行）。

### P3 — 参数级缺口

6. `frequency_penalty` / `presence_penalty`（Chat Completions）没有命令行开关。
7. `response_format` 只实现了 `{"type":"json_object"}`；其他类型（如 json_schema 之外的形式）没暴露，
   而 web tools 下非 `text` 的 response_format 直接 400 —— 需要联动校验。
8. Responses API 的 `include`、`truncation`、`store`、`max_tool_calls`、`parallel_tool_calls` 未暴露。
9. Anthropic 的 `anthropic-beta` 头只在上传文件时带，文档块引用时应同样需要 `files-api-2025-04-14`。

### P4 — 错误处理细节

10. **开跑后的软失败**：OCR 与联网工具在 HTTP 200 之后还可能以 `error` 结束
    （`gateway_timeout_error`、`Internal Server Error`、`The OCR service is temporarily unavailable`）。
    现在的 `APIError` 只处理 HTTP 层；需要在响应体层面也识别并给出中文提示（哪些可重试、哪些不可）。
11. 联网工具的 `web_fetch_tool_result_error.error_code`（`url_not_accessible` 等）未映射成提示。
12. 429 的并发上限**每端点不同**（模型 2500/500、TTS/ASR 50、OCR 15、文档上传 15），
    现有退避一视同仁，提示语应区分端点。

## 已验证无需改动

- 三套协议的 thinking / effort 映射、strict 模式补 schema、reasoning_content 回传
- 缓存命中价与高峰/空闲判定（中文定价页：flash 0.02/0.04、1/2、4/8；v4-pro 0.15/0.30、4.5/9、13.5/27）
- 上下文长度 1M、最大输出 384K（params.py 的 MODELS 一致）
