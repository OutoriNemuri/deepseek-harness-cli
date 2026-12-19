"""DeepSeek Harness CLI — every documented API surface behind two commands.

  dsh                          interactive REPL (default)
  dsh chat "..."               one-shot agent call
  dsh ask "..."                one-shot raw model call (no tools)
  dsh search "..." / fetch URL
  dsh say "..." / tts-ws / asr FILE / voice
  dsh files ls|ls-anthropic|upload|get|rm
  dsh fim / prefix / json / responses / anthropic / models / usage / config
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time

from . import __version__, acp as ACP, chatbot as CB, memory as MEM, params as P, skills as SKL, speech as S
from .agent import Agent, notice
from .client import APIError, Client
from .content import (build_user_content, check_request_limits, to_anthropic_content,
                      to_responses_input)
from .render import (Spinner, banner, bind_screen, c, C, print_error, print_meta,
                     print_ok, print_usage_line, render_md, set_status, table, rule)
from .screen import Screen, cell_width
from .tools import ToolRegistry
from .usage import UsageLedger, cost, fmt_usage, is_peak, period_name

CONFIG_PATH = os.environ.get("DSH_CONFIG",
                             os.path.expanduser("~/.config/dsh/config.json"))


# ---------------------------------------------------------------- config
def load_config():
    try:
        with open(CONFIG_PATH, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}


def save_config(cfg):
    os.makedirs(os.path.dirname(CONFIG_PATH), exist_ok=True)
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
    try:
        os.chmod(CONFIG_PATH, 0o600)
    except OSError:
        pass


def cfg_get(args, key, default=None):
    v = getattr(args, key, None)
    if v is not None:
        return v
    cv = load_config().get(key)
    return cv if cv is not None else default


def make_client(args, beta=False, anthropic=False):
    return Client(api_key=os.environ.get("DEEPSEEK_API_KEY") or load_config().get("api_key"),
                  base_url=cfg_get(args, "base_url", None),
                  verbose=getattr(args, "verbose", False),
                  beta=beta or getattr(args, "beta", False),
                  anthropic=anthropic,
                  user_id=cfg_get(args, "user_id", None))


def _safety_level(args):
    """--review / --safety 开关；配置文件 safety 可长期开启。"""
    if getattr(args, "no_safety", False):
        return None
    if getattr(args, "review", False) or getattr(args, "safety", False):
        return "high"
    lvl = cfg_get(args, "safety", None)
    return "high" if lvl == "high" else None


def _reminder_cfg(args, platform="Web"):
    """元信息标记：--no-reminder 关闭，配置里 meta.location 提供所在地。"""
    if getattr(args, "no_reminder", False):
        return None
    return {"location": CB.normalize_location(cfg_get(args, "meta_location", None)),
            "platform": platform, "language": None}


def _print_title(title):
    if title:
        print_meta(f"会话标题：{title}")


def make_builder(args, tools=None):
    return P.RequestBuilder(
        model=cfg_get(args, "model", "deepseek-flash"),
        stream=not getattr(args, "no_stream", False),
        effort=cfg_get(args, "effort", None),
        thinking=getattr(args, "thinking", None),
        max_tokens=getattr(args, "max_tokens", None),
        temperature=getattr(args, "temperature", None),
        top_p=getattr(args, "top_p", None),
        stop=_parse_stop(getattr(args, "stop", None)),
        tools=tools,
        tool_choice=getattr(args, "tool_choice", None),
        response_format={"type": "json_object"} if getattr(args, "json_mode", False) else None,
        user_id=cfg_get(args, "user_id", None),
        safety_check=_safety_level(args),
        title_enabled=bool(getattr(args, "title", False)),
        logprobs=getattr(args, "logprobs", False),
        top_logprobs=getattr(args, "top_logprobs", None),
        stream_include_usage=getattr(args, "include_usage", False),
        strict=getattr(args, "strict", False),
    )


def _parse_stop(v):
    if not v:
        return None
    if isinstance(v, list):
        return v
    parts = [s for s in v.split("|") if s != ""]
    return parts[0] if len(parts) == 1 else parts


def check_builder(b, client_args):
    errs = b.validate()
    if errs:
        for e in errs:
            print_error(e)
        raise SystemExit(2)


# ---------------------------------------------------------------- printing helpers
def show_completion(resp, model, ledger=None, show_reasoning=False):
    ch = (resp.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    refused, note = CB.refusal_of(resp)
    if refused:
        print_error(CB.REFUSAL_HINT)
        if note and note is not True:
            print_meta(str(note)[:500])
    title = CB.title_of(resp)
    if title:
        print_meta(f"会话标题：{title}")
    if show_reasoning and msg.get("reasoning_content"):
        print(c("── 思维链 ──", C.GRAY))
        print(c(msg["reasoning_content"], C.DIM))
        print(c("── 回答 ──", C.GRAY))
    render_md(msg.get("content") or "")
    if msg.get("tool_calls"):
        print_meta("tool_calls: " + json.dumps(msg["tool_calls"], ensure_ascii=False)[:1200])
    u = _norm(resp.get("usage"))
    if u:
        if ledger is not None:
            ledger.add(model, u)
        print_usage_line(u, model)
    fr = ch.get("finish_reason")
    if fr in ("length", "content_filter", "insufficient_system_resource", "aborted"):
        print_meta(f"finish_reason={fr}")


def _norm(usage):
    from .usage import normalize_usage
    return normalize_usage(usage) if usage else None


def stream_completion(client, body, model, show_reasoning=True, ledger=None):
    reason, content, usage, finish = [], [], None, None
    in_reason = False
    refused, title = None, None
    for chunk in client.chat(body, stream=True):
        if chunk.get("usage"):
            usage = chunk["usage"]
        t = CB.chunk_title(chunk)
        if t:
            title = t
        note = CB.chunk_refusal(chunk)
        if note:
            refused = note
        for ch in chunk.get("choices") or []:
            d = ch.get("delta") or {}
            if ch.get("finish_reason"):
                finish = ch["finish_reason"]
            rc = d.get("reasoning_content")
            if rc:
                reason.append(rc)
                if show_reasoning and sys.stdout.isatty():
                    if not in_reason:
                        sys.stdout.write(c("\n", C.DIM))
                        in_reason = True
                    sys.stdout.write(c(rc, C.DIM))
                    sys.stdout.flush()
            if d.get("content"):
                if in_reason and sys.stdout.isatty():
                    sys.stdout.write(c("\n\n", C.GRAY) + c("── 回答 ──\n", C.GRAY))
                    in_reason = False
                content.append(d["content"])
                sys.stdout.write(d["content"])
                sys.stdout.flush()
    if sys.stdout.isatty():
        sys.stdout.write("\n")
    else:
        print("".join(content))
    if refused or finish == "refusal":
        print_error(CB.REFUSAL_HINT)
        if refused and refused is not True:
            print_meta(str(refused)[:500])
    if title:
        print_meta(f"会话标题：{title}")
    u = _norm(usage)
    if u:
        if ledger is not None:
            ledger.add(model, u)
        print_usage_line(u, model)
    st = CB.safety_tokens(usage)
    if st:
        print_meta(f"其中安全审核 {st} 输出 Token（计入输出计费）")
    if finish in ("length", "content_filter"):
        print_meta(f"finish_reason={finish}")
    return "".join(content), "".join(reason), u


# ---------------------------------------------------------------- commands
def cmd_agent(args, prompt):
    client = make_client(args, beta=getattr(args, "strict", False))
    workspace = getattr(args, "workspace", None) or os.getcwd()
    registry = ToolRegistry(client, workspace=workspace,
                            allow_shell=not getattr(args, "no_shell", False),
                            search_state={})
    registry.cfg = load_config()
    tools = registry.specs() if not getattr(args, "no_tools", False) else None
    b = make_builder(args, tools=tools)
    check_builder(b, args)
    system = _compose_system(workspace, args)
    rem = _reminder_cfg(args)
    if rem is not None:
        system = CB.inject_into_system(system, location=rem["location"])
    agent = Agent(client, b, registry, stream=b.stream,
                  max_rounds=getattr(args, "max_rounds", 25) or 25,
                  verbose=getattr(args, "verbose", False),
                  system=system, reminder=_reminder_cfg(args),
                  auto_approve=getattr(args, "yes", False))
    content = _build_prompt(prompt, args)
    if b.stream:
        print()
        print(c("● ", C.CYAN) + c(prompt[:120] + ("…" if len(prompt) > 120 else ""), C.BOLD))
        print()
    res = agent.run(content=content)
    print()
    _after_turn(res, b, client, args)
    if getattr(args, "save", None):
        led = UsageLedger()
        if res.get("usage"):
            led.add(b.model, res["usage"])
        _save_messages(agent.messages, args.save, ledger=led)
        print_ok(f"会话已保存到 {args.save}")
    return res


def _after_turn(res, b, client, args):
    if res.get("title"):
        _print_title(res["title"])
    if res.get("usage"):
        from .usage import fmt_usage
        print_meta(fmt_usage(res["usage"], b.model))
    if res.get("rounds", 0) > 1:
        print_meta(f"共 {res['rounds']} 轮模型调用")


def _build_prompt(prompt, args):
    images = getattr(args, "image", None) or []
    files = getattr(args, "file", None) or []
    if not images and not files:
        return prompt
    blocks = build_user_content(prompt, images, files, detail=None)
    check_request_limits(blocks)
    return blocks


def _default_system(workspace):
    today = time.strftime("%Y-%m-%d")
    return (
        f"你是 DeepSeek Harness CLI 的编码/研究 Agent，工作目录：{workspace}，今天 {today}。\n"
        "你可以使用 web_search / web_fetch 获取实时信息，read_file / write_file / list_dir "
        "操作工作区文件，run_shell 执行命令（需用户审批）。\n"
        "工作原则：先确认事实再下结论；需要最新信息时主动搜索；引用网页时写成 [标题](url)；"
        "工具失败时说明原因并换一种方式，不要臆造结果。回答用简洁的 Markdown。"
    )


def _acp_enabled(cfg, args):
    """ACP 开关：--no-acp / --acp / DSH_ACP / 配置 acp（默认关）。"""
    if getattr(args, "no_acp", False):
        return False
    if getattr(args, "acp", False):
        return True
    env = (os.environ.get("DSH_ACP") or "").strip().lower()
    if env in ("1", "on", "true", "yes"):
        return True
    if env in ("0", "off", "false", "no"):
        return False
    return bool((cfg or {}).get("acp"))


def _compose_system(workspace, args, base=None, memory_on=None, skills_on=None):
    """基础 system + 记忆段落 + 技能索引（按配置/--no-memory/--no-skills 开关）。"""
    cfg = load_config()
    text = (base if base is not None
            else (getattr(args, "system", None) or _default_system(workspace)))
    if memory_on is None:
        memory_on = MEM.enabled(cfg, args)
    if skills_on is None:
        skills_on = SKL.enabled(cfg, args)
    if memory_on:
        blk = MEM.build_block(cfg)
        if blk:
            text = text.rstrip() + "\n\n" + blk
    if skills_on:
        idx = SKL.build_index(cfg, workspace)
        if idx:
            text = text.rstrip() + "\n\n" + idx
    return text


def _save_messages(messages, path, ledger=None, acp_blocks=None):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(messages, f, ensure_ascii=False, indent=2)
    # usage 侧车：<session>.usage.json（不混进 messages，--history 仍可直接加载）
    if ledger is not None:
        try:
            side = os.path.splitext(path)[0] + ".usage.json"
            with open(side, "w", encoding="utf-8") as f:
                json.dump(ledger.entries, f, ensure_ascii=False, indent=2)
        except OSError:
            pass
    # ACP 块账本侧车：<session>.acp.json
    if acp_blocks is not None:
        try:
            side = os.path.splitext(path)[0] + ".acp.json"
            if acp_blocks:
                with open(side, "w", encoding="utf-8") as f:
                    json.dump(acp_blocks, f, ensure_ascii=False, indent=2)
            elif os.path.exists(side):
                os.unlink(side)
        except OSError:
            pass


def _load_acp(path):
    side = os.path.splitext(path)[0] + ".acp.json"
    try:
        with open(side, encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except (OSError, json.JSONDecodeError):
        return []


def _load_usage(path):
    side = os.path.splitext(path)[0] + ".usage.json"
    try:
        with open(side, encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except (OSError, json.JSONDecodeError):
        return []


# ---- search / fetch
def cmd_search(args):
    client = make_client(args)
    with Spinner("搜索中"):
        data = client.search(args.query, count=args.count,
                             need_content=args.need_content,
                             ori_question=args.ori_question,
                             localization=args.localization)
    results = data.get("results") or []
    if args.json:
        print(json.dumps(data, ensure_ascii=False, indent=2))
        return
    if not results:
        print_meta("无搜索结果（空数组，不计费）")
        return
    good = [r for r in results if (r.get("rerank_score") or 0) >= 1.5
            or (r.get("authority") or -1) >= 3]
    print(c(f"共 {len(results)} 条 · 优质 {len(good)} 条 · 预估 ¥0.005/次", C.GRAY))
    print(rule())
    for i, r in enumerate(results, 1):
        score = r.get("rerank_score")
        auth = r.get("authority")
        badge = "★" if (score or 0) >= 1.5 else " "
        auths = f"auth={auth}" if auth is not None else "auth=?"
        date = (r.get("date") or "")[:10]
        print(f"{c(badge, C.YELLOW)}[{i}] {c(r.get('title') or '(无标题)', C.BOLD)}")
        print(c(f"    {r.get('url')}", C.BLUE, C.UNDER))
        print(c(f"    score={score} · {auths} · {date} · {r.get('site_name') or '-'}", C.GRAY))
        body = r.get("summary") or r.get("snippet") or ""
        if body:
            print("    " + body.replace("\n", "\n    ")[:600])
        if args.need_content and r.get("content"):
            print(c("    ── 正文 ──", C.GRAY))
            print("    " + r["content"][:1500].replace("\n", "\n    "))
        print()


def cmd_fetch(args):
    client = make_client(args)
    with Spinner("抓取中"):
        data = client.fetch(args.url)
    if args.json:
        print(json.dumps(data, ensure_ascii=False, indent=2))
        return
    title = data.get("title") or "(无标题)"
    print(c(f"# {title}", C.BOLD))
    print(c(args.url + "  ·  ¥0.005/次", C.GRAY))
    print(rule())
    from .tools import clean_markdown
    content = clean_markdown(data.get("content") or "")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(content)
        print_ok(f"正文已保存到 {args.out}（{len(content)} 字符）")
    else:
        render_md(content[:args.limit] if args.limit else content)


# ---- files
def _need(v, what):
    if not v:
        print_error(f"缺少参数：{what}")
        raise SystemExit(2)


def cmd_files(args):
    client = make_client(args, anthropic=(args.action in ("ls-anthropic",)))
    if args.action == "upload":
        _need(args.target, "图片路径")
        exp = None
        if args.expires:
            if not 3600 <= args.expires <= 2592000:
                print_error("expires 需在 3600～2592000 秒（1 小时～30 天）之间")
                raise SystemExit(2)
            exp = {"anchor": "created_at", "seconds": args.expires}
        with Spinner("上传中"):
            f = client.upload_file(args.target, purpose="user_data",
                                   expires_after=exp, anthropic=args.anthropic)
        if args.json:
            print(json.dumps(f, ensure_ascii=False, indent=2))
        else:
            print_ok(f"已上传 {f.get('filename')} → {f.get('id')}")
            print_meta(f"  大小 {f.get('bytes') or f.get('size_bytes')} B · "
                       f"有效期 {'永久' if not f.get('expires_at') else f.get('expires_at')}")
        return
    if args.action in ("ls", "ls-anthropic"):
        data = client.list_files(limit=args.limit, after=args.after,
                                 order=args.order, anthropic=args.anthropic)
        items = data.get("data") or []
        if args.json:
            print(json.dumps(data, ensure_ascii=False, indent=2))
            return
        rows = []
        for f in items:
            created = f.get("created_at")
            if isinstance(created, (int, float)):
                created = time.strftime("%Y-%m-%d %H:%M", time.localtime(created))
            rows.append([f.get("id"), f.get("filename"),
                         f.get("bytes") or f.get("size_bytes") or "-",
                         created or "-", f.get("purpose") or f.get("type") or "-"])
        table(rows, ["id", "filename", "bytes", "created", "purpose"],
              max_col=40, right_align=(2,))
        print_meta(f"共 {len(items)} 个 · has_more={data.get('has_more')}")
        return
    if args.action == "get":
        _need(args.target, "file_id")
        data = client.get_file(args.target, anthropic=args.anthropic)
        print(json.dumps(data, ensure_ascii=False, indent=2))
        return
    if args.action == "rm":
        _need(args.target, "file_id")
        data = client.delete_file(args.target, anthropic=args.anthropic)
        print_ok(f"已删除 {args.target} ({data.get('deleted') or data.get('type')})")
        return


# ---- models
def cmd_models(args):
    client = make_client(args)
    with Spinner("查询模型"):
        data = client.models()
    if args.json:
        print(json.dumps(data, ensure_ascii=False, indent=2))
        return
    rows = []
    for m in data.get("data") or []:
        eff = (m.get("effort") or {})
        rows.append([m.get("id"), m.get("name") or "-",
                     m.get("context_window") or "-", m.get("max_output_tokens") or "-",
                     "/".join(m.get("input_modalities") or []),
                     "/".join(eff.get("supported_levels") or []) or "-",
                     eff.get("default_level") or "-"])
    table(rows, ["model", "name", "context", "max_out", "in", "effort", "default"],
          right_align=(2, 3))
    remot = sorted({lv for m in (data.get("data") or [])
                    for lv in ((m.get("effort") or {}).get("supported_levels") or [])})
    extra = [lv for lv in P.EFFORT_LEVELS if lv not in remot]
    if extra:
        print_meta("/models 仍上报 " + "/".join(remot) + "；接口实测还接受 "
                   + "/".join(extra) + "（另 none 关闭思考）")
    print_meta(f"当前{'高峰' if is_peak() else '空闲'}时段（北京时间）")


# ---- one-shot raw chat
def cmd_ask(args):
    client = make_client(args)
    b = make_builder(args)
    check_builder(b, args)
    ledger = UsageLedger()
    content = _build_prompt(args.prompt, args)
    messages = []
    rem_cfg = _reminder_cfg(args)
    sys_txt = getattr(args, "system", None)
    if rem_cfg is not None:
        sys_txt = CB.inject_into_system(sys_txt, location=rem_cfg["location"])
    if sys_txt:
        messages.append({"role": "system", "content": sys_txt})
    if args.history:
        messages.extend(_load_messages(args.history))
    if rem_cfg is not None:
        messages.append(CB.reminder(location=rem_cfg["location"],
                                    platform=rem_cfg["platform"]))
    messages.append({"role": "user", "content": content})
    errs = CB.validate_messages(messages)
    if errs:
        print_error(errs[0])
        raise SystemExit(2)
    body = b.chat(messages, stream=not args.no_stream)
    if args.dump_request:
        print(json.dumps(body, ensure_ascii=False, indent=2))
        return
    if args.no_stream:
        with Spinner("思考中" if b.thinking_enabled else "生成中"):
            resp = client.chat(body, stream=False)
        show_completion(resp, b.model, ledger, show_reasoning=not args.hide_reasoning)
    else:
        stream_completion(client, body, b.model, show_reasoning=not args.hide_reasoning,
                          ledger=ledger)


def _load_messages(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, list) else data.get("messages", [])


# ---- json mode
def cmd_json(args):
    if "json" not in (args.prompt + (args.schema or "")).lower():
        notice("提示：JSON 模式下 prompt 中必须出现 json 字样并给出格式样例，已自动补充说明。")
        args.prompt += "\n\n请只输出合法的 JSON，不要包含任何解释或 Markdown 代码块。"
    if args.schema:
        args.prompt += "\n\nJSON Schema:\n" + args.schema
    args.json_mode = True
    args.no_stream = True
    client = make_client(args)
    b = make_builder(args)
    check_builder(b, args)
    msgs = []
    if args.system:
        msgs.append({"role": "system", "content": args.system})
    msgs.append({"role": "user", "content": args.prompt})
    body = b.chat(msgs, stream=False)
    body["response_format"] = {"type": "json_object"}
    with Spinner("生成 JSON"):
        resp = client.chat(body, stream=False)
    content = ((resp.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    fr = (resp.get("choices") or [{}])[0].get("finish_reason")
    if fr == "length":
        print_error("finish_reason=length：JSON 可能被截断，请增大 --max-tokens")
    if not content.strip():
        print_error("返回了空 content（JSON 模式的已知概率问题），建议修改 prompt 后重试")
    if args.raw:
        print(content)
    else:
        try:
            parsed = json.loads(content)
            print(json.dumps(parsed, ensure_ascii=False, indent=2))
        except json.JSONDecodeError:
            print_error("返回内容不是合法 JSON，原样输出：")
            print(content)
    if args.out and content:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(content)
        print_ok(f"已保存到 {args.out}")
    print_usage_line(_norm(resp.get("usage")), b.model)


# ---- fim / prefix
def cmd_fim(args):
    client = make_client(args, beta=True)
    b = make_builder(args)
    check_builder(b, args)
    body = {"model": b.model, "prompt": args.prompt,
            "max_tokens": int(args.max_tokens or 128)}
    if args.suffix:
        body["suffix"] = args.suffix
    body["echo"] = False
    with Spinner("FIM 补全中"):
        resp = client.completions(body)
    text = ((resp.get("choices") or [{}])[0].get("text")) or ""
    if args.code:
        print(args.prompt + text + (args.suffix or ""))
    else:
        print(c("── 补全结果 ──", C.GRAY))
        print(text)
    print_usage_line(_norm(resp.get("usage")), b.model)


def cmd_prefix(args):
    client = make_client(args, beta=True)
    b = make_builder(args)
    check_builder(b, args)
    msgs = []
    if args.system:
        msgs.append({"role": "system", "content": args.system})
    msgs.append({"role": "user", "content": args.prompt})
    last = {"role": "assistant", "content": args.prefix, "prefix": True}
    if args.reasoning_content:
        last["reasoning_content"] = args.reasoning_content
    msgs.append(last)
    body = b.chat(msgs, stream=False)
    body["stop"] = _parse_stop(args.stop) if args.stop else None
    if body["stop"] is None:
        body.pop("stop", None)
    with Spinner("续写中"):
        resp = client.chat(body, stream=False)
    text = ((resp.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    print(c("── 前缀 ──", C.GRAY))
    print(args.prefix, end="")
    print(c("── 续写 ──", C.GRAY))
    print(text)
    print_usage_line(_norm(resp.get("usage")), b.model)


# ---- responses API
def cmd_responses(args):
    client = make_client(args)
    b = make_builder(args)
    check_builder(b, args)
    inp = to_responses_input(args.prompt, args.image or [], args.file or []) if (args.image or args.file) else args.prompt
    body = b.responses(inp, instructions=args.system, stream=not args.no_stream)
    if args.raw:
        print(json.dumps(body, ensure_ascii=False, indent=2))
        return
    if args.no_stream:
        with Spinner("生成中"):
            resp = client.responses(body)
        for item in resp.get("output") or []:
            if item.get("type") == "message":
                for part in item.get("content") or []:
                    if part.get("type") == "output_text":
                        render_md(part.get("text") or "")
            from .usage import normalize_usage
        u = normalize_usage(resp.get("usage"), "responses") if resp.get("usage") else None
        print_usage_line(u, b.model)
        return
    # semantic event stream
    text_parts, final = [], None
    for ev in _responses_stream(client, body):
        t = ev.get("type")
        d = ev.get("delta")
        if t == "response.output_text.delta" and d:
            if args.show_events:
                print(c(f"[{t}] ", C.GRAY), end="")
            sys.stdout.write(d)
            sys.stdout.flush()
            text_parts.append(d)
        elif t in ("response.completed", "response.incomplete", "response.failed"):
            final = ev
            break
        elif args.show_events:
            seq = ev.get("sequence_number")
            print(c(f"[{seq}] {t}", C.GRAY))
    print()
    if final:
        resp = final.get("response") or {}
        from .usage import normalize_usage
        u = normalize_usage(resp.get("usage"), "responses") if resp.get("usage") else None
        print_usage_line(u, b.model)
        if final.get("type") == "response.failed":
            err = (resp.get("error") or {})
            print_error(f"响应失败: {err.get('message') or err}")
        elif final.get("type") == "response.incomplete":
            print_meta("响应被截断（response.incomplete）")


def _responses_stream(client, body):
    resp = client.request("POST", "/responses", body, stream=True)
    try:
        for ev_name, data in client.iter_sse(resp):
            try:
                obj = json.loads(data)
            except json.JSONDecodeError:
                continue
            if ev_name and "type" not in obj:
                obj["type"] = ev_name
            yield obj
    finally:
        resp.close()


# ---- anthropic API
def cmd_anthropic(args):
    client = make_client(args, anthropic=True)
    b = make_builder(args)
    check_builder(b, args)
    content = to_anthropic_content(args.prompt, args.image or [], args.file or [])
    msgs = [{"role": "user", "content": content}]
    body = b.anthropic(msgs, system=args.system, stream=not args.no_stream)
    if args.raw:
        print(json.dumps(body, ensure_ascii=False, indent=2))
        return
    if args.no_stream:
        with Spinner("生成中"):
            resp = client.anthropic_messages(body, stream=False)
        for block in resp.get("content") or []:
            if block.get("type") == "text":
                render_md(block.get("text") or "")
            elif block.get("type") == "thinking":
                if args.show_thinking:
                    print(c(block.get("thinking") or "", C.DIM))
        u = None
        if resp.get("usage"):
            u = {"prompt": resp["usage"].get("input_tokens", 0),
                 "hit": 0, "miss": resp["usage"].get("input_tokens", 0),
                 "completion": resp["usage"].get("output_tokens", 0),
                 "reasoning": 0,
                 "total": resp["usage"].get("input_tokens", 0) + resp["usage"].get("output_tokens", 0)}
        print_usage_line(u, b.model)
        return
    for ev in client.anthropic_messages(body, stream=True):
        t = ev.get("type")
        if t == "content_block_delta":
            d = ev.get("delta") or {}
            if d.get("type") == "text_delta":
                sys.stdout.write(d.get("text") or "")
                sys.stdout.flush()
            elif d.get("type") == "thinking_delta" and args.show_thinking:
                sys.stdout.write(c(d.get("thinking") or "", C.DIM))
        elif t == "message_start":
            pass
        elif t == "message_delta" and ev.get("usage"):
            print()
            print_meta(f"output_tokens={ev['usage'].get('output_tokens')}")
        elif t == "error":
            print_error(json.dumps(ev.get("error"), ensure_ascii=False))
    print()


# ---- usage / cost
def cmd_cost(args):
    """dsh cost <session.json>：读取 /save 的会话 + 同名 .usage.json 侧车，算费用。"""
    from . import session as SS
    path = args.session
    if not os.path.exists(path):
        print_error(f"文件不存在: {path}")
        raise SystemExit(2)
    messages = _load_messages(path)
    entries = _load_usage(path)
    model_override = getattr(args, "model", None)
    if model_override:
        model_override = P.canonical_model(model_override)
    if not entries:
        if messages:
            print_meta("该会话没有 .usage.json 侧车，费用无法精确计算。")
            print_meta("提示：/save 与 chat --save 现在会自动写 <会话>.usage.json；"
                       "老会话可用 dsh usage --tokens N 粗估。")
            return
        print_meta("会话为空")
        return
    led = UsageLedger()
    for e in entries:
        led.add(model_override or e.get("model") or "deepseek-flash", e.get("usage") or {})
    s = led.summary()
    if args.json:
        print(json.dumps({
            "session": path,
            "messages": len(messages),
            "requests": s["requests"],
            "tokens": s["tokens"],
            "cost": round(s["cost"], 8),
            "by_model": s["by_model"],
        }, ensure_ascii=False, indent=2))
        return
    rows = SS.cost_report(led)
    table(rows, ["model", "请求", "tokens", "费用"], right_align=(1, 2, 3))
    t = s["tokens"]
    print_meta(f"会话：{path}（{len(messages)} 条消息，{s['requests']} 次模型调用）")
    print_meta(f"输入 {t['prompt']:,}（命中 {t['hit']:,} / 未命中 {t['miss']:,}）"
               f" · 输出 {t['completion']:,}（思维链 {t['reasoning']:,}）")
    print_meta(f"费用按当前时段（{period_name()}）单价估算，仅供对账参考")


def cmd_usage(args):
    pnow = period_name()
    print(c(f"当前时段：{pnow}（北京时间，高峰 周一至周五 9-12 / 14-18，不含法定节假日）", C.BOLD))
    rows = [
        ["deepseek-flash", "0.02 / 0.04", "1 / 2", "4 / 8", "2500"],
        ["deepseek-v4-pro", "0.15 / 0.30", "4.5 / 9", "13.5 / 27", "500"],
    ]
    table(rows, ["model", "输入(缓存命中)", "输入(未命中)", "输出", "并发"],
          right_align=(1, 2, 3, 4))
    print_meta("单位：元 / 百万 tokens；每列写作 空闲 / 高峰")
    print_meta("Search 5 元/1k 次 · Fetch 5 元/1k 次（仅 200 且产生结果才计费）")
    print_meta("附赠余额优先扣减；缓存命中统计见 usage.prompt_cache_hit_tokens")
    if args.tokens:
        n = int(args.tokens)
        model = P.canonical_model(args.model)
        for label, u in (("全部未命中", {"hit": 0, "miss": n, "completion": 0}),
                         ("全部命中", {"hit": n, "miss": 0, "completion": 0}),
                         ("按 50% 命中", {"hit": n // 2, "miss": n - n // 2, "completion": 0})):
            co = cost(model, u)
            cp = cost(model, u, peak=True)
            print(f"  {label}: 空闲 ¥{co['total']:.6f} · 高峰 ¥{cp['total']:.6f}")


def cmd_native_usage(args):
    """Show reported usage for an arbitrary saved response file."""
    with open(args.file, encoding="utf-8") as f:
        data = json.load(f)
    kind = "responses" if "output" in data else "chat"
    from .usage import normalize_usage
    u = normalize_usage(data.get("usage"), kind)
    if not u:
        print_error("该文件中没有 usage")
        return
    print(fmt_usage(u, P.canonical_model(args.model)))


# ---- config
def cmd_config(args):
    cfg = load_config()
    if args.action == "path":
        print(CONFIG_PATH)
        return
    if args.action == "list":
        safe = dict(cfg)
        if "api_key" in safe:
            k = safe["api_key"]
            safe["api_key"] = k[:6] + "…" + k[-4:] if len(k) > 12 else "***"
        print(json.dumps(safe, ensure_ascii=False, indent=2))
        if not cfg:
            print_meta("（空配置；API Key 也可通过环境变量 DEEPSEEK_API_KEY 提供）")
        return
    if args.action == "get":
        v = cfg.get(args.key)
        if args.key == "api_key" and v:
            v = v[:6] + "…" + v[-4:]
        print(v if v is not None else "")
        return
    if args.action == "set":
        if not args.value:
            print_error("缺少 value")
            raise SystemExit(2)
        cfg[args.key] = _coerce(args.value)
        save_config(cfg)
        print_ok(f"已设置 {args.key}")
        return
    if args.action == "unset":
        cfg.pop(args.key, None)
        save_config(cfg)
        print_ok(f"已移除 {args.key}")
        return


def _coerce(v):
    if v in ("true", "false"):
        return v == "true"
    try:
        return int(v)
    except ValueError:
        pass
    try:
        return float(v)
    except ValueError:
        return v


# ---- doctor
# ---- speech: TTS / ASR
def _load_text(args):
    if getattr(args, "file", None):
        with open(args.file, encoding="utf-8") as f:
            text = f.read()
    elif getattr(args, "stdin", False):
        text = sys.stdin.read()
    else:
        text = " ".join(args.text or [])
    text = (text or "").strip()
    if not text:
        print_error("缺少要朗读的文本：dsh say \"你好\" / --file a.md / --stdin")
        raise SystemExit(2)
    return text


def _speech_client(args):
    client = make_client(args)
    voice = getattr(args, "voice", None) or cfg_get(args, "voice", "stella")
    if voice not in S.VOICES:
        print_error(f"voice_id 只能是 {', '.join(S.VOICES)}")
        raise SystemExit(2)
    return client, voice


def cmd_say(args):
    """整段合成 POST /v1/tools/tts。"""
    text = _load_text(args)
    chars = S.billed_chars(text)
    if chars > S.TTS_MAX_CHARS:
        print_error(f"文本 {chars} 计费字符，超过单次 10,000 上限（汉字按 2 计）")
        return
    client, voice = _speech_client(args)
    fmt = args.format
    out = args.out or ("dsh-tts.wav" if fmt == "wav" else "dsh-tts.pcm")
    audio = []
    state = {"n": 0}

    def on_audio(chunk):
        audio.append(chunk)
        state["n"] += len(chunk)
        sys.stderr.write("\r" + c(f"  合成中 {state['n'] / 1024:.0f} KB", C.GRAY))
        sys.stderr.flush()

    t0 = time.time()
    with Spinner("合成中"):
        blob = client.tts(text, voice_id=voice, format=fmt,
                          filter_markdown=not args.keep_markdown, on_audio=on_audio)
    sys.stderr.write("\r" + " " * 30 + "\r")
    elapsed = time.time() - t0
    if not blob:
        print_error("服务端没有返回音频")
        return
    with open(out, "wb") as f:
        f.write(blob)
    if fmt == "pcm" and not getattr(args, "no_wrap", False):
        wav = out[:-4] + ".wav" if out.endswith(".pcm") else out + ".wav"
        S.pcm_to_wav(out, wav, rate=24000)
        print_ok(f"PCM 已加 WAV 头：{wav}（24 kHz / 16 位 / 单声道）")
    secs = (len(blob) - 44) / 48000.0 if fmt == "wav" and len(blob) > 44 else 0
    print_ok(f"{out}  {len(blob)/1024:.0f} KB" + (f" · ≈{secs:.1f}s" if secs else "")
             + f" · {elapsed:.1f}s · {voice} · {fmt}")
    print_meta(f"计费 {chars} 字符 · ≈¥{S.tts_cost(text):.4f}（含 5 折）· "
               f"限时价刊例 ¥{S.tts_cost(text, discount=False):.4f}")
    if args.play:
        if S.play_wav(out if out.endswith(".wav") else out + ".wav"):
            print_meta("已交给本地播放器")
        else:
            print_meta(f"没有可用的播放器，文件在 {out}")


def cmd_tts_stream(args):
    """WebSocket 流式合成 wss:///v1/tools/tts。"""
    text = _load_text(args)
    client, voice = _speech_client(args)
    fmt = args.format
    out = args.out or ("dsh-tts.opus.bin" if fmt == "opus" else "dsh-tts-stream.wav")
    pcm_tmp = None
    if fmt == "pcm":
        pcm_tmp = out + ".pcm.tmp"

    chunks = [text[i:i + args.chunk] for i in range(0, len(text), args.chunk)]
    t0 = time.time()
    total = 0
    # 音频一律写临时文件，结束后按格式落成 wav 摘要，避免半途失败留下坏文件
    fd, tmp = tempfile.mkstemp(prefix="dsh-tts-ws-", suffix=".bin")
    os.close(fd)
    sizes = []
    try:
        with S.TTSStream(client.api_key, client.root, voice_id=voice, format=fmt,
                         filter_markdown=not args.keep_markdown) as st:
            with open(tmp, "wb") as sink:
                for i, chunk in enumerate(chunks):
                    st.send_text(chunk)
                    sys.stderr.write(f"\r{c(f'  发送 {i+1}/{len(chunks)} 段', C.GRAY)}")
                    sys.stderr.flush()
                st.finish_text()
                for frame in st.frames():
                    sink.write(frame)
                    total += len(frame)
                    sys.stderr.write(f"\r{c(f'  收到音频 {total/1024:.0f} KB', C.GRAY)}")
                    sys.stderr.flush()
            sizes = list(st.sizes)
            sys.stderr.write("\r" + " " * 34 + "\r")
        elapsed = time.time() - t0
        if fmt == "pcm":
            S.pcm_to_wav(tmp, out, rate=24000)
            print_ok(f"{out}  {total/1024:.0f} KB · ≈{total/48000:.1f}s 音频 · {elapsed:.1f}s 完成")
        elif fmt == "opus":
            os.replace(tmp, out)
            print_ok(f"{out}  {total/1024:.0f} KB 裸 Opus · {len(sizes)} 包")
            if not args.no_wrap:
                ogg = os.path.splitext(out)[0] + ".ogg"
                try:
                    S.opus_to_ogg(out, ogg, sizes=sizes)
                    print_ok(f"已封装 Ogg：{ogg}（可直接播放）")
                except RuntimeError as e:
                    print_meta(str(e))
        else:
            os.replace(tmp, out)
            print_ok(f"{out}  {total/1024:.0f} KB")
        print_meta(f"计费 {S.billed_chars(text)} 字符 · ≈¥{S.tts_cost(text):.4f}（含 5 折）")
        if args.play:
            played = S.play_wav(out if out.endswith(".wav") else out + ".wav")
            if not played:
                print_meta("没有可用的本地播放器，文件已保存")
    except RuntimeError as e:
        print_error(str(e))
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def cmd_asr(args):
    src = args.audio
    if not os.path.exists(src):
        print_error(f"文件不存在：{src}")
        return
    work, notes = src, []
    try:
        if args.fix:
            work, notes = S.fix_for_asr(src)
        else:
            kind = S.sniff_audio(src)
            size = os.path.getsize(src)
            info = S.ffprobe(src)
            secs = info.get("seconds") or 0
            if kind == "other":
                print_error(f"不是 16 位 PCM WAV 或 Ogg Opus（识别为 {info.get('format') or '未知'}）；"
                            "加 --fix 自动转码（需要 ffmpeg）")
                return
            if kind == "wav":
                ok, reason = S._wav_shape(src)
                if not ok:
                    print_error(f"WAV 规格不符：{reason}；加 --fix 自动转码")
                    return
            if size > S.ASR_MAX_BYTES:
                print_error(f"{size/1048576:.1f} MiB 超过 8 MiB；加 --fix 重新编码")
                return
            if secs > S.ASR_MAX_SECONDS:
                print_error(f"时长 {secs:.0f}s 超过 120s；加 --fix 自动截断")
                return
    except RuntimeError as e:
        print_error(str(e))
        return
    for n in notes:
        notice(n)
    client = make_client(args)
    t0 = time.time()
    with Spinner("识别中"):
        data = client.asr(work)
    text = (data.get("text") or "").strip()
    ms = data.get("duration_ms") or 0
    if args.json:
        print(json.dumps(data, ensure_ascii=False, indent=2))
        return
    if args.quiet:
        print(text)
    else:
        print(c(f"#{data.get('request_id') or '-'} · 音频 {ms/1000:.1f}s · 识别 {time.time()-t0:.1f}s", C.GRAY))
        print(rule())
        print(text or c("（空结果）", C.GRAY))
        print(rule())
        print_meta(f"计费 {max(1, round(ms/1000))}s · ≈¥{S.asr_cost(ms/1000):.5f}（含 5 折）")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
        print_meta(f"已写入 {args.out}")


def _session_last_answer(path):
    try:
        with open(path, encoding="utf-8") as f:
            msgs = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        print_error(f"读不了会话文件：{e}")
        return None
    if isinstance(msgs, dict):
        msgs = msgs.get("messages") or []
    for m in reversed(msgs):
        if m.get("role") == "assistant" and isinstance(m.get("content"), str) and m["content"].strip():
            return m["content"]
    return None


def cmd_read(args):
    """朗读上轮回答（会话文件）——REPL 内用 /read、/reading 更直接。"""
    if args.what == "reading":
        print_meta("「正在输出的内容」只能在 REPL 内使用：/reading（或 /live on 直接边说边读）")
        return
    if not args.session:
        print_meta("用法：dsh read last --session session.json（会话文件由 /save 或 chat --save 生成）")
        print_meta("REPL 内可直接用：/read 读上一轮回答，/reading 读当前正在输出的内容")
        return
    text = _session_last_answer(args.session)
    if not text:
        print_error("会话文件里没有 assistant 回答")
        return
    from .live import strip_for_speech
    voice = args.voice or cfg_get(args, "voice", "stella")
    ns = argparse.Namespace(text=[strip_for_speech(text)], file=None, stdin=False, voice=voice,
                            format="wav", out=args.out or "dsh-read.wav",
                            keep_markdown=False, play=True, json=False,
                            verbose=False, base_url=None)
    cmd_say(ns)


def cmd_voice(args):
    cfg = load_config()
    voice = cfg.get("voice") or "stella"
    if args.set:
        if args.set not in S.VOICES:
            print_error(f"voice_id 只能是 {', '.join(S.VOICES)}")
            return
        cfg["voice"] = args.set
        save_config(cfg)
        print_ok(f"默认音色已设为 {args.set}（{S.VOICES[args.set]}）")
        return
    print(c("TTS 音色", C.BOLD))
    for k, v in S.VOICES.items():
        mark = "●" if k == voice else " "
        print(f"  {c(mark, C.GREEN)} {k:<8} {v}")
    print_meta("切换：dsh voice --set tide  /  dsh say --voice tide \"...\"")
    print_meta("语种没有参数，按文本自动识别；不支持调速。")


def cmd_doctor(args):
    cfg = load_config()
    key = os.environ.get("DEEPSEEK_API_KEY") or cfg.get("api_key")
    print(c("DeepSeek Harness CLI 自检", C.BOLD))
    print(f"  python      : {sys.version.split()[0]}")
    print(f"  config      : {CONFIG_PATH}")
    print(f"  api key     : {'已配置 (' + ('env' if os.environ.get('DEEPSEEK_API_KEY') else 'config') + ')' if key else '缺失'}")
    print(f"  base url    : {cfg.get('base_url') or 'https://api.deepseek.com'}")
    print(f"  时段        : {period_name()}（北京时间）")
    checks = []
    if key:
        try:
            client = make_client(args)
            with Spinner("GET /models"):
                data = client.models()
            ids = [m.get("id") for m in data.get("data") or []]
            checks.append(("GET /models", True, ", ".join(ids)))
        except Exception as e:
            checks.append(("GET /models", False, str(e)))
        try:
            client = make_client(args)
            t0 = time.time()
            client.search("DeepSeek API", count=1)
            checks.append((f"POST /v1/tools/search", True, f"{time.time()-t0:.1f}s"))
        except Exception as e:
            checks.append(("POST /v1/tools/search", False, str(e)))
    checks.append(("ffmpeg", S.have_ffmpeg(),
                   "可用（asr --fix / tts opus 封装）" if S.have_ffmpeg()
                   else "未安装：apk add ffmpeg"))
    checks.append(("TTS 音色", True, " → ".join(f"{k}({v})" for k, v in S.VOICES.items())
                   + f" · 默认 {load_config().get('voice') or 'stella'}"))
    for name, ok, info in checks:
        print(f"  {'✓' if ok else '✗'} {name}  {c(info, C.GRAY)}")
    if not key:
        print_meta("设置 Key：export DEEPSEEK_API_KEY=sk-...  或  dsh config set api_key sk-...")


# ---------------------------------------------------------------- REPL
HELP = """
可用命令（REPL 内以 / 开头）
  /help                 显示本帮助
  /exit, /quit          退出
  /model [name]         查看或切换模型（deepseek-flash / deepseek-v4-pro）
  /effort [none|minimal|low|medium|high|xhigh|max|ultra]
                        思考强度（默认 high）；none 关闭思考模式
  /think on|off         思考模式开关
  /tools on|off         内置工具开关
  /shell on|off         是否允许 run_shell
  /yolo on|off          shell/写文件免审批
  /new                  清空上下文
  /history [n]          查看最近 n 条消息
  /undo                 回滚到上一轮之前（可连续回滚，上限 50 步）
  /cost                 分模型费用与 token 明细
  /compact [n]          把旧消息摘要成一段，只保留最近 n 条消息（默认 2）
  /save <path>          保存会话 JSON
  /load <path>          载入会话 JSON
  /image <path|url>     给下一条消息附加图片（可多次）
  /file <file-id>       给下一条消息附加 Files API 文件
  /img-clear            清空待附加图片/文件
  /say <text>           朗读文本（TTS 整段合成，写到当前目录）
  /read [last]          读出上一轮回答（TTS，边说边播）
  /reading              读出当前正在输出的内容（生成中也能用）
  /live on|off          边说边读：回答每成一句就朗读一句
  /stop                 立即停止朗读
  /safety on|off        内容安全审查 safety_check=high
  /title on|off         让服务端顺带生成会话标题
  /listen <path>        语音识别（ASR，自动转码 16k 单声道）
  /usage                本会话 token 与费用
  /search <query>       直接搜索（不进模型）
  /fetch <url>          直接抓取（不进模型）
  /models               列出远端模型
  /config               查看配置
  /system [text]        查看或设置 system 提示
  /memory [on|off|show|search <词>]
                        长期记忆目录（GLOBAL.md + 每日日志）
  /remember <内容>      追加一条到今日记忆日志
  /skills [on|off|show <name>]
                        技能目录（SKILL.md）列表 / 查看 / 开关注入
  /acp [on|off|status|prune <start> <end> <摘要>|decompress <bN>|search <词>|reset]
                        ACP-lite：模型驱动的上下文压缩（compress/decompress/
                        search_context/acp_status 工具 + 阈值 nudge）
  /!<command>           在工作区执行 shell 命令
"""


class _StreamView:
    """把 agent 的 reason/content 回调接到 Markdown 渲染 + 底部滚动区。"""

    def __init__(self, screen):
        from .mdterm import MdStream, set_color
        from .render import USE_COLOR
        set_color(USE_COLOR)
        self.screen = screen
        self.md = MdStream(self._on_line, self._on_partial,
                           width=max(screen.cols - 2, 20))
        self.in_reason = False
        self._rline = ""
        self._dirty = False      # 本轮是否写过内容

    # -- md callbacks ------------------------------------------------------
    def _on_line(self, text):
        self.screen.reset_partial()
        self.screen.write(text + "\n")

    def _on_partial(self, text):
        self.screen.set_partial(text)

    # -- agent callbacks ---------------------------------------------------
    def reason(self, chunk):
        if not self.in_reason:
            self.in_reason = True
            self._rline = ""
            self.screen.write("\n")
        self._rline += chunk
        while "\n" in self._rline:
            line, self._rline = self._rline.split("\n", 1)
            self._on_line("\033[2m" + line)
        self.screen.set_partial("\033[2m" + self._rline)

    def content_begin(self, had_reason=False):
        if self.in_reason:
            if self._rline:
                self._on_line("\033[2m" + self._rline)
                self._rline = ""
            self.in_reason = False
            self.screen.write("\n")
        elif self._dirty:
            self.screen.write("\n")
        self._dirty = True

    def content(self, chunk):
        self.md.feed(chunk)

    def block(self, text):
        """非流式：整段渲染。"""
        self.md.feed(text)
        self.md.flush()

    def finish(self):
        if self.in_reason and self._rline:
            self._on_line("\033[2m" + self._rline)
            self._rline = ""
        self.in_reason = False
        self.md.flush()
        self.screen.reset_partial()

    def end(self):
        """流式回答结束：先把 Markdown 残留的半行冲成正式行，再补一个空行。

        必须在这里 flush —— 若让 agent 的 print() 先把半行提交，随后的
        md.flush() 会把同一行再写一遍（尾行重复的 bug）。
        """
        self.finish()
        self.screen.write("\n")

    def reset(self):
        self.md = self.md.__class__(self._on_line, self._on_partial,
                                    width=max(self.screen.cols - 2, 20))
        self.in_reason = False
        self._rline = ""
        self._dirty = False


class Repl:
    def __init__(self, args):
        self.args = args
        self.client = make_client(args)
        ws = getattr(args, "workspace", None) or os.getcwd()
        self.registry = ToolRegistry(self.client, workspace=ws, allow_shell=True)
        self.registry.ask = self._ask_user
        self.registry.cfg = load_config()
        self.ledger = UsageLedger()
        self._base_system = getattr(args, "system", None) or _default_system(ws)
        self.memory_on = MEM.enabled(self.registry.cfg, args)
        self.skills_on = SKL.enabled(self.registry.cfg, args)
        self.acp_on = _acp_enabled(self.registry.cfg, args)
        self.system = self._build_system()
        self.messages = []
        self.pending_images = []
        self.pending_files = []
        self.use_tools = True
        self.allow_shell = True
        self.yolo = False
        self.model = cfg_get(args, "model", "deepseek-flash")
        pcts = self.registry.cfg.get("acp_pcts") if isinstance(self.registry.cfg, dict) else None
        self.acp = ACP.AcpSession(window=self._acp_window(),
                                  pcts=pcts if isinstance(pcts, dict) else None)
        self._register_acp_tools()
        self.effort = cfg_get(args, "effort", None)
        self.thinking = True
        self.want_title = bool(getattr(args, "title", False))
        self.safety = _safety_level(args) == "high"
        self.live = None            # 朗读中枢（懒创建）
        self.live_on = False        # /live on：边说边读
        self.last_answer = ""
        self.signals_ready = False
        self.screen = Screen(status=self._status_text, composer=self._composer)
        self.history = []
        self._view = None
        self._readline_setup()
        self.set_model_status()

    # ------------------------------------------------------------ chrome
    def _ctx_text(self):
        """状态行的上下文占用：按 messages 粗估 token / 模型窗口。"""
        from . import session as SS
        spec = P.MODELS.get(self.model) or {}
        win = spec.get("context_window") or 0
        if not win or not self.messages:
            return ""
        msgs = self.messages
        if getattr(self, "acp_on", False) and getattr(self, "acp", None) is not None:
            msgs = self.acp.ledger.surface(self.messages)
        toks = SS.estimate_tokens(msgs)
        pct = toks / win * 100
        label = f"ctx {pct:.0f}%" if pct >= 0.5 else "ctx 0%"
        if pct >= 80:
            label += "!"          # 该 /compact 了
        return label

    def _status_text(self):
        bits = [self.model]
        ctx = self._ctx_text()
        if ctx:
            bits.append(ctx)
        bits.append(f"effort={self.effort or 'high'}" if self.thinking else "非思考")
        if not self.use_tools:
            bits.append("tools=off")
        if self.yolo:
            bits.append("免审批")
        if getattr(self, "acp_on", False):
            n = len(self.acp.ledger)
            bits.append(f"acp×{n}" if n else "acp")
        bits.append(os.path.basename(self.registry.workspace) or "/")
        return " · ".join(bits)

    def _composer(self):
        """输入框上方那行：有附件或状态提示时显示。"""
        bits = []
        if self.pending_images:
            bits.append(f"📎 {len(self.pending_images)} 张图片待发送")
        if self.pending_files:
            bits.append(f"📄 {len(self.pending_files)} 个文件待发送")
        if getattr(self.args, "no_stream", False):
            bits.append("非流式")
        return " · ".join(bits) or None

    def _build_system(self):
        text = _compose_system(self.registry.workspace, self.args, base=self._base_system,
                               memory_on=self.memory_on, skills_on=self.skills_on)
        if getattr(self, "acp_on", False):
            text = text.rstrip() + "\n\n" + ACP.ACP_SYSTEM_HINT
        rem = _reminder_cfg(self.args)
        if rem is not None:
            text = CB.inject_into_system(text, location=rem["location"])
        return text

    def _refresh_system(self):
        """记忆/技能开关变了：重算 system，并同步 messages 里那条 system。"""
        self.system = self._build_system()
        if self.messages and self.messages[0].get("role") == "system":
            self.messages[0]["content"] = self.system

    def set_model_status(self):
        set_status(self._status_text())

    def _readline_setup(self):
        try:
            import readline
            hist = os.path.expanduser("~/.dsh_history")
            try:
                readline.read_history_file(hist)
            except OSError:
                pass
            readline.set_history_length(1000)
            self._hist = hist
            readline.parse_and_bind("set editing-mode emacs")
        except Exception:
            self._hist = None

    # ------------------------------------------------------------ builder
    def builder(self):
        tools = None
        if self.use_tools:
            self.registry.allow_shell = self.allow_shell
            tools = self.registry.specs()
        return P.RequestBuilder(
            model=self.model, stream=not getattr(self.args, "no_stream", False),
            effort=self.effort if self.thinking else "none",
            thinking="enabled" if self.thinking else "disabled",
            max_tokens=getattr(self.args, "max_tokens", None),
            temperature=getattr(self.args, "temperature", None),
            tools=tools,
            strict=getattr(self.args, "strict", False),
            safety_check=_safety_level(self.args),
            title_enabled=self.want_title,
            user_id=cfg_get(self.args, "user_id", None))

    # ------------------------------------------------------------ run loop
    def run(self):
        if self.screen.attach():
            bind_screen(self.screen)
        banner(__version__, self.model,
               self.effort or "high", self.thinking,
               self.registry.workspace)
        while True:
            try:
                line = self.screen.input("› ", history=self.history)
                sys.stdout.write("\n")
                print(c("› ", C.CYAN, C.BOLD) + line)
            except KeyboardInterrupt:
                print()
                continue
            except EOFError:
                print()
                break
            line = line.strip()
            if not line:
                continue
            if line.startswith("/"):
                done = self.command(line)
                self.set_model_status()
                if done:
                    break
                continue
            if line.startswith("!"):
                self.shell(line[1:])
                continue
            self.turn(line)
        self._save_history()
        self.screen.detach()
        print(c("再见。", C.GRAY))

    def _save_history(self):
        if self._hist:
            try:
                import readline
                readline.write_history_file(self._hist)
            except Exception:
                pass

    # ------------------------------------------------------------ turn
    def _ensure_live(self):
        """懒创建朗读中枢：只有用到语音才建线程与播放器。"""
        if self.live is None:
            from . import live as LV
            voice = cfg_get(self.args, "voice", "stella")
            self.live = LV.Live(self.client.api_key, self.client.root, voice=voice)
            if self.live.player is None:
                notice("没有可用的本地播放器：朗读会静默（装 ffmpeg 即可获得 ffplay）")
        self.live.voice = cfg_get(self.args, "voice", "stella")
        return self.live

    def _pre_turn_speech(self):
        """生成中按 Ctrl-C 时打断朗读而非退出对话。"""
        if self.signals_ready or not sys.stdout.isatty():
            return
        import signal

        def handler(signum, frame):
            if self.live is not None and self.live.state != "idle":
                self.live.stop_speaking()
                sys.stderr.write(c("\n⏹ 已停止朗读（Ctrl-C 再按一次可中断生成）\n", C.GRAY))
                return
            raise KeyboardInterrupt
        old = signal.signal(signal.SIGINT, handler)
        self._old_sigint = old
        self.signals_ready = True

    def turn(self, text):
        content = text
        if self.pending_images or self.pending_files:
            try:
                content = build_user_content(text, self.pending_images, self.pending_files)
                check_request_limits(content)
            except (ValueError, FileNotFoundError) as e:
                print_error(str(e))
                return
            self.pending_images, self.pending_files = [], []
        # /undo 检查点：每轮发送前快照一次（含 system 消息与附件占位）
        try:
            from . import session as SS
            meta = {"acp": self.acp.ledger.to_list()} if self.acp_on else None
            SS.push_checkpoint(self.messages, text, meta=meta)
        except Exception:
            pass
        b = self.builder()
        errs = b.validate()
        if errs:
            for e in errs:
                print_error(e)
            return
        live = None
        if self.live_on:
            live = self._ensure_live()
            live.begin_turn()
            self._pre_turn_speech()

        def on_delta(piece):
            if live is not None:
                live.feed(piece)
                live.flush_sentences()

        if self.acp_on:
            self.acp.new_turn()
        agent = Agent(self.client, b, self.registry, messages=self.messages,
                      stream=b.stream, max_rounds=getattr(self.args, "max_rounds", 25),
                      system=self.system, auto_approve=self.yolo,
                      approve=self._approve, speech=on_delta if self.live_on else None,
                      reminder=_reminder_cfg(self.args),
                      display=self._display(),
                      nudge=self._acp_nudge if self.acp_on else None)
        self.screen.begin_stream("思考中…")
        print()
        if self.signals_ready:
            import signal
            signal.signal(signal.SIGINT, signal.default_int_handler)
        try:
            res = agent.run(content=content)
        except KeyboardInterrupt:
            if live is not None:
                live.stop_speaking()
            notice("已中断。")
            res = {"content": "", "rounds": 0}
        if self._view is not None:
            self._view.finish()
            self._view.reset()
        self.screen.end_stream()
        self.last_answer = (res or {}).get("content") or ""
        if live is not None:
            live.end_turn()
        if res.get("title"):
            _print_title(res["title"])
            self.last_title = res["title"]
        if res.get("refusal"):
            print_error(CB.REFUSAL_HINT)
            print_meta("↑ 上面这段是拒答内容，正式展示前请替换成你自己的拒答文案。")
        if res.get("usage"):
            self.ledger.add(self.model, res["usage"])
            print_usage_line(res["usage"], self.model)
            st = CB.safety_tokens(res.get("usage"))
            if st:
                print_meta(f"其中安全审核 {st} 输出 Token（计入输出计费）")
        if res.get("rounds", 0) > 1:
            print_meta(f"{res['rounds']} 轮模型调用 · 上下文 {len(self.messages)} 条消息")

    def _display(self):
        if not self.screen.active:
            self._view = None
            return {"write": self.screen.write, "phase": self.screen.busy,
                    "tokens": self.screen.tokens}
        if getattr(self, "_view", None) is None:
            self._view = _StreamView(self.screen)
            self._view.screen = self.screen
        self._view.screen = self.screen
        self._view.reset()
        return {"write": self.screen.write, "phase": self.screen.busy,
                "tokens": self.screen.tokens,
                "reason": self._view.reason, "content": self._view.content,
                "content_begin": self._view.content_begin, "block": self._view.block,
                "stream_end": self._view.end}

    def _last_assistant(self):
        for m in reversed(self.messages):
            if m.get("role") == "system":
                continue
            if m.get("role") == "assistant" and isinstance(m.get("content"), str) \
                    and m["content"].strip():
                return m["content"]
        return ""

    def _approve(self, name, args):
        if not self.screen.active:
            from .tools import approval_prompt
            ok, always = approval_prompt(name, args)
            if always:
                self.yolo = True
            return ok, False
        shown = json.dumps(args, ensure_ascii=False)
        self.screen.write(f"\n\033[33m⚠ 需要审批：{name}\033[0m\n  {shown[:800]}\n")
        try:
            ans = self.screen.input("  执行? [y/N/a] ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            return False, False
        always = ans in ("a", "always")
        if always:
            self.yolo = True
            self.set_model_status()
        ok = always or ans in ("y", "yes")
        self.screen.write(c(("✓ 允许" if ok else "✗ 已拒绝") + "\n", C.GREEN if ok else C.RED))
        return ok, False

    def _ask_user(self, question, options=None):
        """ask_user 工具的实现：在终端里问用户，等一行回答。"""
        if not self.screen.active:
            from .tools import stdin_ask
            return stdin_ask(question, options)
        opts = [str(o) for o in (options or [])]
        self.screen.write("\n" + c("❓ " + str(question), C.YELLOW) + "\n")
        for i, o in enumerate(opts, 1):
            self.screen.write(f"  {i}. {o}\n")
        try:
            ans = self.screen.input("  回答› ").strip()
        except (EOFError, KeyboardInterrupt):
            return "（用户没有回答）"
        if not ans:
            return "（用户直接回车，未作答）"
        if ans.isdigit() and 1 <= int(ans) <= len(opts):
            return f"{ans}. {opts[int(ans) - 1]}"
        return ans

    def shell(self, cmd):
        import subprocess
        try:
            proc = subprocess.run(cmd, shell=True, cwd=self.registry.workspace)
            if proc.returncode != 0:
                print_meta(f"exit={proc.returncode}")
        except Exception as e:
            print_error(str(e))

    # ------------------------------------------------------- session tools
    def show_cost(self):
        """分模型费用明细：/cost，数据来自本会话的 UsageLedger。"""
        from . import session as SS
        s = self.ledger.summary()
        if not s["requests"]:
            print_meta("本会话还没有用量（/usage 看总览）")
            return
        rows = SS.cost_report(self.ledger)
        table(rows, ["model", "请求", "tokens", "费用"], right_align=(1, 2, 3))
        t = s["tokens"]
        print_meta(f"输入 {t['prompt']:,}（缓存命中 {t['hit']:,} / 未命中 {t['miss']:,}）"
                   f" · 输出 {t['completion']:,}（思维链 {t['reasoning']:,}）")
        print_meta("单价按北京时间区分空闲/高峰；每次调用按当时时段计费")

    def undo(self, rest):
        """回滚到上一轮之前。rest 为数字时连续回滚 n 步。"""
        from . import session as SS
        steps = 1
        if rest.strip().isdigit():
            steps = max(1, int(rest.strip()))
        data = SS.load_checkpoints()
        if not data:
            print_meta("没有可回滚的检查点（每轮发送前会自动保存）")
            return
        restored = None
        for _ in range(steps):
            item = SS.pop_checkpoint()
            if item is None:
                break
            restored = item
        if restored is None:
            print_meta("没有可回滚的检查点")
            return
        self.messages = restored.get("messages") or []
        self.pending_images, self.pending_files = [], []
        meta = restored.get("meta") or {}
        if "acp" in meta:
            self.acp.ledger = ACP.Ledger(meta.get("acp") or [])
            self.set_model_status()
        left = len(SS.load_checkpoints())
        said = (restored.get("text") or "").replace("\n", " ")
        print_ok(f"已回滚到「{said[:60]}」之前的 {len(self.messages)} 条消息（剩余 {left} 个检查点）")

    def compact(self, rest):
        """把较早的消息摘要成一段，只保留最近 n 条 user/assistant。"""
        from . import session as SS
        keep = 2
        if rest.strip().isdigit():
            keep = max(1, int(rest.strip()))
        system, head, tail = SS.compact_messages(self.messages, keep_tail=keep)
        if not head:
            n_user = sum(1 for m in self.messages if m.get("role") == "user")
            print_meta(f"消息太少，无需压缩：现有 {n_user} 条 user 消息，"
                       f"要保留最近 {keep} 条至少需要 {keep + 1} 条")
            return
        before = SS.estimate_tokens(self.messages)
        text = SS.transcript_for_summary(head)
        if not text.strip():
            print_meta("待压缩的消息没有文本内容")
            return
        msgs = []
        sys_txt = "\n".join(str(m.get("content") or "") for m in system) or None
        if sys_txt:
            msgs.append({"role": "system", "content": sys_txt})
        msgs.append({"role": "user", "content": text})
        msgs.append({"role": "user", "content": SS.COMPACT_PROMPT})
        try:
            b = self.builder()
            b.tools = None
            body = b.chat(msgs, stream=False)
            with Spinner("压缩上下文中"):
                resp = self.client.chat(body, stream=False)
        except (APIError, ValueError) as e:
            print_error(f"压缩失败：{e}")
            return
        msg = ((resp.get("choices") or [{}])[0].get("message") or {})
        summary = (msg.get("content") or "").strip()
        if not summary:
            print_error("模型没有返回摘要，上下文保持不变")
            return
        usage = _norm(resp.get("usage"))
        if usage:
            self.ledger.add(b.model, usage)
        SS.push_checkpoint(self.messages, "/compact",
                           meta={"acp": self.acp.ledger.to_list()} if self.acp else None)
        had_blocks = len(self.acp.ledger)
        if had_blocks:
            self.acp.ledger.clear()      # 旧的块坐标随 messages 重写失效
        self.messages = SS.rebuild_after_compact(system, summary, tail)
        after = SS.estimate_tokens(self.messages)
        if had_blocks:
            print_meta(f"（清空了 {had_blocks} 个 ACP 块——消息序号已重排；/undo 可回退）")
        print_ok(f"上下文已压缩：{len(head)} 条旧消息 → 1 段摘要"
                 f"（保留 {len(tail)} 条），约 {before:,} → {after:,} tokens")
        print_meta("── 摘要 ──")
        render_md(summary)

    # ------------------------------------------------------------------ ACP
    def _acp_window(self):
        cfg = self.registry.cfg or {}
        w = cfg.get("acp_window")
        try:
            if w:
                return int(w)
        except (TypeError, ValueError):
            pass
        return ACP.window_for(self.model)

    def _register_acp_tools(self):
        h = self.registry.handlers
        h["compress"] = self._acp_tool_compress
        h["decompress"] = self._acp_tool_decompress
        h["search_context"] = self._acp_tool_search
        h["acp_status"] = self._acp_tool_status
        if not isinstance(getattr(self.registry, "extra_specs", None), dict):
            self.registry.extra_specs = {}
        self._sync_acp_tools()

    def _sync_acp_tools(self):
        specs = self.registry.extra_specs if isinstance(getattr(self.registry, "extra_specs", None), dict) else {}
        for sch in ACP.ACP_SCHEMAS:
            name = sch["function"]["name"]
            if self.acp_on:
                specs[name] = sch
            else:
                specs.pop(name, None)
        self.registry.extra_specs = specs

    def _acp_nudge(self, messages):
        if not self.acp_on:
            return None
        return self.acp.nudge(messages)

    def _acp_tool_compress(self, start, end, summary):
        if not self.acp_on:
            return "ERROR: ACP 未开启（/acp on 打开）"
        summary = str(summary or "").strip()
        if not summary:
            return "ERROR: summary 不能为空：请写下你自己写的压缩摘要"
        try:
            s, e = ACP.validate_range(self.messages, start, end, self.acp.ledger)
        except ValueError as err:
            return f"ERROR: {err}"
        before = ACP.estimate_tokens(self.acp.ledger.surface(self.messages))
        blk = self.acp.ledger.add(s, e, summary)
        after = ACP.estimate_tokens(self.acp.ledger.surface(self.messages))
        blk["tokens_saved"] = max(before - after, 0)
        self.set_model_status()
        return (f"已压缩 {blk['id']}：m{s}–m{e}（{e - s + 1} 条消息 → 摘要 {len(summary)} 字，"
                f"约省 {blk['tokens_saved']:,} tokens；当前上下文≈{after:,} tokens）。"
                f"原文保留，可 decompress({blk['id']}) 恢复、search_context 检索。")

    def _acp_tool_decompress(self, id, offset=0, limit=7000):
        blk = self.acp.ledger.find(id)
        if not blk:
            return f"ERROR: 没有块 {id}（acp_status 查看块账本；decompress 接受 bN 或数字）"
        return ACP.render_block(self.messages, blk, offset=offset, limit=limit)

    def _acp_tool_search(self, query, limit=10):
        try:
            hits = ACP.search_blocks(self.messages, self.acp.ledger, query,
                                     limit=max(1, min(int(limit or 10), 50)))
        except ValueError as e:
            return f"ERROR: {e}"
        return ACP.format_hits(hits)

    def _acp_tool_status(self):
        return self.acp.status_text(self.messages, model=self.model)

    def cmd_acp(self, rest):
        val = rest.strip()
        low = val.lower()
        parts = val.split(None, 3)
        sub = parts[0].lower() if parts else ""
        if low in ("on", "1", "true"):
            self.acp_on = True
            self.acp.set_window(self._acp_window())
            self._sync_acp_tools()
            self._refresh_system()
            self.set_model_status()
            print_ok(f"ACP 已开启（窗口 {self.acp.window:,} tokens）：模型可用 "
                     "compress / decompress / search_context / acp_status")
            print_meta("harness 只按阈值给 nudge 提示，不会自动压缩")
        elif low in ("off", "0", "false"):
            self.acp_on = False
            self._sync_acp_tools()
            self._refresh_system()
            self.set_model_status()
            n = len(self.acp.ledger)
            print_ok("ACP 已关闭" + (f"（已有 {n} 个压缩块保留在账本里，/acp status 可看）" if n else ""))
        elif low in ("reset", "clear"):
            n = len(self.acp.ledger)
            self.acp.ledger.clear()
            self.set_model_status()
            print_ok(f"已清空块账本（{n} 个块）——所有原文重新可见")
        elif sub == "prune":
            if len(parts) >= 4:
                print(self._acp_tool_compress(parts[1], parts[2], parts[3]))
            else:
                print_meta("用法：/acp prune <start> <end> <摘要>  （序号 mN 见 /acp status）")
        elif sub == "decompress":
            if len(parts) >= 2:
                print(self._acp_tool_decompress(parts[1],
                                                parts[2] if len(parts) > 2 else 0))
            else:
                print_meta("用法：/acp decompress <bN>")
        elif sub == "search":
            q = val[len("search"):].strip()
            print(self._acp_tool_search(q) if q else "用法：/acp search <关键词>")
        else:
            print(self.acp.status_text(self.messages, model=self.model))
            if not self.acp_on:
                print_meta("ACP 当前：关（/acp on 打开）")

    # ------------------------------------------------------ memory / skills
    def cmd_memory(self, rest):
        val = rest.strip()
        low = val.lower()
        cfg = self.registry.cfg or load_config()
        if low in ("on", "1", "true"):
            self.memory_on = True
            self._refresh_system()
            print_ok("记忆注入已开启")
        elif low in ("off", "0", "false"):
            self.memory_on = False
            self._refresh_system()
            print_ok("记忆注入已关闭（工具 memory_write / memory_get 仍可用）")
        elif low in ("show", "global"):
            g = os.path.join(MEM.memory_dir(cfg), "GLOBAL.md")
            try:
                with open(g, encoding="utf-8") as f:
                    print(f.read())
            except OSError:
                print_meta(f"还没有 GLOBAL.md（{g}）")
        elif low.startswith("search "):
            try:
                hits = MEM.search(val[7:].strip(), cfg=cfg)
                print(MEM.format_hits(hits))
            except ValueError as e:
                print_error(str(e))
        else:
            st = MEM.status(cfg)
            print_ok(f"记忆注入：{'开' if self.memory_on else '关'} · 目录 {st['dir']}")
            print_meta(f"GLOBAL.md {st['global_size']:,} 字节 · 今日 {st['today']} "
                       f"{st['today_size']:,} 字节 · 共 {len(st['files'])} 个文件")
            print_meta("用法：/memory on|off · /memory show · /memory search <词> · /remember <内容>")

    def cmd_skills(self, cmd, rest):
        val = rest.strip()
        low = val.lower()
        cfg = self.registry.cfg or load_config()
        ws = self.registry.workspace
        if low in ("on", "1", "true"):
            self.skills_on = True
            self._refresh_system()
            print_ok("技能索引已开启")
        elif low in ("off", "0", "false"):
            self.skills_on = False
            self._refresh_system()
            print_ok("技能索引已关闭（load_skill 工具仍可用）")
        elif cmd == "skill" and val or low.startswith("show "):
            name = val[5:].strip() if low.startswith("show ") else val
            try:
                info = SKL.load_skill(name, cfg=cfg, workspace=ws)
            except ValueError as e:
                print_error(str(e))
                return
            print_meta(f"# {info['name']} · {info['path']}")
            render_md(info["body"])
        else:
            skills = SKL.list_skills(cfg, workspace=ws)
            print_ok(f"技能索引：{'开' if self.skills_on else '关'} · {len(skills)} 个技能")
            if not skills:
                print_meta("目录：" + ", ".join(SKL.skill_dirs(cfg, ws) or ["（无）"]))
                print_meta("放一个 <name>/SKILL.md（带 name/description frontmatter）即可")
            for sk in skills:
                desc = sk["description"] or ""
                print(f"  {c(sk['name'], C.CYAN)}  {desc[:100]}")
            print_meta("用法：/skills on|off · /skills show <name>")

    # ------------------------------------------------------------ commands
    def command(self, line):
        parts = line[1:].split(None, 1)
        cmd = parts[0].lower() if parts else ""
        rest = parts[1].strip() if len(parts) > 1 else ""
        if cmd in ("exit", "quit", "q"):
            return True
        if cmd in ("help", "h", "?"):
            print(HELP)
        elif cmd == "model":
            if rest:
                self.model = P.canonical_model(rest)
                cfg = load_config()
                cfg["model"] = self.model
                save_config(cfg)
            spec = P.MODELS.get(self.model, {})
            print_ok(f"模型: {self.model} ({spec.get('name','?')}) · "
                     f"上下文 {spec.get('context_window','?')} · 视觉 "
                     f"{'支持' if spec.get('vision') else '不支持'}")
        elif cmd == "effort":
            if rest:
                try:
                    val = P.map_effort(rest)
                except ValueError as e:
                    print_error(str(e))
                    return False
                if val == "none":
                    self.thinking = False
                else:
                    self.thinking = True
                    self.effort = val
                    cfg = load_config()
                    cfg["effort"] = self.effort
                    save_config(cfg)
                self.set_model_status()
            cur = self.effort or P.DEFAULT_EFFORT if self.thinking else "none"
            print_ok(f"思考={'开' if self.thinking else '关'} · effort={cur}")
            print_meta("可选：" + " / ".join(["none"] + P.EFFORT_LEVELS))
        elif cmd == "think":
            self.thinking = rest.lower() not in ("off", "0", "false")
            print_ok(f"思考模式 {'开' if self.thinking else '关'}")
        elif cmd == "tools":
            self.use_tools = rest.lower() not in ("off", "0", "false")
            print_ok(f"内置工具 {'开' if self.use_tools else '关'}")
        elif cmd == "shell":
            self.allow_shell = rest.lower() not in ("off", "0", "false")
            if not self.allow_shell:
                self.registry.handlers.pop("run_shell", None)
            else:
                self.registry.handlers.setdefault("run_shell", self.registry._run_shell)
            print_ok(f"run_shell {'允许' if self.allow_shell else '禁止'}")
        elif cmd == "yolo":
            self.yolo = rest.lower() not in ("off", "0", "false")
            print_ok(f"免审批 {'开（危险）' if self.yolo else '关'}")
        elif cmd == "new":
            self.messages = []
            self.pending_images, self.pending_files = [], []
            self.acp.ledger.clear()
            self.set_model_status()
            print_ok("上下文已清空")
        elif cmd == "history":
            n = int(rest) if rest.isdigit() else 10
            for m in self.messages[-n:]:
                role = m.get("role")
                body = P.text_of(m.get("content"))
                extra = ""
                if m.get("reasoning_content"):
                    extra += c(" [reasoning]", C.GRAY)
                if m.get("tool_calls"):
                    extra += c(f" [tool_calls×{len(m['tool_calls'])}]", C.GRAY)
                print(c(f"{role}: ", C.CYAN) + body[:300].replace("\n", " ⏎ ") + extra)
        elif cmd == "save":
            if not rest:
                rest = time.strftime("dsh-session-%Y%m%d-%H%M%S.json")
            _save_messages(self.messages, rest, ledger=self.ledger,
                           acp_blocks=self.acp.ledger.to_list())
            print_ok(f"已保存 {len(self.messages)} 条消息到 {rest}")
        elif cmd == "load":
            try:
                self.messages = _load_messages(rest)
                self.acp.ledger = ACP.Ledger(_load_acp(rest))
                self.set_model_status()
                note = f"（含 {len(self.acp.ledger)} 个 ACP 压缩块）" if len(self.acp.ledger) else ""
                print_ok(f"已载入 {len(self.messages)} 条消息{note}")
            except Exception as e:
                print_error(str(e))
        elif cmd == "image":
            if rest:
                self.pending_images.append(rest)
                print_ok(f"待附加图片: {rest}（共 {len(self.pending_images)}）")
            else:
                print_meta("用法: /image <本地路径|http(s)://...|file-api-...>")
        elif cmd == "file":
            if rest:
                self.pending_files.append(rest)
                print_ok(f"待附加文件: {rest}")
        elif cmd == "img-clear":
            self.pending_images, self.pending_files = [], []
            print_ok("已清空待附加内容")
        elif cmd == "usage":
            s = self.ledger.summary()
            t = s["tokens"]
            print(c(f"请求 {s['requests']} 次", C.BOLD))
            print(f"  输入 {t['prompt']:,}（命中 {t['hit']:,} / 未命中 {t['miss']:,}）")
            print(f"  输出 {t['completion']:,}（思维链 {t['reasoning']:,}）")
            print(f"  合计 {t['total']:,} tokens ≈ ¥{s['cost']:.6f}")
            for m, v in s["by_model"].items():
                print_meta(f"  {m}: {v['requests']} 次 · {v['total']:,} tokens · ¥{v['cost']:.6f}")
        elif cmd == "cost":
            self.show_cost()
        elif cmd == "undo":
            self.undo(rest)
        elif cmd == "compact":
            self.compact(rest)
        elif cmd == "acp":
            self.cmd_acp(rest)
        elif cmd == "search":
            if not rest:
                print_meta("用法: /search <query>")
            else:
                a = argparse.Namespace(query=rest, count=8, need_content=False,
                                       ori_question=None, localization=None, json=False,
                                       verbose=False, base_url=None, model=None, effort=None)
                try:
                    cmd_search(a)
                except APIError as e:
                    print_error(str(e))
        elif cmd == "fetch":
            if rest:
                a = argparse.Namespace(url=rest, json=False, out=None, limit=6000,
                                       verbose=False, base_url=None)
                try:
                    cmd_fetch(a)
                except APIError as e:
                    print_error(str(e))
        elif cmd == "say":
            try:
                cmd_say(argparse.Namespace(text=rest.split() if rest else [], file=None,
                                           stdin=False, voice=None, format="wav",
                                           out=None, keep_markdown=False, play=False,
                                           json=False, verbose=False, base_url=None))
            except (APIError, RuntimeError) as e:
                print_error(str(e))
        elif cmd in ("read", "reading", "speak-last"):
            # /read [last|reading] —— 读出上轮回答 / 正在输出的内容
            live = self._ensure_live()
            if cmd == "reading" or rest.strip() in ("reading", "now", "current"):
                text = live.current_text() or ""
                is_last = False
            else:
                text = self.last_answer or (self._last_assistant() or "")
                is_last = True
            if not text.strip():
                print_meta("没有可朗读的内容：先让模型回答一轮，或 /live on 后边生成边读")
            else:
                from . import live as LV
                live.begin_turn()
                live.transcript = [text]
                live.utterances, live.spoken_len = [], 0
                live.flush_sentences(min_len=6)
                live.end_turn()
                state = "正在输出" if not is_last else "上一轮回答"
                print_ok(f"开始朗读{state}（{len(LV.strip_for_speech(text))} 字符）"
                         f"——Ctrl-C 可停止")
        elif cmd == "stop":
            if self.live is not None:
                self.live.stop_speaking()
            print_ok("已停止朗读")
        elif cmd == "live":
            val = rest.strip().lower()
            if val in ("on", "1", "true"):
                self._ensure_live()
                self.live_on = True
                print_ok("边说边读已开启：回答每成一句就朗读一句（/live off 关闭）")
            elif val in ("off", "0", "false"):
                self.live_on = False
                if self.live is not None:
                    self.live.stop_speaking()
                print_ok("边说边读已关闭")
            else:
                print_meta(f"边说边读：{'开' if self.live_on else '关'}"
                           f" · 播放器：{'有' if self.live and self.live.player else '无'}")
                print_meta("用法：/live on|off")
        elif cmd == "listen":
            if not rest:
                print_meta("用法: /listen <音频路径>（先按 16k 单声道 WAV 转码）")
            else:
                try:
                    cmd_asr(argparse.Namespace(audio=rest, fix=True, out=None, quiet=False,
                                               json=False, verbose=False, base_url=None))
                except APIError as e:
                    print_error(str(e))
        elif cmd == "models":
            try:
                cmd_models(argparse.Namespace(json=False, verbose=False, base_url=None,
                                              model=None, effort=None))
            except APIError as e:
                print_error(str(e))
        elif cmd == "safety":
            if rest.strip() in ("on", "1", "true"):
                setattr(self.args, "review", True)
                self.safety = True
                print_ok("内容安全审查已开启（safety_check=high，输入输出都会被审核）")
            elif rest.strip() in ("off", "0", "false"):
                setattr(self.args, "review", False)
                setattr(self.args, "no_safety", True)
                self.safety = False
                print_ok("内容安全审查已关闭")
            else:
                print_meta(f"内容安全审查：{'开' if self.safety else '关'}"
                           "（开启后响应可能以 refusal 结束，审核 Token 计入输出计费）")
        elif cmd == "title":
            val = rest.strip().lower()
            if val in ("on", "1", "true"):
                self.want_title = True
                print_ok("会话标题已开启（第一次请求拿标题后建议关闭，省一次生成）")
            elif val in ("off", "0", "false"):
                self.want_title = False
                print_ok("会话标题已关闭")
            else:
                print_meta(f"会话标题：{'开' if self.want_title else '关'}")
        elif cmd == "config":
            cmd_config(argparse.Namespace(action="list"))
        elif cmd == "memory":
            self.cmd_memory(rest)
        elif cmd == "remember":
            if not rest:
                print_meta("用法: /remember <要记住的内容>")
            else:
                try:
                    path, n = MEM.write(rest, cfg=self.registry.cfg)
                    self._refresh_system()
                    print_ok(f"已记住（{n} 字）→ {path}")
                except (OSError, ValueError) as e:
                    print_error(str(e))
        elif cmd in ("skills", "skill"):
            self.cmd_skills(cmd, rest)
        elif cmd == "system":
            if rest:
                self._base_system = rest
                self._refresh_system()
                if self.messages and self.messages[0].get("role") == "system":
                    self.messages[0]["content"] = self.system
                print_ok("system 提示已更新")
            else:
                print(self.system)
        else:
            print_meta(f"未知命令 /{cmd}，输入 /help 查看")
        return False


# ---------------------------------------------------------------- argparse
def build_parser():
    p = argparse.ArgumentParser(
        prog="dsh", description="DeepSeek Harness CLI — 对齐 api-docs.deepseek.com 的 Agent CLI",
        argument_default=argparse.SUPPRESS,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="示例:\n"
               "  dsh                             进入交互模式\n"
               "  dsh chat \"总结这个仓库\"          单次 Agent 调用\n"
               "  dsh search \"DeepSeek V4 site:github.com\" --need-content\n"
               "  dsh fetch https://example.com --out page.md\n"
               "  dsh files upload image.png\n"
               "  dsh fim \"def fib(a):\" --suffix \"    return fib(a-1)+fib(a-2)\"\n"
               "  dsh doctor                      自检\n")
    p.add_argument("--version", action="version", version=f"dsh {__version__}")
    p.add_argument("--model", help="deepseek-flash | deepseek-v4-pro")
    p.add_argument("--effort", help="思考强度: none|minimal|low|medium|high|xhigh|max|ultra（默认 high，none 关闭思考）")
    p.add_argument("--thinking", choices=["enabled", "disabled"])
    p.add_argument("--max-tokens", type=int)
    p.add_argument("--temperature", type=float)
    p.add_argument("--top-p", type=float, dest="top_p")
    p.add_argument("--stop", help="停止词，多个用 | 分隔")
    p.add_argument("--base-url", dest="base_url")
    p.add_argument("--no-stream", action="store_true", dest="no_stream")
    p.add_argument("--json", action="store_true", help="原样输出 JSON")
    p.add_argument("--verbose", "-v", action="store_true")
    p.add_argument("--review", "--safety", action="store_true", dest="review",
                   help="开启内容安全审查 safety_check={\"level\":\"high\"}")
    p.add_argument("--no-safety", action="store_true", dest="no_safety",
                   help="本次关闭安全审查（覆盖配置）")
    p.add_argument("--title", action="store_true", help="让服务端顺带生成会话标题")
    p.add_argument("--no-reminder", action="store_true", dest="no_reminder",
                   help="不注入 latest_reminder 用户元信息")
    p.add_argument("--no-memory", action="store_true", dest="no_memory",
                   help="不注入长期记忆目录（~/.config/dsh/memory）")
    p.add_argument("--no-skills", action="store_true", dest="no_skills",
                   help="不注入技能目录索引（~/.config/dsh/skills）")
    p.add_argument("--acp", action="store_true", dest="acp",
                   help="开启 ACP-lite：模型驱动的上下文压缩（默认关，也可 config acp=true / DSH_ACP=1）")
    p.add_argument("--no-acp", action="store_true", dest="no_acp",
                   help="关闭 ACP-lite（覆盖配置）")

    sub = p.add_subparsers(dest="cmd")

    def add_common(sp, model=True):
        if model:
            sp.add_argument("--model")
            sp.add_argument("--effort")
            sp.add_argument("--max-tokens", type=int, dest="max_tokens")
            sp.add_argument("--temperature", type=float)
            sp.add_argument("--top-p", type=float, dest="top_p")
        sp.add_argument("--base-url", dest="base_url")
        sp.add_argument("-v", "--verbose", action="store_true")
        # 每个子命令也接受同样三个开关，放在命令后也能用
        sp.add_argument("--review", "--safety", action="store_true", dest="review")
        sp.add_argument("--no-safety", action="store_true", dest="no_safety")
        sp.add_argument("--title", action="store_true")
        sp.add_argument("--no-reminder", action="store_true", dest="no_reminder")
        sp.add_argument("--no-memory", action="store_true", dest="no_memory")
        sp.add_argument("--no-skills", action="store_true", dest="no_skills")

    s = sub.add_parser("chat", help="单次 Agent 调用（含工具）")
    s.add_argument("prompt")
    add_common(s)
    s.add_argument("--system")
    s.add_argument("--workspace", "-C")
    s.add_argument("--max-rounds", type=int, default=25, dest="max_rounds")
    s.add_argument("--no-shell", action="store_true", dest="no_shell")
    s.add_argument("--no-tools", action="store_true", dest="no_tools")
    s.add_argument("--strict", action="store_true", help="strict 模式（需 /beta）")
    s.add_argument("--yes", "-y", action="store_true", help="工具免审批")
    s.add_argument("--image", action="append", help="附加图片（可多次）")
    s.add_argument("--file", action="append", help="附加 Files API file_id")
    s.add_argument("--save", help="保存会话 JSON")
    s.add_argument("--no-stream", action="store_true", dest="no_stream")

    s = sub.add_parser("ask", help="单次原始对话补全（无工具循环）")
    s.add_argument("prompt")
    add_common(s)
    s.add_argument("--system")
    s.add_argument("--no-stream", action="store_true", dest="no_stream")
    s.add_argument("--hide-reasoning", action="store_true", dest="hide_reasoning")
    s.add_argument("--image", action="append")
    s.add_argument("--file", action="append")
    s.add_argument("--history", help="载入已有的 messages JSON")
    s.add_argument("--dump-request", action="store_true", dest="dump_request")
    s.add_argument("--tool-choice")
    s.add_argument("--logprobs", action="store_true")
    s.add_argument("--top-logprobs", type=int, dest="top_logprobs")
    s.add_argument("--include-usage", action="store_true", dest="include_usage")

    s = sub.add_parser("search", help="POST /v1/tools/search")
    s.add_argument("query")
    s.add_argument("--count", type=int, default=10)
    s.add_argument("--need-content", action="store_true", dest="need_content")
    s.add_argument("--ori-question", dest="ori_question")
    s.add_argument("--localization")
    s.add_argument("--json", action="store_true")
    add_common(s, model=False)

    s = sub.add_parser("fetch", help="POST /v1/tools/fetch")
    s.add_argument("url")
    s.add_argument("--out")
    s.add_argument("--limit", type=int, default=0)
    s.add_argument("--json", action="store_true")
    add_common(s, model=False)

    s = sub.add_parser("files", help="Files API（上传/列表/查询/删除）")
    s.add_argument("action", choices=["ls", "ls-anthropic", "upload", "get", "rm"])
    s.add_argument("target", nargs="?")
    s.add_argument("--limit", type=int, default=20)
    s.add_argument("--after")
    s.add_argument("--order", choices=["asc", "desc"])
    s.add_argument("--expires", type=int, help="有效期秒数 3600～2592000")
    s.add_argument("--anthropic", action="store_true", help="用 Anthropic 兼容端点")
    s.add_argument("--json", action="store_true")
    add_common(s, model=False)

    s = sub.add_parser("say", help="语音合成 POST /v1/tools/tts（整段）")
    s.add_argument("text", nargs="*", help="要朗读的文本")
    s.add_argument("--file", help="从文件读取文本（Markdown 会自动剥离）")
    s.add_argument("--stdin", action="store_true", help="从管道读取文本")
    s.add_argument("--voice", help="stella（女声，默认）/ tide（男声）")
    s.add_argument("--format", choices=["wav", "pcm"], default="wav")
    s.add_argument("--out", "-o", help="输出路径（默认 dsh-tts.wav）")
    s.add_argument("--keep-markdown", action="store_true", dest="keep_markdown",
                   help="保留 Markdown 符号再朗读")
    s.add_argument("--play", action="store_true", help="合成后本地播放")
    s.add_argument("--json", action="store_true")
    add_common(s, model=False)

    s = sub.add_parser("tts-ws", help="语音合成 WebSocket 流式 wss:///v1/tools/tts")
    s.add_argument("text", nargs="*")
    s.add_argument("--file")
    s.add_argument("--stdin", action="store_true")
    s.add_argument("--voice")
    s.add_argument("--format", choices=["pcm", "opus"], default="pcm",
                   help="pcm（默认，24kHz/16bit/单声道）或 opus（裸包）")
    s.add_argument("--chunk", type=int, default=200, help="每段发送的字符数（默认 200）")
    s.add_argument("--out", "-o")
    s.add_argument("--no-wrap", action="store_true", dest="no_wrap",
                   help="不把 pcm 加 WAV 头 / 不把 opus 封成 ogg")
    s.add_argument("--keep-markdown", action="store_true", dest="keep_markdown")
    s.add_argument("--play", action="store_true")
    add_common(s, model=False)

    s = sub.add_parser("asr", help="语音识别 POST /v1/tools/asr")
    s.add_argument("audio", help="音频文件（16 位 PCM WAV 或 Ogg Opus，≤8 MiB，≤120s）")
    s.add_argument("--fix", action="store_true", help="用 ffmpeg 自动转码/截断到合规")
    s.add_argument("--out", "-o", help="把转写文本写入文件")
    s.add_argument("--quiet", "-q", action="store_true", help="只输出转写文本（便于管道）")
    s.add_argument("--json", action="store_true")
    add_common(s, model=False)

    s = sub.add_parser("read", help="朗读会话内容：last（上轮回答）/ reading（正在输出的）")
    s.add_argument("what", choices=["last", "reading"], nargs="?", default="last")
    s.add_argument("--session", help="会话 JSON（配合 /save 保存的 messages）")
    s.add_argument("--voice")
    s.add_argument("--play", action="store_true", default=True)
    s.add_argument("--out", "-o")
    add_common(s, model=False)

    s = sub.add_parser("voice", help="查看 / 设置默认 TTS 音色")
    s.add_argument("--set", choices=["stella", "tide"])
    add_common(s, model=False)

    s = sub.add_parser("fim", help="FIM 补全（Beta）")
    s.add_argument("prompt")
    s.add_argument("--suffix")
    s.add_argument("--code", action="store_true", help="只输出拼接后的代码")
    add_common(s)
    s.set_defaults(max_tokens=128)  # 文档：FIM 最大补全长度 4K，示例用 128

    s = sub.add_parser("prefix", help="对话前缀续写（Beta）")
    s.add_argument("prompt")
    s.add_argument("--prefix", required=True, help="assistant 开头内容")
    s.add_argument("--reasoning-content")
    s.add_argument("--stop")
    s.add_argument("--system")
    add_common(s)

    s = sub.add_parser("json", help="JSON Output")
    s.add_argument("prompt")
    s.add_argument("--schema", help="JSON Schema 文本")
    s.add_argument("--system")
    s.add_argument("--raw", action="store_true", help="不解析，原样输出")
    s.add_argument("--out")
    add_common(s)

    s = sub.add_parser("responses", help="Responses API")
    s.add_argument("prompt")
    s.add_argument("--system")
    s.add_argument("--no-stream", action="store_true", dest="no_stream")
    s.add_argument("--show-events", action="store_true", dest="show_events")
    s.add_argument("--raw", action="store_true", help="打印请求体")
    s.add_argument("--image", action="append")
    s.add_argument("--file", action="append")
    add_common(s)

    s = sub.add_parser("anthropic", help="Anthropic 兼容 /v1/messages")
    s.add_argument("prompt")
    s.add_argument("--system")
    s.add_argument("--no-stream", action="store_true", dest="no_stream")
    s.add_argument("--show-thinking", action="store_true", dest="show_thinking")
    s.add_argument("--raw", action="store_true")
    s.add_argument("--image", action="append")
    s.add_argument("--file", action="append")
    add_common(s)

    s = sub.add_parser("models", help="GET /models")
    s.add_argument("--json", action="store_true")
    add_common(s, model=False)

    s = sub.add_parser("usage", help="价格表与费用估算")
    s.add_argument("--tokens", type=int, help="按给定输入 token 数估算")
    s.add_argument("--model", default="deepseek-flash")

    s = sub.add_parser("cost", help="估算会话费用：dsh cost <session.json>（/save 保存的文件）")
    s.add_argument("session", help="会话 JSON（dsh /save 或 chat --save 保存的 messages）")
    s.add_argument("--model", default=None, help="覆盖模型（默认按消息里的 model 字段，否则 deepseek-flash）")
    s.add_argument("--json", action="store_true", help="输出 JSON")

    s = sub.add_parser("config", help="读写 ~/.config/dsh/config.json")
    s.add_argument("action", choices=["list", "get", "set", "unset", "path"])
    s.add_argument("key", nargs="?")
    s.add_argument("value", nargs="?")

    s = sub.add_parser("doctor", help="环境与连通性自检")
    add_common(s, model=False)

    s = sub.add_parser("repl", help="交互模式（默认）")
    s.add_argument("--system")
    s.add_argument("--no-memory", action="store_true", dest="no_memory")
    s.add_argument("--no-skills", action="store_true", dest="no_skills")
    s.add_argument("--acp", action="store_true", dest="acp")
    s.add_argument("--no-acp", action="store_true", dest="no_acp")
    s.add_argument("--workspace", "-C")
    s.add_argument("--max-rounds", type=int, default=25, dest="max_rounds")
    s.add_argument("--strict", action="store_true")
    s.add_argument("--no-stream", action="store_true", dest="no_stream")
    s.add_argument("--max-tokens", type=int, dest="max_tokens")
    s.add_argument("--temperature", type=float)

    return p


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    args = parser.parse_args(argv)
    handlers = {
        "chat": lambda a: cmd_agent(a, a.prompt),
        "ask": cmd_ask,
        "search": cmd_search,
        "fetch": cmd_fetch,
        "files": cmd_files,
        "fim": cmd_fim,
        "prefix": cmd_prefix,
        "json": cmd_json,
        "responses": cmd_responses,
        "anthropic": cmd_anthropic,
        "say": cmd_say,
        "tts-ws": cmd_tts_stream,
        "asr": cmd_asr,
        "voice": cmd_voice,
        "read": cmd_read,
        "models": cmd_models,
        "usage": lambda a: _usage_dispatch(a),
        "cost": cmd_cost,
        "config": cmd_config,
        "doctor": cmd_doctor,
    }
    if args.cmd == "repl" or args.cmd is None:
        try:
            Repl(args).run()
        except KeyboardInterrupt:
            print()
            return 130
        return 0
    fn = handlers[args.cmd]
    try:
        fn(args)
        return 0
    except APIError as e:
        print_error(str(e))
        return 1
    except (ValueError, FileNotFoundError) as e:
        print_error(str(e))
        return 2
    except BrokenPipeError:
        return 0
    except KeyboardInterrupt:
        print()
        return 130


def _usage_dispatch(args):
    cmd_usage(args)


if __name__ == "__main__":
    sys.exit(main())
