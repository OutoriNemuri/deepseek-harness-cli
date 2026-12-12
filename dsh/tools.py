"""Built-in tools the agent can call, wired to the documented APIs.

  web_search  -> POST /v1/tools/search   (count/need_content/ori_question)
  web_fetch   -> POST /v1/tools/fetch
  read_file / write_file / list_dir
  run_shell   -> requires approval unless auto-approved
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

from .client import APIError

MAX_TOOL_OUTPUT = 24000  # chars handed back to the model per tool result


_MD_ESCAPABLE = set("\\`*_{}[]()#+-.!|>~")


def clean_markdown(text):
    """DeepSeek Fetch sometimes returns heavily escaped Markdown
    (e.g. `\\-` / `\\#\\#`).  Unescape only Markdown-punctuation escapes."""
    out = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "\\" and i + 1 < n and text[i + 1] in _MD_ESCAPABLE:
            out.append(text[i + 1])
            i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _truncate(text, limit=MAX_TOOL_OUTPUT):
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n…[已截断，共 {len(text)} 字符]"


def approval_prompt(name, args):
    shown = json.dumps(args, ensure_ascii=False)
    print(f"\n\033[33m⚠ 需要审批：{name}\033[0m", file=sys.stderr)
    print(f"  {shown[:800]}", file=sys.stderr)
    try:
        ans = input("  执行? [y/N/a(总是允许)] ").strip().lower()
    except EOFError:
        return (False, False)
    if ans in ("a", "always"):
        return (True, True)
    return (ans in ("y", "yes"), False)


class ToolRegistry:
    def __init__(self, client, workspace=".", allow_shell=True, extra=None,
                 search_state=None):
        self.client = client
        self.workspace = os.path.abspath(workspace or ".")
        self.allow_shell = allow_shell
        self.search_state = search_state if search_state is not None else {}
        self.handlers = {
            "web_search": self._web_search,
            "web_fetch": self._web_fetch,
            "read_file": self._read_file,
            "write_file": self._write_file,
            "list_dir": self._list_dir,
        }
        if allow_shell:
            self.handlers["run_shell"] = self._run_shell
        for name, (schema, fn) in (extra or {}).items():
            self.handlers[name] = fn
            self.extra_specs = getattr(self, "extra_specs", {})
            self.extra_specs[name] = schema
        self.requires_approval = {"run_shell", "write_file"}

    # -- specs -------------------------------------------------------------
    def specs(self):
        s = [
            {"type": "function", "function": {
                "name": "web_search",
                "description": "搜索实时网页。query 支持 site:/OR/-site:/-词/\"精确短语\"/lang:/after:/before: 语法。",
                "parameters": {"type": "object", "properties": {
                    "query": {"type": "string", "description": "搜索词，1～128 字符，可带语法"},
                    "count": {"type": "integer", "description": "返回条数 1～50，默认 10"},
                    "need_content": {"type": "boolean", "description": "是否返回网页正文"},
                }, "required": ["query"]}}},
            {"type": "function", "function": {
                "name": "web_fetch",
                "description": "抓取单个网页并以 Markdown 返回正文。",
                "parameters": {"type": "object", "properties": {
                    "url": {"type": "string", "description": "http/https URL，<=8192 字符"}},
                    "required": ["url"]}}},
            {"type": "function", "function": {
                "name": "read_file",
                "description": "读取工作区内的文本文件。",
                "parameters": {"type": "object", "properties": {
                    "path": {"type": "string"},
                    "offset": {"type": "integer", "description": "从第几行开始（1 起）"},
                    "limit": {"type": "integer", "description": "最多读多少行，默认 2000"},
                }, "required": ["path"]}}},
            {"type": "function", "function": {
                "name": "write_file",
                "description": "写入/覆盖工作区内的文件（需要审批）。",
                "parameters": {"type": "object", "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                    "mode": {"type": "string", "enum": ["overwrite", "append"]},
                }, "required": ["path", "content"]}}},
            {"type": "function", "function": {
                "name": "list_dir",
                "description": "列出目录内容。",
                "parameters": {"type": "object", "properties": {
                    "path": {"type": "string", "description": "默认工作区根目录"}}}}},
        ]
        if self.allow_shell:
            s.append({"type": "function", "function": {
                "name": "run_shell",
                "description": "在工作区执行 shell 命令（需用户审批）。返回 stdout/stderr 与退出码。",
                "parameters": {"type": "object", "properties": {
                    "command": {"type": "string"},
                    "timeout": {"type": "integer", "description": "秒，默认 60，最大 600"},
                }, "required": ["command"]}}})
        for name, schema in getattr(self, "extra_specs", {}).items():
            s.append(schema)
        return s

    # -- dispatch ----------------------------------------------------------
    def invoke(self, name, args, approve=approval_prompt, auto_approve=False):
        fn = self.handlers.get(name)
        if not fn:
            known = ", ".join(self.handlers)
            return f"ERROR: 未知工具 {name!r}。可用工具: {known}"
        if name in self.requires_approval and not auto_approve:
            ok, always = approve(name, args)
            if not ok:
                return "用户拒绝执行该操作。请换一种方式，或直接说明需要用户手动完成。"
            if always:
                self.requires_approval.discard(name)
        try:
            return _truncate(fn(**args))
        except TypeError as e:
            return f"ERROR: 参数不匹配 ({e})"
        except (APIError, ValueError, FileNotFoundError, PermissionError) as e:
            return f"ERROR: {e}"
        except Exception as e:  # never crash the loop on a tool bug
            return f"ERROR: {type(e).__name__}: {e}"

    # -- implementations ---------------------------------------------------
    def _safe_path(self, path):
        p = path if os.path.isabs(path) else os.path.join(self.workspace, path)
        return os.path.normpath(p)

    def _web_search(self, query, count=10, need_content=False):
        data = self.client.search(query, count=count, need_content=need_content)
        results = data.get("results") or []
        self.search_state["last"] = results
        if not results:
            return "（无搜索结果）"
        lines = [f"共 {len(results)} 条结果："]
        for i, r in enumerate(results, 1):
            lines.append(
                f"[{i}] {r.get('title')}\n    url: {r.get('url')}\n"
                f"    score: {r.get('rerank_score')} · authority: {r.get('authority')} · "
                f"date: {r.get('date')}\n    {r.get('summary') or r.get('snippet') or ''}")
            if need_content and r.get("content"):
                lines.append("    正文:\n" + r["content"][:3000])
        return "\n".join(lines)

    def _web_fetch(self, url):
        data = self.client.fetch(url)
        body = clean_markdown(data.get("content") or "")
        return f"# {data.get('title') or '(无标题)'} — {url}\n\n{body}"

    def _read_file(self, path, offset=1, limit=2000):
        p = self._safe_path(path)
        if not os.path.exists(p):
            return f"ERROR: 文件不存在: {path}"
        with open(p, "r", encoding="utf-8", errors="replace") as f:
            all_lines = f.readlines()
        start = max(int(offset) - 1, 0)
        chunk = all_lines[start:start + int(limit)]
        body = "".join(f"{start + i + 1:>6}\t{l}" for i, l in enumerate(chunk))
        more = len(all_lines) - (start + len(chunk))
        if more > 0:
            body += f"\n… 还有 {more} 行未显示（offset={start + len(chunk) + 1}）"
        return body or "（空文件）"

    def _write_file(self, path, content, mode="overwrite"):
        p = self._safe_path(path)
        os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
        with open(p, "a" if mode == "append" else "w", encoding="utf-8") as f:
            f.write(content)
        return f"已写入 {len(content)} 字符到 {os.path.relpath(p, self.workspace)}"

    def _list_dir(self, path="."):
        p = self._safe_path(path or ".")
        if not os.path.isdir(p):
            return f"ERROR: 不是目录: {path}"
        out = []
        for name in sorted(os.listdir(p))[:400]:
            full = os.path.join(p, name)
            if os.path.isdir(full):
                out.append(name + "/")
            else:
                try:
                    out.append(f"{name}  ({os.path.getsize(full)} B)")
                except OSError:
                    out.append(name)
        return "\n".join(out) or "（空目录）"

    def _run_shell(self, command, timeout=60):
        timeout = max(1, min(int(timeout or 60), 600))
        try:
            proc = subprocess.run(command, shell=True, cwd=self.workspace,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                  timeout=timeout)
        except subprocess.TimeoutExpired:
            return f"ERROR: 命令超时（{timeout}s）"
        out = proc.stdout.decode("utf-8", "replace")
        err = proc.stderr.decode("utf-8", "replace")
        parts = [f"exit={proc.returncode}"]
        if out:
            parts.append("stdout:\n" + out)
        if err:
            parts.append("stderr:\n" + err)
        return "\n".join(parts)
