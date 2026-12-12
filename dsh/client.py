"""Low-level DeepSeek API client: HTTP, SSE, retry, error mapping.

Mirrors https://api-docs.deepseek.com/zh-cn/  (Chat Completions, Responses,
Anthropic, Files, Search/Fetch, beta endpoints).  Standard library only, so it
runs anywhere Python 3.8+ runs (incl. iSH / Alpine / Termux).
"""
from __future__ import annotations

import json
import os
import random
import socket
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

DEFAULT_BASE_URL = "https://api.deepseek.com"
ANTHROPIC_SUFFIX = "/anthropic"
BETA_SUFFIX = "/beta"

# Docs: "遇到 HTTP 408、429 或 5xx 错误时，请等待后重试"
RETRY_STATUS = {408, 429, 500, 502, 503, 504}
# Docs: "对于其它 4xx 错误，如不修改请求，请勿重试"
FATAL_STATUS = {400, 401, 402, 403, 404, 413}

HTTP_HINTS = {
    400: "请求头或请求体不合法（JSON 格式错误或字段值无效）",
    401: "API Key 缺失或无效",
    402: "账号余额不足，请先充值",
    403: "请求被安全策略拒绝",
    404: "未获取到可用内容（URL 不可用 / 站点策略拦截 / 无可提取正文）",
    408: "读取请求体超时（可重试）",
    413: "请求体超过大小限制",
    429: "超过 QPS 或并发限制（可重试）",
    500: "服务器内部错误（可重试）",
    504: "下游请求超时（可重试）",
}


class APIError(RuntimeError):
    """OpenAI-shaped error: {"error": {"message","type","param","code"}}"""

    def __init__(self, status, message, type_=None, code=None, param=None, body=None):
        self.status = status
        self.message = message
        self.type = type_
        self.code = code
        self.param = param
        self.body = body
        hint = HTTP_HINTS.get(status, "")
        text = f"HTTP {status}: {message}"
        if hint and status not in (400,):
            text += f"  [{hint}]"
        super().__init__(text)

    @property
    def retryable(self):
        return self.status in RETRY_STATUS


def _parse_error(status, raw, headers):
    msg, type_, code, param = None, None, None, None
    try:
        data = json.loads(raw)
        if isinstance(data, dict):
            err = data.get("error")
            if isinstance(err, dict):
                msg = err.get("message")
                type_ = err.get("type")
                code = err.get("code")
                param = err.get("param")
            elif isinstance(err, str):
                msg = err
            elif data.get("message"):
                msg = data.get("message")
                type_ = data.get("type")
    except Exception:
        pass
    if not msg:
        msg = (raw or "").strip()[:600] or "empty response body"
    if status == 429 and not code:
        code = "rate_limit_exceeded"
    return msg, type_, code, param


class _WrapStream:
    """Decompressing line reader over an HTTPResponse (urllib never decodes).

    Docs: 流式请求持续收到 SSE keep-alive 注释（`: keep-alive`）, and
    non-streaming requests may receive blank lines while the server warms up."""

    def __init__(self, resp):
        self._resp = resp
        self._buf = b""
        enc = (resp.headers.get("Content-Encoding") or "").lower()
        self._decoder = None
        if enc == "gzip":
            import zlib
            self._decoder = zlib.decompressobj(16 + zlib.MAX_WBITS)
        elif enc == "deflate":
            import zlib
            self._decoder = zlib.decompressobj()

    @property
    def status(self):
        return self._resp.status

    @property
    def headers(self):
        return self._resp.headers

    def readline(self):
        while b"\n" not in self._buf:
            raw = self._resp.read1(8192) if hasattr(self._resp, "read1") else self._resp.read(8192)
            if not raw:
                break
            if self._decoder is not None:
                raw = self._decoder.decompress(raw)
            self._buf += raw
        if b"\n" in self._buf:
            line, self._buf = self._buf.split(b"\n", 1)
            return line + b"\n"
        line, self._buf = self._buf, b""
        return line

    def read(self, n=65536):
        """Raw byte stream (used by TTS, where the body is audio, not SSE)."""
        if self._buf:
            out, self._buf = self._buf[:n], self._buf[n:]
            return out
        raw = self._resp.read1(n) if hasattr(self._resp, "read1") else self._resp.read(n)
        if raw and self._decoder is not None:
            raw = self._decoder.decompress(raw)
        return raw or b""

    def close(self):
        try:
            self._resp.close()
        except Exception:
            pass

    def __iter__(self):
        while True:
            line = self.readline()
            if not line:
                return
            yield line


class Client:
    def __init__(self, api_key=None, base_url=None, timeout=600, retries=3,
                 verbose=False, beta=False, anthropic=False, user_id=None):
        key = api_key or os.environ.get("DEEPSEEK_API_KEY")
        if not key:
            raise SystemExit(
                "缺少 API Key：请设置环境变量 DEEPSEEK_API_KEY，"
                "或用 `dsh config set api_key ...` 保存。")
        self.api_key = key
        root = (base_url or os.environ.get("DEEPSEEK_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
        # Strip format-specific suffixes; the call site re-adds them.
        for suf in (BETA_SUFFIX, ANTHROPIC_SUFFIX):
            if root.endswith(suf):
                root = root[: -len(suf)]
        self.root = root
        self.timeout = timeout
        self.retries = retries
        self.verbose = verbose
        self.beta_default = beta
        self.anthropic_default = anthropic
        self.user_id = user_id
        self.last_usage = None

    # -- URL helpers -------------------------------------------------------
    def url(self, path, beta=None, anthropic=None):
        if not path.startswith("/"):
            path = "/" + path
        root = self.root
        if anthropic is None:
            anthropic = self.anthropic_default
        if beta is None:
            beta = self.beta_default
        if anthropic:
            root += ANTHROPIC_SUFFIX
        elif beta:
            root += BETA_SUFFIX
        return root + path

    # -- core request ------------------------------------------------------
    def request(self, method, path, body=None, *, beta=None, anthropic=None,
                headers=None, raw_data=None, content_type=None, stream=False,
                retries=None, timeout=None):
        url = self.url(path, beta=beta, anthropic=anthropic)
        retries = self.retries if retries is None else retries
        attempt = 0
        while True:
            attempt += 1
            req = urllib.request.Request(url, method=method.upper())
            req.add_header("Authorization", "Bearer " + self.api_key)
            req.add_header("x-api-key", self.api_key)  # Anthropic-compatible endpoints
            req.add_header("accept", "text/event-stream" if stream else "application/json")
            req.add_header("User-Agent", "deepseek-harness-cli/1.0")
            for k, v in (headers or {}).items():
                req.add_header(k, v)
            data = None
            if raw_data is not None:
                data = raw_data
                if content_type:
                    req.add_header("Content-Type", content_type)
            elif body is not None:
                data = json.dumps(body, ensure_ascii=False).encode("utf-8")
                req.add_header("Content-Type", "application/json")
            if data is not None:
                req.add_header("Content-Length", str(len(data)))
            if self.verbose:
                print(f"[dsh] {method.upper()} {url}", file=sys.stderr)
            try:
                resp = urllib.request.urlopen(req, data=data,
                                              timeout=timeout or self.timeout)
            except urllib.error.HTTPError as e:
                raw = b""
                try:
                    raw = e.read()
                except Exception:
                    pass
                msg, type_, code, param = _parse_error(e.code, raw.decode("utf-8", "replace"),
                                                       e.headers)
                err = APIError(e.code, msg, type_, code, param, raw[:2000])
                if err.retryable and attempt <= retries:
                    self._backoff(attempt, err)
                    continue
                raise err from None
            except (urllib.error.URLError, socket.timeout, TimeoutError, ConnectionError) as e:
                err = APIError(0, f"网络错误: {getattr(e, 'reason', e)}")
                if attempt <= retries:
                    self._backoff(attempt, err)
                    continue
                raise err from None
            if stream:
                return _WrapStream(resp)
            try:
                payload = resp.read()
            finally:
                resp.close()
            text = payload.decode("utf-8", "replace")
            if not text.strip():
                return {}
            try:
                return json.loads(text)
            except json.JSONDecodeError:
                raise APIError(resp.status, f"响应不是合法 JSON: {text[:300]}") from None

    def _backoff(self, attempt, err):
        wait = min(2 ** attempt, 20) * (0.7 + random.random() * 0.6)
        if err.status == 429:
            wait = max(wait, 2.0)
        if self.verbose:
            print(f"[dsh] retry #{attempt} in {wait:.1f}s ({err})", file=sys.stderr)
        time.sleep(wait)

    # -- SSE ---------------------------------------------------------------
    @staticmethod
    def iter_sse(resp):
        """Yield (event_name, data_str).  Handles `data: [DONE]`, blank-line
        keep-alives and `: keep-alive` comments (docs: 请求保活机制)."""
        buf = []
        event = None
        while True:
            line = resp.readline()
            if not line:
                break
            line = line.decode("utf-8", "replace").rstrip("\r\n")
            if line == "":
                if buf:
                    data = "\n".join(buf)
                    buf = []
                    ev, event = event, None
                    yield ev, data
                continue
            if line.startswith(":"):
                continue  # keep-alive comment
            if line.startswith("event:"):
                event = line[6:].strip()
            elif line.startswith("data:"):
                buf.append(line[5:].lstrip())

        if buf:
            yield event, "\n".join(buf)

    def stream_json(self, method, path, body, **kw):
        resp = self.request(method, path, body, stream=True, **kw)
        try:
            for ev, data in self.iter_sse(resp):
                if data.strip() == "[DONE]":
                    return
                try:
                    yield json.loads(data)
                except json.JSONDecodeError:
                    continue
        finally:
            resp.close()

    # -- endpoints ---------------------------------------------------------
    def chat(self, body, stream=False, beta=None):
        if stream:
            # must stay lazy: the response object is closed when a generator exits
            return self.stream_json("POST", "/chat/completions", body, beta=beta)
        return self.request("POST", "/chat/completions", body, beta=beta)

    def responses(self, body):
        return self.request("POST", "/responses", body)

    def anthropic_messages(self, body, stream=False):
        if stream:
            return self.stream_json("POST", "/v1/messages", body, anthropic=True)
        return self.request("POST", "/v1/messages", body, anthropic=True)

    def completions(self, body):
        """FIM / legacy completions (beta)."""
        return self.request("POST", "/completions", body, beta=True)

    def models(self):
        return self.request("GET", "/models")

    # -- Files API ---------------------------------------------------------
    def upload_file(self, path, purpose="user_data", expires_after=None, anthropic=False):
        boundary = "----dsh" + uuid.uuid4().hex
        fname = os.path.basename(path)
        with open(path, "rb") as f:
            blob = f.read()
        parts = []
        def field(name, value):
            parts.append((f"--{boundary}\r\n"
                          f'Content-Disposition: form-data; name="{name}"\r\n\r\n'
                          f"{value}\r\n").encode())
        field("purpose", purpose)
        if expires_after:
            field("expires_after[anchor]", expires_after.get("anchor", "created_at"))
            field("expires_after[seconds]", str(expires_after.get("seconds")))
        parts.append((f"--{boundary}\r\n"
                      f'Content-Disposition: form-data; name="file"; filename="{fname}"\r\n'
                      f"Content-Type: application/octet-stream\r\n\r\n").encode())
        parts.append(blob)
        parts.append(f"\r\n--{boundary}--\r\n".encode())
        data = b"".join(parts)
        hdrs = {"Content-Type": f"multipart/form-data; boundary={boundary}"}
        if anthropic:
            hdrs["anthropic-beta"] = "files-api-2025-04-14"
            return self.request("POST", "/v1/files", anthropic=True,
                                raw_data=data, headers=hdrs, timeout=600)
        return self.request("POST", "/files", raw_data=data, headers=hdrs, timeout=600)

    def list_files(self, limit=100, after=None, order=None, purpose=None, anthropic=False):
        if anthropic:
            q = {"limit": limit}
            if after:
                q["after_id"] = after
            hdrs = {"anthropic-beta": "files-api-2025-04-14"}
            return self.request("GET", "/v1/files?" + urllib.parse.urlencode(q),
                                anthropic=True, headers=hdrs)
        q = {"limit": limit}
        if after:
            q["after"] = after
        if order:
            q["order"] = order
        if purpose:
            q["purpose"] = purpose
        return self.request("GET", "/files?" + urllib.parse.urlencode(q))

    def get_file(self, file_id, anthropic=False):
        if anthropic:
            return self.request("GET", f"/v1/files/{file_id}", anthropic=True,
                                headers={"anthropic-beta": "files-api-2025-04-14"})
        return self.request("GET", f"/files/{file_id}")

    def delete_file(self, file_id, anthropic=False):
        if anthropic:
            return self.request("DELETE", f"/v1/files/{file_id}", anthropic=True,
                                headers={"anthropic-beta": "files-api-2025-04-14"})
        return self.request("DELETE", f"/files/{file_id}")

    # -- Search / Fetch tools ---------------------------------------------
    def search(self, query, count=10, need_content=False, ori_question=None,
               localization=None):
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query 不能为空")
        if len(query) > 128:
            raise ValueError("query 长度需为 1～128 个 Unicode 字符")
        if not 1 <= int(count) <= 50:
            raise ValueError("count 需在 1～50 之间")
        body = {"query": query, "count": int(count), "need_content": bool(need_content)}
        if ori_question:
            body["ori_question"] = ori_question[:128]
        if localization is not None:
            body["localization"] = localization
        return self.request("POST", "/v1/tools/search", body, retries=max(self.retries, 2))

    def fetch(self, url):
        if not isinstance(url, str) or len(url) > 8192:
            raise ValueError("url 长度不能超过 8192")
        p = urllib.parse.urlparse(url)
        if p.scheme not in ("http", "https") or not p.hostname:
            raise ValueError("url 必须为含 host 的 HTTP/HTTPS 地址")
        if p.username or p.password:
            raise ValueError("url 不能携带用户名或密码")
        return self.request("POST", "/v1/tools/fetch", {"url": url},
                            retries=max(self.retries, 2))

    # -- Speech: TTS / ASR ------------------------------------------------
    def tts(self, text, voice_id="stella", format="wav", filter_markdown=True,
            on_audio=None, timeout=None):
        """POST /v1/tools/tts — audio streams back while it is being synthesised.

        `on_audio(bytes)` receives chunks as they arrive (for live playback);
        the return value is the accumulated audio bytes.
        Docs: text ≤ 10,000 billed chars, request body ≤ 64 KiB, ≤ 30 min audio,
        no retry (a response that stops early is a failure), 429 on concurrency.
        """
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text 不能为空")
        if format not in ("wav", "pcm"):
            raise ValueError("format 只能是 wav 或 pcm")
        body = {"text": text, "voice_id": voice_id, "format": format,
                "filter_markdown": bool(filter_markdown)}
        resp = self.request("POST", "/v1/tools/tts", body, stream=True,
                            retries=0, timeout=timeout or 600)
        chunks = []
        try:
            while True:
                chunk = resp.read(8192)
                if not chunk:
                    break
                chunks.append(chunk)
                if on_audio:
                    on_audio(chunk)
        finally:
            resp.close()
        return b"".join(chunks)

    def asr(self, path, timeout=600):
        """POST /v1/tools/asr — 16-bit PCM WAV or Ogg Opus, ≤ 8 MiB, ≤ 120 s."""
        if not os.path.exists(path):
            raise FileNotFoundError(f"音频文件不存在：{path}")
        size = os.path.getsize(path)
        if size > 8 * 1024 * 1024:
            raise ValueError(f"音频 {size / 1048576:.1f} MiB 超过 8 MiB 上限"
                             "（可用 `dsh asr --fix` 转成 16kHz 单声道 WAV）")
        boundary = "----dsh" + uuid.uuid4().hex
        fname = os.path.basename(path)
        with open(path, "rb") as f:
            blob = f.read()
        head = (f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="file"; filename="{fname}"\r\n'
                f"Content-Type: application/octet-stream\r\n\r\n").encode()
        data = head + blob + f"\r\n--{boundary}--\r\n".encode()
        return self.request("POST", "/v1/tools/asr", raw_data=data,
                            content_type=f"multipart/form-data; boundary={boundary}",
                            retries=0, timeout=timeout)
