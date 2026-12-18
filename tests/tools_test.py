"""新工具 read_image / ask_user 的测试。

python3 tests/tools_test.py
"""
import json
import os
import struct
import subprocess
import sys
import tempfile
import threading
import time
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from dsh.tools import ToolRegistry  # noqa: E402

PORT = 8746


def tiny_png():
    """1x1 红色 PNG（手写，不依赖图片库）。"""
    def chunk(tag, data):
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xffffffff))
    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    idat = zlib.compress(b"\x00\xff\x00\x00")
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
            + chunk(b"IDAT", idat) + chunk(b"IEND", b""))


def unit_tests():
    ok = True

    def check(cond, label):
        nonlocal ok
        print(("PASS " if cond else "FAIL ") + label)
        ok = ok and bool(cond)

    ws = tempfile.mkdtemp(prefix="dsh_tools_")
    open(os.path.join(ws, "red.png"), "wb").write(tiny_png())
    open(os.path.join(ws, "note.txt"), "w").write("hello")
    reg = ToolRegistry(None, workspace=ws)

    names = {t["function"]["name"] for t in reg.specs()}
    check({"read_image", "ask_user"} <= names, "specs 里有 read_image / ask_user")
    spec = next(t["function"] for t in reg.specs() if t["function"]["name"] == "ask_user")
    check(spec["parameters"]["required"] == ["question"], "ask_user 参数 question 必填")

    out = reg.invoke("read_image", {"path": "red.png"})
    check(isinstance(out, list) and len(out) == 2, "read_image 返回内容块列表")
    check(out[0]["type"] == "text" and "red.png" in out[0]["text"], "第一块是文字说明")
    img = out[1]
    check(img["type"] == "image_url"
          and img["image_url"]["url"].startswith("data:image/png;base64,"),
          "第二块是 PNG data URL 图片")
    badge = reg.invoke("read_image", {"path": "note.txt"})
    check(isinstance(badge, str) and badge.startswith("ERROR:"), "非图片文件返回 ERROR 文本")
    missing = reg.invoke("read_image", {"path": "nope.png"})
    check(isinstance(missing, str) and missing.startswith("ERROR:"), "不存在的图片返回 ERROR 文本")

    got = {}
    reg.ask = lambda q, opts=None: got.update(q=q, opts=opts) or "选 2"
    ans = reg.invoke("ask_user", {"question": "要哪种？", "options": ["A", "B"]})
    check(got.get("q") == "要哪种？" and got.get("opts") == ["A", "B"],
          "ask_user 把问题与选项交给提问回调")
    check(ans == "用户回答：选 2", "ask_user 把回答包装成工具结果")

    # 默认的 stdin_ask：序号选择会被展开
    import io
    old_in = sys.stdin
    sys.stdin = io.StringIO("2\n")
    try:
        from dsh.tools import stdin_ask
        a = stdin_ask("选一个", ["甲", "乙"])
    finally:
        sys.stdin = old_in
    check(a == "2. 乙", "stdin_ask 选序号返回对应选项")
    return ok


class Mock(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    calls = []

    def log_message(self, *a):
        pass

    def do_POST(self):
        n = int(self.headers.get("content-length") or 0)
        body = json.loads(self.rfile.read(n) or b"{}")
        Mock.calls.append(body)
        msgs = body.get("messages") or []
        has_tool_result = any(m.get("role") == "tool" for m in msgs)
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.end_headers()
        if not has_tool_result:
            args = json.dumps({"question": "你叫什么？", "options": ["小明", "小红"]},
                              ensure_ascii=False)
            self._sse({"choices": [{"index": 0, "delta": {"tool_calls": [{
                "index": 0, "id": "call_1", "type": "function",
                "function": {"name": "ask_user", "arguments": args}}]}}]})
            self._sse({"choices": [{"index": 0, "delta": {},
                                    "finish_reason": "tool_calls"}],
                       "usage": {"prompt_tokens": 10, "completion_tokens": 5,
                                 "total_tokens": 15}})
        else:
            tool_msg = next(m for m in msgs if m.get("role") == "tool")
            self._sse({"choices": [{"index": 0, "delta": {
                "content": "收到：" + str(tool_msg.get("content"))}}]})
            self._sse({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                       "usage": {"prompt_tokens": 12, "completion_tokens": 6,
                                 "total_tokens": 18}})
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()
        self.close_connection = True

    def _sse(self, obj):
        self.wfile.write(b"data: " + json.dumps(obj, ensure_ascii=False).encode() + b"\n\n")
        self.wfile.flush()
        time.sleep(0.02)


def e2e_tests():
    """dsh chat 跑 mock：模型调 ask_user，stdin 的输入被当作用户回答回到模型。"""
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Mock)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    env = dict(os.environ, DEEPSEEK_API_KEY="sk-dummy",
               DSH_CONFIG=tempfile.mktemp(suffix=".json"), NO_COLOR="1")
    env.pop("DSH_COLOR", None)
    p = subprocess.run(
        [sys.executable, os.path.join(ROOT, "dsh.py"), "chat", "开始",
         "--base-url", f"http://127.0.0.1:{PORT}", "--no-safety"],
        input="2\n", capture_output=True, text=True, env=env, timeout=60)
    srv.shutdown()
    out = p.stdout + p.stderr
    ok = True
    if "你叫什么" in out and "2. 小红" in out:
        print("PASS ask_user 问题与选项显示给用户")
    else:
        print("FAIL ask_user 提问没显示\n" + out[-600:])
        ok = False
    if "收到：用户回答：2. 小红" in out:
        print("PASS 用户回答作为工具结果回到模型")
    else:
        print("FAIL 回答没有回到模型\n" + out[-600:])
        ok = False
    return ok and bool(Mock.calls)


def main():
    ok = unit_tests()
    ok = e2e_tests() and ok
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
