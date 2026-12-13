"""极简 DeepSeek 兼容 mock 服务，用来端到端验证 REPL 的底部界面。

python3 tests/mock_server.py 8731
"""
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

REPLY = ["你好！", "这是 mock 回答。", "\n\n", "- 第一行\n", "- 第二行\n",
         "\n```python\nprint('hi')\n```\n"]


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def do_POST(self):
        n = int(self.headers.get("content-length") or 0)
        body = json.loads(self.rfile.read(n) or b"{}")
        stream = bool(body.get("stream"))
        if stream:
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.send_header("cache-control", "no-cache")
            self.send_header("connection", "keep-alive")
            self.end_headers()
            for piece in REPLY:
                self._sse({"choices": [{"index": 0, "delta": {"content": piece}}]})
            usage = {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30}
            self._sse({"choices": [{"index": 0, "delta": {},
                                    "finish_reason": "stop"}], "usage": usage})
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            self.close_connection = True
            return
        else:
            payload = {"choices": [{"index": 0, "message": {"role": "assistant",
                                                            "content": "".join(REPLY)},
                                    "finish_reason": "stop"}],
                       "usage": {"prompt_tokens": 10, "completion_tokens": 20,
                                 "total_tokens": 30}}
            data = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    def _sse(self, obj):
        self.wfile.write(b"data: " + json.dumps(obj, ensure_ascii=False).encode() + b"\n\n")
        self.wfile.flush()
        time.sleep(0.02)


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8731
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
