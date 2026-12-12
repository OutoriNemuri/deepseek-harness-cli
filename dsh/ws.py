"""Minimal WebSocket client (RFC 6455) on the standard library.

Only what `wss://api.deepseek.com/v1/tools/tts` needs: TLS, HTTP Upgrade with
`Sec-WebSocket-Protocol` auth, masking, text/binary frames, ping/pong, close.
No third-party packages, so it runs on iSH / Alpine / Termux like the rest.
"""
from __future__ import annotations

import base64
import os
import socket
import ssl
import struct
import urllib.parse

OP_CONT, OP_TEXT, OP_BINARY, OP_CLOSE, OP_PING, OP_PONG = 0x0, 0x1, 0x2, 0x8, 0x9, 0xA
_MAX_PAYLOAD = 32 * 1024 * 1024


class WSError(RuntimeError):
    pass


class WebSocket:
    def __init__(self, url, headers=None, subprotocols=None, timeout=60):
        p = urllib.parse.urlparse(url)
        if p.scheme not in ("ws", "wss"):
            raise ValueError("WebSocket URL 必须以 ws:// 或 wss:// 开头")
        self.host = p.hostname
        self.port = p.port or (443 if p.scheme == "wss" else 80)
        self.path = (p.path or "/") + (("?" + p.query) if p.query else "")
        self._buf = b""
        self._closed = False
        raw = socket.create_connection((self.host, self.port), timeout=timeout)
        if p.scheme == "wss":
            ctx = ssl.create_default_context()
            raw = ctx.wrap_socket(raw, server_hostname=self.host)
        self.sock = raw
        self.sock.settimeout(timeout)
        self._handshake(headers or {}, subprotocols or [])

    # -- handshake ---------------------------------------------------------
    def _handshake(self, headers, subprotocols):
        key = base64.b64encode(os.urandom(16)).decode()
        host = self.host if self.port in (80, 443) else f"{self.host}:{self.port}"
        lines = [
            f"GET {self.path} HTTP/1.1",
            f"Host: {host}",
            "Upgrade: websocket",
            "Connection: Upgrade",
            f"Sec-WebSocket-Key: {key}",
            "Sec-WebSocket-Version: 13",
            "User-Agent: deepseek-harness-cli/1.0",
        ]
        for k, v in headers.items():
            lines.append(f"{k}: {v}")
        if subprotocols:
            lines.append("Sec-WebSocket-Protocol: " + ", ".join(subprotocols))
        self.sock.sendall(("\r\n".join(lines) + "\r\n\r\n").encode())

        while b"\r\n\r\n" not in self._buf:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise WSError("握手失败：连接被关闭")
            self._buf += chunk
        head, self._buf = self._buf.split(b"\r\n\r\n", 1)
        status_line = head.split(b"\r\n", 1)[0].decode("latin-1")
        if " 101 " not in status_line + " ":
            body = head.decode("latin-1", "replace")
            reason = ""
            for line in body.split("\r\n")[1:]:
                if line.lower().startswith("content-length:"):
                    continue
                reason += line + "\n"
            raise WSError(f"握手被拒绝：{status_line}")

    # -- framing -----------------------------------------------------------
    def _send_frame(self, opcode, payload=b""):
        if self._closed:
            raise WSError("连接已关闭")
        n = len(payload)
        if n < 126:
            header = struct.pack("!BB", 0x80 | opcode, 0x80 | n)
        elif n < 65536:
            header = struct.pack("!BBH", 0x80 | opcode, 0x80 | 126, n)
        else:
            header = struct.pack("!BBQ", 0x80 | opcode, 0x80 | 127, n)
        mask = os.urandom(4)
        masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
        self.sock.sendall(header + mask + masked)

    def _recv_exact(self, n):
        while len(self._buf) < n:
            chunk = self.sock.recv(max(4096, n - len(self._buf)))
            if not chunk:
                raise WSError("连接被对端关闭")
            self._buf += chunk
        out, self._buf = self._buf[:n], self._buf[n:]
        return out

    def _recv_frame(self):
        b0, b1 = self._recv_exact(2)
        opcode = b0 & 0x0F
        n = b1 & 0x7F
        if n == 126:
            n = struct.unpack("!H", self._recv_exact(2))[0]
        elif n == 127:
            n = struct.unpack("!Q", self._recv_exact(8))[0]
        if n > _MAX_PAYLOAD:
            raise WSError(f"帧过大：{n} 字节")
        mask = self._recv_exact(4) if (b1 & 0x80) else None
        data = self._recv_exact(n) if n else b""
        if mask:
            data = bytes(b ^ mask[i & 3] for i, b in enumerate(data))
        return opcode, data

    # -- api ---------------------------------------------------------------
    def send(self, data):
        """Send str (text frame) or bytes (binary frame)."""
        if isinstance(data, str):
            self._send_frame(OP_TEXT, data.encode("utf-8"))
        else:
            self._send_frame(OP_BINARY, data)

    def send_json(self, obj):
        import json
        self.send(json.dumps(obj, ensure_ascii=False))

    def recv(self):
        """Yield ('text', str) / ('binary', bytes); pings answered inline."""
        while True:
            opcode, data = self._recv_frame()
            if opcode == OP_TEXT:
                return "text", data.decode("utf-8", "replace")
            if opcode == OP_BINARY:
                return "binary", data
            if opcode == OP_PING:
                self._send_frame(OP_PONG, data)
                continue
            if opcode == OP_PONG:
                continue
            if opcode == OP_CLOSE:
                self._closed = True
                raise WSError("连接被对端关闭（close frame）")
            if opcode == OP_CONT:
                raise WSError("收到分片帧，本实现不支持分片")
            raise WSError(f"未知 opcode: {opcode}")

    def close(self):
        if not self._closed:
            try:
                self._send_frame(OP_CLOSE, struct.pack("!H", 1000))
            except Exception:
                pass
        self._closed = True
        try:
            self.sock.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()
