"""端到端：真 REPL + mock 服务，检查输入框常驻底部、流式输出进滚动区。

python3 tests/repl_test.py
"""
import fcntl
import os
import pty
import select
import struct
import subprocess
import sys
import termios
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from tui_test import Term  # noqa: E402

PORT = 8737


def main():
    srv = subprocess.Popen([sys.executable, os.path.join(HERE, "mock_server.py"), str(PORT)],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(0.6)
    rows, cols = 24, 90
    env = dict(os.environ)
    env["DEEPSEEK_API_KEY"] = "sk-dummy"
    env["DSH_CONFIG"] = "/tmp/dsh_e2e_config.json"
    env["TERM"] = "xterm-256color"
    env.pop("NO_COLOR", None)   # 测试要看颜色
    env["DSH_COLOR"] = "1"      # 环境可能重新注入 NO_COLOR，用 DSH_COLOR 强制上色
    pid, fd = pty.fork()
    if pid == 0:
        fcntl.ioctl(0, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))
        os.chdir(ROOT)
        os.execve(sys.executable, [sys.executable, "dsh.py",
                                   "--base-url", f"http://127.0.0.1:{PORT}",
                                   "--no-safety", "repl"], env)
    fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))
    term = Term(rows, cols)
    out = b""
    snaps = {}
    phase = 0
    deadline = time.time() + 40
    try:
        while time.time() < deadline:
            r, _, _ = select.select([fd], [], [], 0.05)
            if r:
                try:
                    chunk = os.read(fd, 65536)
                except OSError:
                    break
                if not chunk:
                    break
                out += chunk
                term.feed(chunk.decode("utf-8", "replace"))
            if phase == 0 and b"\xe2\x80\xba" in out:
                time.sleep(0.4)
                snaps["welcome"] = term.text()
                os.write(fd, "你好".encode())
                phase = 1
            elif phase == 1 and b"\xe4\xbd\xa0\xe5\xa5\xbd" in out:
                time.sleep(0.2)
                os.write(fd, b"\r")
                phase = 2
            elif phase == 2 and b"total 30" in out:
                snap_deadline = time.time() + 6
                while time.time() < snap_deadline:
                    r2, _, _ = select.select([fd], [], [], 0.1)
                    if r2:
                        try:
                            ch2 = os.read(fd, 65536)
                        except OSError:
                            break
                        if not ch2:
                            break
                        out += ch2
                        term.feed(ch2.decode("utf-8", "replace"))
                    lines = term.text().splitlines()
                    if lines and lines[-1].startswith("›"):
                        break
                snaps["answer"] = term.text()
                os.write(fd, b"/exit\r")
                phase = 3
            elif phase == 3 and b"\xe5\x86\x8d\xe8\xa7\x81" in out:  # 再见
                break
    finally:
        try:
            os.close(fd)
        except OSError:
            pass
        srv.terminate()

    ok = True
    welcome = (snaps.get("welcome") or "").splitlines()
    answer = (snaps.get("answer") or "").splitlines()
    print("== welcome ==")
    print(snaps.get("welcome", "(none)"))
    print("== answer ==")
    print(snaps.get("answer", "(none)"))
    if not welcome or not welcome[-1].startswith("›"):
        print("FAIL: 欢迎界面输入框不在最后一行")
        ok = False
    if not answer or not answer[-1].startswith("›"):
        print("FAIL: 回答结束后输入框没回到最后一行：%r" % (answer[-2:] if answer else None))
        ok = False
    body = "\n".join(answer)
    for need in ("mock 回答", "第一行", "print('hi')", "total 30"):
        if need not in body:
            print("FAIL: 输出里缺少 %r" % need)
            ok = False
    if b"\x1b[96m" not in out and b"\x1b[94m" not in out:
        print("FAIL: 回答没有 ANSI 颜色（Markdown 未渲染）")
        ok = False
    if "• 第一行" not in body and "第一行" not in body:
        print("FAIL: 列表未渲染")
        ok = False
    if "deepseek-flash" not in body:
        print("FAIL: 状态行没显示模型信息")
        ok = False
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
