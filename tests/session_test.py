"""session.py 单元测试 + REPL 端到端（/undo /cost /compact）。

python3 tests/session_test.py
"""
import fcntl
import json
import os
import pty
import select
import struct
import subprocess
import sys
import termios
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
from tui_test import Term  # noqa: E402

from dsh import session as SS  # noqa: E402
from dsh.usage import UsageLedger, normalize_usage  # noqa: E402

PORT = 8738


def unit_tests():
    ok = True

    def check(cond, label):
        nonlocal ok
        print(("PASS " if cond else "FAIL ") + label)
        ok = ok and bool(cond)

    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "u1"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "u2"},
        {"role": "assistant", "content": "a2", "tool_calls": [{"id": "c"}]},
        {"role": "tool", "content": "t"},
        {"role": "assistant", "content": "a3"},
    ]
    sy, head, tail = SS.compact_messages(msgs, keep_tail=1)
    check(len(sy) == 1 and sy[0]["content"] == "sys", "system 消息单独保留")
    check([m["content"] for m in head] == ["u1", "a1"], "head = 早期消息")
    check([m["content"] for m in tail] == ["u2", "a2", "t", "a3"],
          "tail 是从 user 开始的连续末尾片段")
    big = [json.loads(json.dumps(m)) for m in msgs]
    for m in big[1:3]:
        m["content"] = m["content"] + "x" * 2000
    sy2, head2, tail2 = SS.compact_messages(big, keep_tail=1)
    rebuilt = SS.rebuild_after_compact(sy2, "摘要", tail2)
    check(SS.estimate_tokens(rebuilt) < SS.estimate_tokens(big), "压缩后 token 估算下降")

    # 软换行继承颜色（否则续行丢色）
    from dsh.screen import _wrap, _ANSI, cell_width
    colored = "\033[36m" + "很长的一行彩色文字" * 4 + "\033[0m"
    segs = _wrap(colored, 16)
    check(len(segs) > 1 and all(seg.startswith("\033[36m") for seg in segs),
          "软换行：每一段都带当前颜色")
    check(all(cell_width(_ANSI.sub("", seg)) <= 16 for seg in segs), "软换行：每段宽度不超限")
    mixed = "\033[1;33m黄\033[0;32m" + "绿" * 30
    segs2 = _wrap(mixed, 10)
    check(all(seg.startswith("\033[32m") for seg in segs2[1:]), "软换行：复位后的新颜色继承正确")

    # checkpoints
    SS.UNDO_PATH = tempfile.mktemp(suffix=".json")
    SS.clear_checkpoints()
    SS.push_checkpoint(msgs[:2], "第一句")
    SS.push_checkpoint(msgs[:4], "第二句")
    check(len(SS.load_checkpoints()) == 2, "push_checkpoint 追加")
    item = SS.pop_checkpoint()
    check(item["text"] == "第二句" and len(item["messages"]) == 4, "pop_checkpoint 弹出最后一个")
    check(len(SS.load_checkpoints()) == 1, "弹出后剩 1 个")
    SS.pop_checkpoint()
    check(SS.pop_checkpoint() is None, "空栈返回 None")
    os.unlink(SS.UNDO_PATH) if os.path.exists(SS.UNDO_PATH) else None

    # cost_report
    led = UsageLedger()
    led.add("deepseek-flash", normalize_usage(
        {"prompt_tokens": 1000, "completion_tokens": 200,
         "prompt_cache_hit_tokens": 100, "total_tokens": 1200}))
    led.add("deepseek-v4-pro", normalize_usage(
        {"prompt_tokens": 500, "completion_tokens": 100, "total_tokens": 600}))
    rows = SS.cost_report(led)
    check(rows[-1][0] == "合计" and rows[-1][2] == "1,800", "cost_report 合计行")
    return ok


def e2e(env):
    srv = subprocess.Popen([sys.executable, os.path.join(HERE, "mock_server.py"), str(PORT)],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(0.6)
    rows, cols = 30, 96
    env["DEEPSEEK_API_KEY"] = "sk-dummy"
    env["DSH_CONFIG"] = tempfile.mktemp(suffix=".json")
    env["DSH_UNDO"] = tempfile.mktemp(suffix=".json")
    env["TERM"] = "xterm-256color"
    env.pop("NO_COLOR", None)
    env["DSH_COLOR"] = "1"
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
    buf_all = []

    def pump(until_pred, timeout=20):
        nonlocal out
        end = time.time() + timeout
        while time.time() < end:
            r, _, _ = select.select([fd], [], [], 0.05)
            if r:
                try:
                    chunk = os.read(fd, 65536)
                except OSError:
                    return False
                if not chunk:
                    return False
                out += chunk
                term.feed(chunk.decode("utf-8", "replace"))
                buf_all.append(term.text())
            if until_pred():
                return True
        return False

    def ready():
        lines = [l for l in term.text().splitlines() if l.strip()]
        return bool(lines) and lines[-1].strip().startswith("›")

    def settle(timeout=5):
        """等屏幕稳定且输入框就绪，再发键（TCSAFLUSH 会丢弃中途/提前的输入）。"""
        end = time.time() + timeout
        last = None
        stable_since = None
        while time.time() < end:
            pump(lambda: False, 0.05)
            cur = term.text()
            if ready() and cur == last:
                if stable_since is None:
                    stable_since = time.time()
                elif time.time() - stable_since >= 0.3:
                    return True
            else:
                stable_since = None
            last = cur
        return ready()

    def send(text):
        settle()
        os.write(fd, text.encode())

    ok = True
    try:
        ok &= pump(lambda: "›" in term.text(), 15)
        # 两轮对话
        for i in range(2):
            send("你好")
            pump(lambda: "你好" in term.text(), 5)
            send("\r")
            ok &= pump(lambda: term.text().count("total 30") >= i + 1, 20)
            settle()
        # /cost
        send("/cost\r")
        ok &= pump(lambda: "合计" in term.text(), 10)
        cost_ok = "合计" in term.text() and "deepseek-flash" in term.text()
        print("PASS /cost 输出分模型费用表" if cost_ok else "FAIL /cost")
        ok &= cost_ok
        # /compact 1
        send("/compact 1\r")
        ok &= pump(lambda: "上下文已压缩" in "".join(buf_all), 20)
        comp_ok = "上下文已压缩" in "".join(buf_all)
        print("PASS /compact 压缩上下文" if comp_ok else "FAIL /compact")
        if not comp_ok:
            print("---- screen at failure ----")
            print(term.text())
        ok &= comp_ok
        # /undo
        send("/undo\r")
        ok &= pump(lambda: "已回滚" in "".join(buf_all), 10)
        undo_ok = "已回滚" in "".join(buf_all)
        print("PASS /undo 回滚" if undo_ok else "FAIL /undo")
        ok &= undo_ok
        send("/exit\r")
        pump(lambda: "再见" in "".join(buf_all), 5)
    finally:
        try:
            os.kill(pid, 9)
        except OSError:
            pass
        srv.terminate()
        try:
            os.unlink(env["DSH_CONFIG"])
        except OSError:
            pass
    return ok


def spinner_test():
    """等待模型（没有流式输出）时，转轮也要自己转：靠后台 0.1s 的动画线程。"""
    child = r'''
import sys, time
sys.path.insert(0, %r)
from dsh.screen import Screen
sc = Screen(status=lambda: "deepseek-flash")
assert sc.attach()
sc.begin_stream("思考中…")
time.sleep(0.7)
sc.end_stream()
sc.detach()
''' % ROOT
    pid, fd = pty.fork()
    if pid == 0:
        fcntl.ioctl(0, termios.TIOCSWINSZ, struct.pack("HHHH", 24, 80, 0, 0))
        os.execv(sys.executable, [sys.executable, "-c", child])
    fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", 24, 80, 0, 0))
    data = b""
    end = time.time() + 3
    while time.time() < end:
        r, _, _ = select.select([fd], [], [], 0.1)
        if r:
            try:
                ch = os.read(fd, 65536)
            except OSError:
                break
            if not ch:
                break
            data += ch
            if b"\x1b[?1049l" in data:
                break
    frames = {ch for ch in "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏" if ch.encode() in data}
    ok = len(frames) >= 3
    print(("PASS " if ok else "FAIL ") + f"等待时转轮自转（看到 {len(frames)} 帧）")
    return ok


def scroll_keys_test():
    """没有 PgUp/PgDn 时的替代键：Ctrl-P/N、Esc k/j/g。"""
    child = r'''
import sys, time
sys.path.insert(0, %r)
from dsh.screen import Screen
sc = Screen(status=lambda: "deepseek-flash · effort=high · dsh")
sc.attach()
for i in range(400):
    sc.write("line %%d: hello\n" %% i)
line = sc.input("\u203a ")
sc.write("got: " + line + "\n")
time.sleep(0.3)
sc.detach()
''' % ROOT
    rows, cols = 24, 80
    pid, fd = pty.fork()
    if pid == 0:
        fcntl.ioctl(0, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))
        os.execv(sys.executable, [sys.executable, "-c", child])
    fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))
    term = Term(rows, cols)

    def pump(sec):
        end = time.time() + sec
        while time.time() < end:
            r, _, _ = select.select([fd], [], [], 0.05)
            if r:
                try:
                    ch = os.read(fd, 65536)
                except OSError:
                    return
                if not ch:
                    return
                term.feed(ch.decode("utf-8", "replace"))

    def first_line():
        lines = [l for l in term.text().splitlines() if l.strip().startswith("line ")]
        return lines[0].strip() if lines else ""

    def status():
        for l in reversed(term.text().splitlines()):
            if "deepseek-flash" in l:
                return l
        return ""

    def ready():
        # 输入框真的就绪：末行是 › （setraw(TCSAFLUSH) 之前的按键会被丢掉）
        lines = [l for l in term.text().splitlines() if l.strip()]
        return bool(lines) and lines[-1].strip().startswith("›")

    def wait_for(pred, timeout=4):
        end = time.time() + timeout
        while time.time() < end:
            if pred():
                return True
            pump(0.1)
        return pred()

    ok = True
    ok &= wait_for(ready, 8)
    time.sleep(0.15)
    os.write(fd, b"\x10")                      # Ctrl-P
    ok &= wait_for(lambda: first_line().startswith("line 359") and "↑ 回看" in status())
    os.write(fd, b"\x0e")                      # Ctrl-N
    ok &= wait_for(lambda: first_line().startswith("line 379") and "↑ 回看" not in status())
    os.write(fd, b"\x1bk")                     # Esc k
    ok &= wait_for(lambda: first_line().startswith("line 359"))
    os.write(fd, b"\x1bj")                     # Esc j
    ok &= wait_for(lambda: first_line().startswith("line 379"))
    os.write(fd, b"\x1bg")                     # Esc g 顶部
    ok &= wait_for(lambda: first_line().startswith("line 1") and "378" in status())
    print(("PASS " if ok else "FAIL ") + "替代滚动键 Ctrl-P/N、Esc k/j/g"
          + ("" if ok else " :: first=%r status=%r" % (first_line(), status())))
    os.write(fd, b"ok\r")
    pump(0.5)
    try:
        os.kill(pid, 9)
    except OSError:
        pass
    return ok


def main():
    ok = unit_tests()
    if not ok:
        print("RESULT: FAIL (unit)")
        return 1
    ok = spinner_test() and ok
    ok = scroll_keys_test() and ok
    ok = e2e(dict(os.environ)) and ok
    print("RESULT: PASS" if ok else "RESULT: FAIL (e2e)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
