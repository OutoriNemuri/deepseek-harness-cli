"""PTY smoke test for dsh/screen.py — 用最小 VT 解析器还原屏幕快照。

python3 tests/tui_test.py
"""
import fcntl
import os
import pty
import re
import select
import struct
import sys
import termios
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CHILD = r"""
import sys, time
sys.path.insert(0, %r)
from dsh.screen import Screen

def status():
    return "deepseek-flash · effort=high · dsh"

sc = Screen(status=status)
assert sc.attach(), "attach failed"
seq = ["", "hello", "world", "bravo tricot", "x" * 200]
for i in range(400):
    sc.write("line %%d: %%s\n" %% (i, seq[i %% len(seq)]))
sc.begin_stream("输出中…")
sc.write("streaming partial token")
for i in range(3):
    sc.tokens(down=100 * (i + 1))
    time.sleep(0.05)
sc.write(" ok\n")
sc.end_stream()
line = sc.input("› ")
sc.write("got: " + line + "\n")
open("/tmp/dsh_tui_result.txt", "w").write(line)
time.sleep(1.0)
sc.detach()
print("DONE:" + line)
""" % (ROOT,)

ANSI = re.compile(r"\x1b\[([0-9;?]*)([A-Za-z])")


class Term:
    def __init__(self, rows, cols):
        self.rows, self.cols = rows, cols
        self.grid = [[" "] * cols for _ in range(rows)]
        self.r = self.c = 0

    def feed(self, data):
        i = 0
        while i < len(data):
            ch = data[i]
            if ch == "\x1b":
                m = ANSI.match(data, i)
                if m:
                    self._csi(m.group(1), m.group(2))
                    i = m.end()
                    continue
                if data[i + 1:i + 2] == "D":
                    if self.r == self.rows - 1:
                        self.grid.pop(0)
                        self.grid.append([" "] * self.cols)
                    else:
                        self.r += 1
                    i += 2
                    continue
                if data[i + 1:i + 2] == "M":
                    if self.r == 0:
                        self.grid.pop()
                        self.grid.insert(0, [" "] * self.cols)
                    else:
                        self.r -= 1
                    i += 2
                    continue
                i += 1
                continue
            if ch == "\n":
                if self.r == self.rows - 1:
                    self.grid.pop(0)
                    self.grid.append([" "] * self.cols)
                else:
                    self.r += 1
            elif ch == "\r":
                self.c = 0
            elif ch == "\b":
                self.c = max(self.c - 1, 0)
            elif ch >= " ":
                if 0 <= self.r < self.rows and 0 <= self.c < self.cols:
                    self.grid[self.r][self.c] = ch
                self.c += 1
            i += 1

    def _csi(self, params, cmd):
        nums = [int(p) for p in params.split(";") if p.isdigit()] if params else []
        if cmd == "H":
            self.r = (nums[0] - 1) if nums else 0
            self.c = (nums[1] - 1) if len(nums) > 1 else 0
            self.r = max(0, min(self.r, self.rows - 1))
            self.c = max(0, min(self.c, self.cols - 1))
        elif cmd == "K":
            for x in range(self.c, self.cols):
                self.grid[self.r][x] = " "
        elif cmd == "J":
            for y in range(self.rows):
                self.grid[y] = [" "] * self.cols
        elif cmd == "S":
            n = nums[0] if nums else 1
            for _ in range(n):
                self.grid.pop(0)
                self.grid.append([" "] * self.cols)

    def text(self):
        return "\n".join("".join(row).rstrip() for row in self.grid)


def main():
    rows, cols = 20, 80
    pid, fd = pty.fork()
    if pid == 0:
        os.environ["TERM"] = "xterm-256color"
        fcntl.ioctl(0, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))
        os.execv(sys.executable, [sys.executable, "-c", CHILD])
    fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))
    term = Term(rows, cols)
    out = b""
    phase = 0

    def pump(dur):
        """在等待期间继续读 pty，保持终端状态最新。"""
        nonlocal out
        end_t = time.time() + dur
        while time.time() < end_t:
            r2, _, _ = select.select([fd], [], [], 0.05)
            if not r2:
                continue
            try:
                ch2 = os.read(fd, 65536)
            except OSError:
                return
            if not ch2:
                return
            out += ch2
            term.feed(ch2.decode("utf-8", "replace"))

    snaps = {}
    deadline = time.time() + 25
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
        if phase == 0 and b"\xe2\x80\xba" in out:          # 提示符出现
            time.sleep(0.15)
            snaps["idle"] = term.text()
            os.write(fd, b"\x1b[5~")                        # PgUp 回看
            phase = 1
        elif phase == 1:
            pump(1.0)
            snaps["scrolled"] = term.text()
            os.write(fd, b"\x1b[6~")                        # PgDn 回来
            phase = 2
        elif phase == 2:
            pump(1.0)
            snaps["back"] = term.text()
            os.write(fd, "你好 dsh".encode())
            phase = 3
        elif phase == 3 and b"\xe4\xbd\xa0\xe5\xa5\xbd dsh" in out:   # 回显已画全
            time.sleep(0.25)
            snaps["typed"] = term.text()
            os.write(fd, b"\r")
            phase = 4
        elif phase == 4 and b"got:" in out:
            time.sleep(0.2)
            snaps["after"] = term.text()
            phase = 5
        elif phase == 5 and b"DONE:" in out:
            break
    try:
        os.close(fd)
    except OSError:
        pass

    ok = True
    idle = snaps.get("idle", "").splitlines()
    typed = snaps.get("typed", "").splitlines()
    after = snaps.get("after", "").splitlines()
    print("== idle ==")
    print(snaps.get("idle", "(none)"))
    print("== typed tail ==")
    print("\n".join(typed[-3:]))
    print("== after tail ==")
    print("\n".join(after[-4:]))

    if not idle or "›" not in idle[-1]:
        print("FAIL: idle 时输入框不在最后一行：%r" % idle[-2:])
        ok = False
    if not idle or "deepseek-flash" not in idle[-2]:
        print("FAIL: idle 时状态行不在输入框上方：%r" % idle[-2:])
        ok = False
    if not typed or "你好 dsh" not in typed[-1]:
        print("FAIL: 输入的文本没有画在最后一行：%r" % typed[-2:])
        ok = False
    joined = "\n".join(after)
    if "got: 你好 dsh" not in joined:
        print("FAIL: 提交后的输出没有进滚动区")
        ok = False
    if not after or "deepseek-flash" not in after[-1]:
        print("FAIL: 提交后状态行没有回到倒数第二行：%r" % after[-2:])
        ok = False
    if "line 399" in joined:
        print("OK: scrollback 仍在末尾行附近（滚动正常）")
    if "line 399" not in snaps.get("idle", ""):
        print("FAIL: idle 时最后一行内容不是 399")
        ok = False
    sc = snaps.get("scrolled", "")
    if "回看" not in sc or "line 399" in sc:
        print("FAIL: PgUp 没把内容翻到更早的历史（可能仍然只保留一屏）")
        ok = False
    else:
        earliest = [l for l in sc.splitlines() if l.strip().startswith("line ")]
        print("OK: PgUp 后首行 =", earliest[0].strip() if earliest else "?")
    back = snaps.get("back", "")
    if "line 399" not in back:
        print("FAIL: PgDn 没有回到最新内容")
        ok = False
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
