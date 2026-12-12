#!/bin/sh
# 把 dsh 安装到 PATH（默认 ~/.local/bin）
set -e
SRC="$(cd "$(dirname "$0")" && pwd)"
BIN="${BIN:-$HOME/.local/bin}"
mkdir -p "$BIN"
cat > "$BIN/dsh" <<WRAP
#!/bin/sh
exec python3 "$SRC/dsh.py" "\$@"
WRAP
chmod +x "$BIN/dsh"
echo "installed: $BIN/dsh"
case ":$PATH:" in
  *":$BIN:"*) ;;
  *) echo "提示：把 $BIN 加入 PATH ->  export PATH=\"$BIN:\$PATH\"" ;;
esac
[ -n "$DEEPSEEK_API_KEY" ] || echo "提示：export DEEPSEEK_API_KEY=sk-...  或  dsh config set api_key sk-..."
