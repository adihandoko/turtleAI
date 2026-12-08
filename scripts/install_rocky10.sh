#!/usr/bin/env bash
# TurtleAI Rocky Linux 10 local setup helper (review before running).
# Does NOT modify OS thermal settings or run background daemons.

set -euo pipefail

echo "[TurtleAI] Checking Rocky Linux 10 prerequisites..."
for cmd in /usr/bin/python3 git podman pytest; do
    if ! command -v "$cmd" >/dev/null 2>&1; then
        echo "[ERROR] Required tool not found: $cmd"
        exit 1
    fi
done

echo "[TurtleAI] Verifying Python dependencies..."
/usr/bin/python3 -c "import yaml, click, pydantic"

echo "[TurtleAI] Installing 'turtle' CLI wrapper into ~/.local/bin/turtle (100% offline)..."
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "$HOME/.local/bin"
cat > "$HOME/.local/bin/turtle" <<EOF
#!/usr/bin/python3
import sys
sys.path.insert(0, "${PROJECT_DIR}")
from turtleai.cli.commands import main
if __name__ == "__main__":
    main()
EOF
chmod +x "$HOME/.local/bin/turtle"

echo "[TurtleAI] Running diagnostics..."
"$HOME/.local/bin/turtle" doctor

echo "[TurtleAI] Setup complete. Run 'turtle --help' or 'pytest -v'."
