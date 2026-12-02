#!/usr/bin/env bash
# Установка на Linux / macOS:  bash install.sh
set -euo pipefail

ROOT="${AI_CHECK_HOME:-$HOME/ai-text-check-env}"
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL="desklib/ai-text-detector-v1.01"

command -v python3 >/dev/null || { echo "Нужен Python 3.10+ (python3)."; exit 1; }
mkdir -p "$ROOT"
[ -d "$ROOT/venv" ] || python3 -m venv "$ROOT/venv"
"$ROOT/venv/bin/pip" install --upgrade pip
if [ "$(uname)" = "Linux" ] && ! command -v nvidia-smi >/dev/null; then
  echo "NVIDIA GPU не найдена - ставлю версию torch для процессора."
  "$ROOT/venv/bin/pip" install torch --index-url https://download.pytorch.org/whl/cpu
else
  "$ROOT/venv/bin/pip" install torch
fi
"$ROOT/venv/bin/pip" install transformers huggingface_hub python-docx

cp "$HERE/ai_report.py" "$ROOT/ai_report.py"

echo "Скачиваю модель $MODEL (~1.7 ГБ), единственное обращение к сети..."
"$ROOT/venv/bin/python" -c "from huggingface_hub import snapshot_download; snapshot_download('$MODEL'); print('model OK')"

printf '#!/usr/bin/env bash\nHF_HUB_OFFLINE=1 PYTHONUTF8=1 exec "%s/venv/bin/python" "%s/ai_report.py" "$@"\n' "$ROOT" "$ROOT" > "$ROOT/aireport"
chmod +x "$ROOT/aireport"

"$ROOT/venv/bin/python" -c "import torch; print('CUDA доступна:', torch.cuda.is_available())"
echo
echo "Готово. Запуск:  $ROOT/aireport работа.docx --skip-quotes --threshold 0.3"
