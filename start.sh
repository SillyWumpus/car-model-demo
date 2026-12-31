#!/bin/bash
# アプリを起動する。
#   bash start.sh [Ollamaのモデル名]    ローカルで始める
#   bash start.sh gemini [モデル名]     クラウド(Gemini)で始める。Ollamaは不要
cd "$(dirname "$0")" || exit 1
command -v python3 >/dev/null || { echo "python3が見つかりません"; exit 1; }
if [ "$1" = gemini ]; then
  exec python3 app.py --backend gemini ${2:+--gemini-model "$2"}
fi
command -v ollama >/dev/null || { echo "Ollamaが見つかりません。https://ollama.com/download から入れてください(クラウドだけを使う場合は bash start.sh gemini)"; exit 1; }
MODEL="${1:-qwen3.8:27b-mlx}"
ollama list >/dev/null 2>&1 || { echo "Ollamaが起動していません。Ollamaを起動してから、もう一度実行してください"; exit 1; }
ollama show "$MODEL" >/dev/null 2>&1 || ollama pull "$MODEL" || exit 1
exec python3 app.py --model "$MODEL"
