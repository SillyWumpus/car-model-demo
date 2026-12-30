#!/bin/bash
# アプリを起動する。使い方: bash start.sh [モデル名]
cd "$(dirname "$0")" || exit 1
command -v ollama >/dev/null || { echo "Ollamaが見つかりません。https://ollama.com/download から入れてください"; exit 1; }
command -v python3 >/dev/null || { echo "python3が見つかりません"; exit 1; }
MODEL="${1:-qwen3.8:27b-mlx}"
ollama list >/dev/null 2>&1 || { echo "Ollamaが起動していません。Ollamaを起動してから、もう一度実行してください"; exit 1; }
ollama show "$MODEL" >/dev/null 2>&1 || ollama pull "$MODEL" || exit 1
exec python3 app.py --model "$MODEL"
