#!/usr/bin/env python3
"""
ホスト上の Python から、Docker で公開している Ollama API に接続して gemma4:26b を使う例。

前提:
  - README の手順どおりコンテナが起動し、11434 がホストにマップされていること
  - コンテナ内で `ollama run gemma4:26b` 相当のモデルが利用可能であること

環境変数:
  OLLAMA_HOST  既定は http://127.0.0.1:11434（リモートなら http://ホスト:11434）
"""

from __future__ import annotations

import argparse
import os
import sys

import ollama

DEFAULT_MODEL = "gemma4:26b"


def _client():
    host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
    return ollama.Client(host=host)


def chat(model: str, user_message: str) -> str:
    client = _client()
    response = client.chat(
        model=model,
        messages=[{"role": "user", "content": user_message}],
    )
    msg = response.get("message") or {}
    return (msg.get("content") or "").strip()


def generate(model: str, prompt: str) -> str:
    client = _client()
    response = client.generate(model=model, prompt=prompt)
    return (response.get("response") or "").strip()


def main() -> int:
    parser = argparse.ArgumentParser(description="Ollama (gemma4) を Python から呼び出す")
    parser.add_argument(
        "-m",
        "--model",
        default=DEFAULT_MODEL,
        help=f"モデル名（既定: {DEFAULT_MODEL}）",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_chat = sub.add_parser("chat", help="チャット API（推奨）")
    p_chat.add_argument("message", nargs="?", help="ユーザー発話（省略時は標準入力）")

    p_gen = sub.add_parser("generate", help="テキスト生成 API")
    p_gen.add_argument("prompt", nargs="?", help="プロンプト（省略時は標準入力）")

    args = parser.parse_args()
    client = _client()

    try:
        client.list()
    except Exception as e:
        print(f"Ollama に接続できません ({os.environ.get('OLLAMA_HOST', 'http://127.0.0.1:11434')}): {e}", file=sys.stderr)
        return 1

    if args.cmd == "chat":
        text = args.message
        if not text:
            text = sys.stdin.read().strip()
        if not text:
            print("メッセージが空です。", file=sys.stderr)
            return 2
        print(chat(args.model, text))
        return 0

    if args.cmd == "generate":
        text = args.prompt
        if not text:
            text = sys.stdin.read().strip()
        if not text:
            print("プロンプトが空です。", file=sys.stderr)
            return 2
        print(generate(args.model, text))
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
