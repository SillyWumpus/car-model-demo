#!/usr/bin/env python3
"""車種識別アプリ。ブラウザの画面とOllamaをつなぐローカルサーバー。Python標準ライブラリだけで動く。"""
import argparse
import json
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import vlm

STATIC = Path(__file__).resolve().parent / "static"
TYPES = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8",
         ".js": "text/javascript; charset=utf-8", ".jpg": "image/jpeg"}
FILES = {"/" + p.relative_to(STATIC).as_posix(): p for p in STATIC.rglob("*") if p.is_file() and p.suffix in TYPES}
MAX_IMAGE = 15 * 1024 * 1024
busy = threading.Lock()


class Handler(BaseHTTPRequestHandler):
    model, host, known = vlm.DEFAULT_MODEL, vlm.DEFAULT_HOST, set()

    def log_message(self, *args):
        pass

    def allowed(self):
        """ほかのWebサイトからこのサーバーを操作されないよう、自分の画面からの通信だけを通す"""
        port = self.server.server_address[1]
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        origin = self.headers.get("Origin")
        return self.headers.get("Host") in hosts and (origin is None or origin in {"http://" + h for h in hosts})

    def reply(self, code, body, ctype="application/json; charset=utf-8"):
        if not isinstance(body, bytes):
            body = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if not self.allowed():
            return self.reply(403, {"error": "許可されていない接続です"})
        path = self.path.split("?")[0]
        if path == "/api/status":
            try:
                names = vlm.installed_models(self.host)
                want = self.model if ":" in self.model else self.model + ":latest"
                if want in names:
                    return self.reply(200, {"ok": True, "model": self.model})
                msg = f"モデル {self.model} がありません。ターミナルで ollama pull {self.model} を実行してください。"
            except vlm.VlmError as e:
                msg = str(e)
            return self.reply(200, {"ok": False, "model": self.model, "error": msg})
        f = FILES.get("/index.html" if path == "/" else path)
        if f is None:
            return self.reply(404, {"error": "見つかりません"})
        self.reply(200, f.read_bytes(), TYPES[f.suffix])

    def do_POST(self):
        if not self.allowed():
            return self.reply(403, {"error": "許可されていない接続です"})
        if self.path != "/api/identify":
            return self.reply(404, {"error": "見つかりません"})
        try:
            size = int(self.headers.get("Content-Length", ""))
        except ValueError:
            size = 0
        if not 0 < size <= MAX_IMAGE:
            self.close_connection = True
            return self.reply(413, {"error": "画像が空か、大きすぎます(上限15MB)。"})
        image = self.rfile.read(size)
        if not image.startswith((b"\xff\xd8\xff", b"\x89PNG\r\n\x1a\n")):
            return self.reply(415, {"error": "JPEGかPNGの画像を選んでください。"})
        if not busy.acquire(blocking=False):
            return self.reply(409, {"error": "ほかの画像を識別中です。終わってから試してください。"})
        try:
            self.identify(image)
        except (BrokenPipeError, ConnectionResetError):
            pass  # 画面側で中止された
        finally:
            busy.release()

    def identify(self, image):
        """候補が1つ書き終わるたびに、1行のJSONとして画面へ送る"""
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()

        def send(d):
            self.wfile.write(json.dumps(d, ensure_ascii=False).encode() + b"\n")
            self.wfile.flush()

        start, text, sent = time.time(), "", 0
        try:
            for piece in vlm.stream(image, self.model, self.host):
                if isinstance(piece, dict):
                    break
                text += piece
                if "}" not in piece:
                    send({"type": "progress"})  # 画面が閉じられたら、ここで気づいて生成を止める
                    continue
                found = vlm.parse(text)
                for c in found[sent:]:
                    c["listed"] = vlm.key(c["model"]) in self.known
                    send({"type": "candidate", **c})
                sent = len(found)
            if sent:
                send({"type": "done", "seconds": round(time.time() - start, 1)})
            else:
                send({"type": "error", "error": "モデルの答えを読み取れませんでした。もう一度試してください。"})
        except vlm.VlmError as e:
            send({"type": "error", "error": str(e)})


def main():
    ap = argparse.ArgumentParser(description="車種識別アプリ")
    ap.add_argument("--model", default=vlm.DEFAULT_MODEL)
    ap.add_argument("--ollama", default=vlm.DEFAULT_HOST, help="Ollamaのアドレス")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    Handler.model, Handler.host, Handler.known = a.model, a.ollama.rstrip("/"), vlm.known_names()
    try:
        server = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    except OSError:
        raise SystemExit(f"ポート{a.port}は使用中です。--port 8766 のように別の番号を指定してください。") from None
    url = f"http://127.0.0.1:{a.port}/"
    print(f"車種識別アプリを起動しました: {url}\nモデル: {a.model}\n終了するには Control + C を押してください。", flush=True)

    def warm():
        try:
            vlm.preload(a.model, Handler.host)
        except (OSError, ValueError):
            pass  # 状態は画面に表示する
    threading.Thread(target=warm, daemon=True).start()
    if not a.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n終了しました。")


if __name__ == "__main__":
    main()
