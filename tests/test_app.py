"""偽のOllamaを使い、アプリの通信と答えの読み取りを確かめる。"""
import csv
import http.client
import json
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "evaluation")]
import app  # noqa: E402
import evaluate  # noqa: E402
import vlm  # noqa: E402

JPEG = b"\xff\xd8\xff" + b"0" * 100
ANSWER = json.dumps({"candidates": [{"maker": "日産", "model": "サクラ", "reason": "a"},
                                    {"maker": "日産", "model": "奇跡のSUV", "reason": "b"},
                                    {"maker": "日産", "model": "デイズ", "reason": "c"}]}, ensure_ascii=False)


def labels():
    with open(ROOT / "evaluation/labels.csv", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


class FakeOllama(BaseHTTPRequestHandler):
    mode, requests = "ok", []

    def log_message(self, *a):
        pass

    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"models":[{"name":"m:1"}]}')

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.requests.append(body)
        if self.mode == "missing" or (self.mode == "noformat" and "format" in body):
            self.send_response(404 if self.mode == "missing" else 400)
            self.end_headers()
            self.wfile.write(b'{"error":"x"}')
            return
        self.send_response(200)
        self.end_headers()
        text = "???" if self.mode == "garbage" else ANSWER
        for i in range(0, len(text), 7):
            self.wfile.write(json.dumps({"message": {"content": text[i:i + 7]}}).encode() + b"\n")
        if self.mode != "cut":
            self.wfile.write(b'{"done":true,"eval_count":9}\n')


def serve(handler):
    s = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return s


class AppTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ollama, cls.server = serve(FakeOllama), serve(app.Handler)
        app.Handler.host = f"http://127.0.0.1:{cls.ollama.server_address[1]}"
        app.Handler.model, app.Handler.known = "m:1", vlm.known_names()
        cls.port = cls.server.server_address[1]

    @classmethod
    def tearDownClass(cls):
        for s in (cls.ollama, cls.server):
            s.shutdown()
            s.server_close()

    def setUp(self):
        FakeOllama.mode = "ok"
        FakeOllama.requests.clear()

    def call(self, method, path, body=None, headers=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        c.request(method, path, body, headers or {})
        r = c.getresponse()
        data = r.read()
        c.close()
        return r.status, data

    def identify(self):
        status, data = self.call("POST", "/api/identify", JPEG)
        self.assertEqual(status, 200)
        return [d for d in map(json.loads, data.splitlines()) if d["type"] != "progress"]

    def test_candidates_arrive_in_order_and_unknown_name_is_flagged(self):
        d = self.identify()
        self.assertEqual([x["type"] for x in d], ["candidate"] * 3 + ["done"])
        self.assertEqual([x["listed"] for x in d[:3]], [True, False, True])
        m = FakeOllama.requests[0]["messages"]
        self.assertIn("サクラ", m[0]["content"])
        self.assertEqual(len(m[1]["images"]), 1)

    def test_falls_back_when_format_is_not_supported(self):
        FakeOllama.mode = "noformat"
        self.assertEqual(self.identify()[-1]["type"], "done")

    def test_errors_are_explained(self):
        for mode, word in (("missing", "ollama pull"), ("garbage", "読み取れません"), ("cut", "途中で切れ")):
            with self.subTest(mode):
                FakeOllama.mode = mode
                d = self.identify()[-1]
                self.assertEqual(d["type"], "error")
                self.assertIn(word, d["error"])

    def test_rejects_other_sites_and_bad_input(self):
        self.assertEqual(self.call("GET", "/", headers={"Host": "evil.example"})[0], 403)
        self.assertEqual(self.call("POST", "/api/identify", JPEG, {"Origin": "http://evil.example"})[0], 403)
        self.assertEqual(self.call("POST", "/api/identify", b"GIF89a")[0], 415)
        self.assertEqual(self.call("POST", "/api/identify", b"")[0], 413)
        self.assertEqual(self.call("GET", "/../app.py")[0], 404)

    def test_pages_and_status(self):
        for p in ("/", "/app.js", "/style.css", "/samples/car_004.jpg"):
            self.assertEqual(self.call("GET", p)[0], 200, p)
        self.assertTrue(json.loads(self.call("GET", "/api/status")[1])["ok"])


class JudgeTest(unittest.TestCase):
    def test_parse_keeps_finished_candidates_only(self):
        self.assertEqual(len(vlm.parse(ANSWER[:ANSWER.index("デイズ")])), 2)
        self.assertEqual(vlm.parse('{"candidates":[{"maker":"日産","model":""}]}'), [])

    def test_judge(self):
        rows = {r["model"]: r for r in labels()}
        for model, answer, want in (
                ("Prius", "プリウスα", "partial"), ("Prius", "プリウスPHV", "correct"), ("RX", "NX 350h", "wrong"),
                ("CX-5", "CX-50", "wrong"), ("Note", "ノート オーラ", "partial"), ("N-BOX", "N-BOX カスタム", "correct"),
                ("MINI Hatch", "MINI クラブマン", "partial"), ("Fairlady Z", "日産 Z", "correct"),
                ("Wagon R", "ワゴンRスマイル", "partial"), ("Delica D:5", "デリカD:5", "correct")):
            self.assertEqual(evaluate.judge_model(answer, rows[model]), want, answer)

    def test_list_covers_every_answer(self):
        for r in labels():
            self.assertIn(vlm.key(r["model_ja"] or r["model"]), vlm.known_names() | {"エヌボックス", "ミニ", "マツダ3"})


if __name__ == "__main__":
    unittest.main()
