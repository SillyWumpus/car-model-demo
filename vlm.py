"""モデルへの指示、答えの読み取り、Ollama上のVLMとの通信。アプリと評価で共通に使う。"""
import base64
import json
import re
import unicodedata
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_MODEL = "qwen3.8:27b-mlx"
DEFAULT_HOST = "http://127.0.0.1:11434"

SYSTEM = """あなたは乗用車の車種を見分ける専門家です。画像の中心に大きく写っている乗用車のメーカーと車種名を答えてください。
- 可能性が高い順に、互いに異なる車種の候補を3つ挙げる
- modelには車種名だけを書く(年式・型式・グレードは書かない)。日本で売られている車は日本での車名を使う
- 下の一覧は日本で見かける車名の参考。まず一覧から探し、どれにも当てはまらないときだけ一覧にない車名を書く
- reasonには、画像から見て取れる特徴を日本語で40字以内で書く

{names}"""
USER = 'この車の車種は何ですか。JSONだけを返してください: {"candidates":[{"maker":"","model":"","reason":""}]}'
SCHEMA = {"type": "object", "required": ["candidates"], "properties": {"candidates": {
    "type": "array", "minItems": 3, "maxItems": 3, "items": {
        "type": "object", "required": ["maker", "model", "reason"],
        "properties": {k: {"type": "string"} for k in ("maker", "model", "reason")}}}}}


class VlmError(Exception):
    """利用者にそのまま見せられる説明を持つエラー"""


def tokens(s):
    s = unicodedata.normalize("NFKC", s).lower()
    s = re.sub(r"ハイブリッド|カスタム", " ", s)
    return re.findall(r"[a-z]+|\d+|[ぁ-んァ-ヶー一-龥]+|α", s)


def key(s):
    """表記の揺れ(全角・半角、記号、空白)をならした比較用の文字列"""
    return "".join(tokens(s))


def names_text():
    lines = [x.strip() for x in (HERE / "names_ja.txt").read_text(encoding="utf-8").splitlines()]
    return "\n".join(x for x in lines if x and not x.startswith("#"))


def system_text():
    return SYSTEM.replace("{names}", names_text())


def known_names():
    out = set()
    for line in names_text().splitlines():
        out |= {key(n) for n in re.split(r"[、()]", line.split(":", 1)[1]) if key(n)}
    return out


def parse(text):
    """書き終わった候補だけを取り出す。途中までの出力や、後ろが欠けた出力にも使える。"""
    text = re.sub(r"<think>.*?(</think>|$)", "", text, flags=re.S)
    out, seen, dec = [], set(), json.JSONDecoder()
    for m in re.finditer(r"\{", text):
        try:
            d, _ = dec.raw_decode(text[m.start():])
        except ValueError:
            continue
        if not isinstance(d, dict) or not str(d.get("model") or "").strip():
            continue
        c = {k: str(d.get(k) or "").strip() for k in ("maker", "model", "reason")}
        k = key(c["maker"] + " " + c["model"])
        if k not in seen:
            seen.add(k)
            out.append(c)
    return out[:3]


def _open(host, path, body=None, timeout=600):
    req = urllib.request.Request(host + path, json.dumps(body).encode() if body is not None else None,
                                 {"Content-Type": "application/json"})
    # 同じMacのOllamaと通信するので、プロキシ設定は使わない
    return urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=timeout)


def installed_models(host=DEFAULT_HOST):
    try:
        with _open(host, "/api/tags", timeout=5) as r:
            return [m.get("name", "") for m in json.load(r).get("models", [])]
    except (OSError, ValueError):
        raise VlmError("Ollamaにつながりません。Ollamaを起動してください。") from None


def _messages(image=None):
    user = {"role": "user", "content": USER}
    if image is not None:
        user["images"] = [base64.b64encode(image).decode()]
    # 長い車名一覧は毎回同じなので、画像より前に置いて2枚目以降の読み込みを省けるようにする
    return [{"role": "system", "content": system_text()}, user]


def stream(image, model=DEFAULT_MODEL, host=DEFAULT_HOST):
    """出力の断片(文字列)を順に返し、最後にOllamaの統計(dict)を返す。"""
    body = {"model": model, "stream": True, "keep_alive": "30m", "messages": _messages(image),
            "options": {"temperature": 0, "num_ctx": 8192, "num_predict": 600}}
    # モデルが対応していない指定は外して、もう一度試す
    for extra in ({"think": False, "format": SCHEMA}, {"think": False}, {"format": SCHEMA}, {}):
        try:
            res = _open(host, "/api/chat", {**body, **extra})
            break
        except urllib.error.HTTPError as e:
            msg = e.read().decode(errors="replace")[:300]
            if e.code == 404:
                raise VlmError(f"モデル {model} がありません。ターミナルで ollama pull {model} を実行してください。") from None
            if e.code != 400 or not extra:
                raise VlmError(f"Ollamaがエラーを返しました({e.code}): {msg}") from None
        except OSError:
            raise VlmError("Ollamaにつながりません。Ollamaを起動してください。") from None
    try:
        with res:
            for line in res:
                d = json.loads(line)
                if d.get("error"):
                    raise VlmError(f"Ollamaがエラーを返しました: {d['error']}")
                piece = d.get("message", {}).get("content", "")
                if piece:
                    yield piece
                if d.get("done"):
                    yield d
                    return
    except (OSError, ValueError):
        pass
    raise VlmError("Ollamaとの通信が途中で切れました。もう一度試してください。")


def preload(model=DEFAULT_MODEL, host=DEFAULT_HOST):
    """モデルと車名一覧をあらかじめ読み込んでおく(1枚目の待ち時間を短くする)"""
    body = {"model": model, "stream": False, "keep_alive": "30m", "think": False, "messages": _messages(),
            "options": {"num_ctx": 8192, "num_predict": 1}}
    with _open(host, "/api/chat", body) as r:
        r.read()
