"""クラウドのGemini APIに車の画像を渡し、車種の候補を受け取る。指示と答えの形式はローカル(vlm.py)と同じ。"""
import base64
import json
import os
import ssl
import time
import urllib.error
import urllib.request

import vlm
from vlm import VlmError

DEFAULT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_HOST = "https://generativelanguage.googleapis.com"
KEY_FILE = vlm.HERE / ".env"
KEY_NAME = "GEMINI_API_KEY"
NO_KEY = f"GeminiのAPIキーがありません。READMEの手順で {KEY_NAME} を設定してください。"
RETRY_WAIT = (2, 5)  # 混雑(503など)のときに待つ秒数。この回数だけやり直す


def api_key():
    """環境変数、なければこのフォルダの .env から読む。キーは画面にもログにも出さない。"""
    value = os.environ.get(KEY_NAME, "").strip()
    if value or not KEY_FILE.is_file():
        return value
    for line in KEY_FILE.read_text(encoding="utf-8-sig").splitlines():
        name, eq, v = line.strip().removeprefix("export ").partition("=")
        if eq and name.strip() == KEY_NAME:
            return v.strip().strip("\"'")
    return ""


def _open(host, path, body=None, timeout=120):
    k = api_key()
    if not k:
        raise VlmError(NO_KEY)
    if not (k.isascii() and k.isprintable()):
        raise VlmError(f"{KEY_NAME} に使えない文字が入っています。設定を確かめてください。")
    # キーはURLではなくヘッダーで送り、記録に残りにくくする
    req = urllib.request.Request(host + path, json.dumps(body).encode() if body is not None else None,
                                 {"Content-Type": "application/json", "x-goog-api-key": k})
    return urllib.request.urlopen(req, timeout=timeout)


class Busy(VlmError):
    """時間をおけば直る見込みのあるエラー"""


def _message(e):
    raw = e.read().decode(errors="replace")
    try:
        return json.loads(raw)["error"]["message"]
    except (ValueError, KeyError, TypeError):
        return raw


def _explain(code, msg, model):
    """Geminiのエラーを、利用者が次にすることの分かる文にする"""
    if code in (401, 403) or "api key" in msg.lower():
        return VlmError(f"GeminiのAPIキーが使えません({code})。{KEY_NAME} の値と、キーの制限を確かめてください。")
    if code == 404:
        return VlmError(f"Geminiのモデル {model} が見つかりません。モデル名を確かめてください。")
    if code == 429:
        return VlmError(f"Geminiの利用上限に達したか、{model} が今のプランで使えません。時間をおくか、別のモデルを試してください。")
    if code >= 500:
        return Busy(f"Geminiが混み合っています({code})。時間をおいて試してください。")
    return VlmError(f"Geminiがエラーを返しました({code}): {msg[:300]}")


def _unreachable(e):
    if isinstance(getattr(e, "reason", e), ssl.SSLCertVerificationError):
        return VlmError("Geminiとの安全な接続を確かめられません。python.orgのPythonの場合は、"
                        "「アプリケーション」のPythonフォルダにある Install Certificates.command を実行してください。")
    return VlmError("Geminiにつながりません。インターネット接続を確かめてください。")


def check(model=DEFAULT_MODEL, host=DEFAULT_HOST):
    """キーとモデル名が使えるかを確かめる。画像は送らず、トークンも使わない。"""
    try:
        with _open(host, f"/v1beta/models/{model}", timeout=10) as r:
            r.read()
    except urllib.error.HTTPError as e:
        raise _explain(e.code, _message(e), model) from None
    except OSError as e:
        raise _unreachable(e) from None


def stream(image, model=DEFAULT_MODEL, host=DEFAULT_HOST):
    """出力の断片(文字列)を順に返し、最後に使用量(dict)を返す。"""
    mime = "image/png" if image.startswith(b"\x89PNG") else "image/jpeg"
    body = {
        "systemInstruction": {"parts": [{"text": vlm.system_text()}]},
        "contents": [{"role": "user", "parts": [
            {"inlineData": {"mimeType": mime, "data": base64.b64encode(image).decode()}}, {"text": vlm.USER}]}],
        "store": False,  # 有料の新しいプロジェクトでは、指定しないと送った内容がログに保存される
        # 考える分のトークンも上限に含まれるので、答えの長さより余裕を持たせる
        "generationConfig": {"maxOutputTokens": 4096, "thinkingConfig": {"thinkingLevel": "low"},
                             "responseFormat": {"text": {"mimeType": "APPLICATION_JSON", "schema": vlm.SCHEMA}}}}
    for wait in (*RETRY_WAIT, None):
        sent = False
        try:
            for piece in _attempt(host, body, model):
                sent = True
                yield piece
            return
        except Busy:
            if sent or wait is None:  # 途中まで答えが出たあとは、混ざらないようやり直さない
                raise
            time.sleep(wait)


def _attempt(host, body, model):
    try:
        res = _open(host, f"/v1beta/models/{model}:streamGenerateContent?alt=sse", body)
    except urllib.error.HTTPError as e:
        raise _explain(e.code, _message(e), model) from None
    except OSError as e:
        raise _unreachable(e) from None
    try:
        with res:
            for line in res:
                if not line.startswith(b"data:"):
                    continue
                d = json.loads(line[5:])
                if d.get("error"):
                    raise _explain(d["error"].get("code", 500), d["error"].get("message", ""), model)
                if d.get("promptFeedback", {}).get("blockReason"):
                    raise VlmError("Geminiがこの画像への回答を断りました。別の写真で試してください。")
                c = (d.get("candidates") or [{}])[0]
                for part in c.get("content", {}).get("parts", []):
                    if part.get("text") and not part.get("thought"):
                        yield part["text"]
                reason = c.get("finishReason")
                if reason in ("STOP", "MAX_TOKENS"):
                    u = d.get("usageMetadata", {})
                    yield {"prompt_eval_count": u.get("promptTokenCount"),
                           "eval_count": u.get("candidatesTokenCount", 0) + u.get("thoughtsTokenCount", 0)}
                    return
                if reason:
                    raise VlmError(f"Geminiが回答を途中でやめました({reason})。別の写真で試してください。")
    except (OSError, ValueError):
        pass
    raise VlmError("Geminiとの通信が途中で切れました。もう一度試してください。")
