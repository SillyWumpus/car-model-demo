"""カメラで撮った写真をVLMに渡し、メーカーを決める。正解の表(labels.csv)は読まない。"""
import io
import sys
import time
from collections import Counter
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gemini  # noqa: E402
import vlm  # noqa: E402

ALIASES = {"トヨタ": ["toyota", "トヨタ自動車"], "ホンダ": ["honda", "本田", "本田技研工業"],
           "日産": ["nissan", "ニッサン", "日産自動車", "インフィニティ", "infiniti"]}


def zone_of(maker):
    k = vlm.key(maker)
    return next((z for z, names in ALIASES.items() if k in {vlm.key(n) for n in [z, *names]}), "その他")


def ask(image, backend="local", model=None):
    """画像(配列)を1枚渡し、候補・時間を返す"""
    buf = io.BytesIO()
    Image.fromarray(image).save(buf, "JPEG", quality=92)
    mod = gemini if backend == "gemini" else vlm
    t, text = time.time(), ""
    for piece in mod.stream(buf.getvalue(), model or mod.DEFAULT_MODEL):
        if isinstance(piece, str):
            text += piece
    return {"candidates": vlm.parse(text), "seconds": round(time.time() - t, 1)}


def decide(answers):
    """1回以上の答えから置き場を決める。

    第1候補に3点、第2に2点、第3に1点を入れて合計する。1位の割合を「まとまり」として返す。
    """
    score = Counter()
    for a in answers:
        for w, c in zip((3, 2, 1), a["candidates"]):
            score[zone_of(c["maker"])] += w
    if not score:
        return None, 0.0
    zone, s = score.most_common(1)[0]
    return zone, s / sum(score.values())
