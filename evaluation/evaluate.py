#!/usr/bin/env python3
"""アプリと同じ設定で、50枚の画像に対する車種識別の精度を測る。
使い方: python3 evaluation/evaluate.py [--backend gemini] [--model モデル名] [--limit 3]
--backend gemini では、画像をGemini APIへ送る(APIキーが必要。料金がかかることがある)。
"""
import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import gemini  # noqa: E402
import vlm  # noqa: E402
from vlm import key, parse, tokens  # noqa: E402

MAKERS = {
    "Toyota": ["トヨタ"], "Lexus": ["レクサス"], "Nissan": ["日産", "ニッサン", "Infiniti", "インフィニティ"],
    "Honda": ["ホンダ"], "Mazda": ["マツダ"], "Subaru": ["スバル"], "Suzuki": ["スズキ", "Maruti Suzuki"],
    "Daihatsu": ["ダイハツ"], "Mitsubishi": ["三菱", "三菱自動車", "ミツビシ", "Mitsubishi Motors"],
    "Volkswagen": ["VW", "フォルクスワーゲン"], "MINI": ["BMW", "BMW MINI", "ミニ"]}


def prefixes(s):
    t = tokens(s)
    return {"".join(t[:i]) for i in range(1, len(t) + 1)}


def judge_maker(ans, row):
    return key(ans) in {key(m) for m in [row["maker"], *MAKERS.get(row["maker"], [])]}


def judge_model(ans, row):
    """correct / partial(近い別名。目視で確認する)/ wrong"""
    forms = {ans.strip()}
    for m in [row["maker"], *MAKERS.get(row["maker"], [])]:
        forms.add(re.sub(r"^\s*" + re.escape(m) + r"(?=\s|[ぁ-んァ-ヶー一-龥])\s*", "", ans, flags=re.I))
    names = [row["model"], row["model_ja"], *row["aliases"].split("|")]
    names = {key(n) for n in names if key(n)}
    part = {key(n) for n in row["partial"].split("|") if key(n)}
    best = "wrong"
    for f in forms:
        p = prefixes(f)
        hit, near = p & names, p & part
        # 「ノート」が正解のとき「ノート オーラ」を正解にしないよう、長く一致した側を採る
        if hit and max(map(len, hit)) >= max(map(len, near), default=0):
            return "correct"
        if near:
            best = "partial"
    return best


def summarize(rows):
    n = len(rows)
    pct = lambda k: f"{k}/{n} ({k / n * 100:.0f}%)" if n else "-"
    top1 = sum(r["top1"] == "correct" for r in rows)
    top3 = sum("correct" in (r["top1"], r["top2"], r["top3"]) for r in rows)
    return pct(sum(r["maker_ok"] == "yes" for r in rows)), pct(top1), pct(top3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=("local", "gemini"), default="local")
    ap.add_argument("--model", help="省略するとアプリと同じモデル")
    ap.add_argument("--limit", type=int, default=0, help="先頭から何枚だけ試すか(0は全部)")
    ap.add_argument("--host")
    ap.add_argument("--wait", type=float, default=0, help="1枚ごとに空ける秒数(Geminiの1分あたりの上限を避ける)")
    ap.add_argument("--rescore", metavar="JSONL", help="保存済みの答えを採点し直す(モデルは動かさない)")
    a = ap.parse_args()
    vlm_side = gemini if a.backend == "gemini" else vlm
    a.model, a.host = a.model or vlm_side.DEFAULT_MODEL, a.host or vlm_side.DEFAULT_HOST
    labels = list(csv.DictReader(open(HERE / "labels.csv", encoding="utf-8-sig")))
    if a.limit:
        labels = labels[:a.limit]
    if a.rescore:
        raw_path = Path(a.rescore)
        out, name = raw_path.parent, raw_path.stem
    else:
        out = HERE / "results"
        out.mkdir(exist_ok=True)
        name = re.sub(r"[^\w.-]+", "_", a.model) + "_app" + (f"_first{a.limit}" if a.limit else "")
        raw_path = out / f"{name}.jsonl"
    done = {}
    if raw_path.exists():
        for line in raw_path.read_text(encoding="utf-8").splitlines():
            d = json.loads(line)
            done[d["file"]] = d
    rows = []
    for i, lab in enumerate(labels, 1):
        d = done.get(lab["file"])
        if d is None and a.rescore:
            sys.exit(f"{lab['file']} の答えがありません")
        if d is None:
            time.sleep(a.wait)
            t0, first, text, stats = time.time(), None, "", {}
            try:
                for piece in vlm_side.stream((HERE / "images" / lab["file"]).read_bytes(), a.model, a.host):
                    if isinstance(piece, dict):
                        stats = piece
                    else:
                        text += piece
                        if first is None and "}" in piece and parse(text):
                            first = time.time() - t0
            except vlm.VlmError as e:
                sys.exit(f"{e}\n途中までの結果は残っています。同じコマンドを再実行すると続きから始めます。")
            load = stats.get("load_duration", 0) / 1e9
            d = {"file": lab["file"], "seconds": round(time.time() - t0 - load, 1),
                 "first_seconds": round(first - load, 1) if first else None, "load_seconds": round(load, 1),
                 "input_tokens": stats.get("prompt_eval_count"), "output_tokens": stats.get("eval_count"), "text": text}
            done[lab["file"]] = d
            with raw_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
        c = parse(d["text"]) + [{"maker": "", "model": "", "reason": ""}] * 3
        j = [judge_model(x["model"], lab) for x in c[:3]]
        rows.append({"file": lab["file"], "maker": lab["maker"], "model": lab["model"], "view": lab["view"],
                     "name_badge_visible": lab["name_badge_visible"],
                     "maker_ok": "yes" if judge_maker(c[0]["maker"], lab) else "no",
                     "top1": j[0], "top2": j[1], "top3": j[2],
                     **{f"answer{k + 1}": f'{c[k]["maker"]} {c[k]["model"]}'.strip() for k in range(3)},
                     "reason1": c[0]["reason"], "seconds": d["seconds"]})
        r = rows[-1]
        print(f'[{i}/{len(labels)}] {lab["maker"]} {lab["model"]} -> {r["answer1"] or "(読み取れず)"}  {r["top1"]}  {d["seconds"]}秒', flush=True)
    with open(out / f"{name}.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    sec = sorted(r["seconds"] for r in rows)
    lines = [f"# {name}({len(rows)}枚)", "", "| 対象 | メーカー(第1候補) | 車種(第1候補) | 車種(3候補以内) |", "|---|---|---|---|"]
    for title, sub in [("全体", rows), ("車名の文字が写っていない画像", [r for r in rows if r["name_badge_visible"] == "no"]),
                       ("後ろ・横から", [r for r in rows if r["view"] != "front"])]:
        lines.append(f"| {title} | " + " | ".join(summarize(sub)) + " |")
    lines += ["", f"1枚あたりの時間: 中央値 {sec[len(sec) // 2]}秒、最大 {sec[-1]}秒",
              f"要確認(partial): {sum(r['top1'] == 'partial' for r in rows)}枚、形式を読み取れず: {sum(not r['answer1'] for r in rows)}枚"]
    firsts = sorted(d["first_seconds"] for d in done.values() if d.get("first_seconds"))
    if firsts:
        lines.append(f"第1候補が出るまでの時間: 中央値 {firsts[len(firsts) // 2]}秒")
    (out / f"{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
