"""車種仕分けのデモを動かす。

例: python robot/run.py --seed 1 --video out/demo.mp4
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import identify  # noqa: E402
import scene  # noqa: E402
from arm import Arm  # noqa: E402
from task import Sorter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def choose_photos(seed, per_zone=2):
    """置き場ごとに2枚ずつ、CC0の写真を選ぶ。正解の表を見るのは、場面づくりと採点だけ"""
    rng = np.random.default_rng(seed + 1000)
    with open(ROOT / "evaluation" / "labels.csv", encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["license"] == "CC0"]
    picked = []
    for z in scene.ZONES:
        group = [r for r in rows if identify.zone_of(r["maker"]) == z]
        picked += [group[i] for i in rng.choice(len(group), per_zone, replace=False)]
    return [picked[i] for i in rng.permutation(len(picked))]


def score(model, data, boxes, rows):
    """終わったあとに、実際の位置と正解の表を比べて採点する"""
    out = []
    for b, r in zip(boxes, rows):
        p = data.body(b.name).xpos
        dist, z, i = min((np.hypot(*(p[:2] - scene.slot_center(z, i))), z, i)
                         for z in range(len(scene.ZONES)) for i in range(len(scene.SLOT_X)))
        seated = bool(dist < 0.004 and abs(p[2] - scene.BOX[2] / 2) < 0.002)
        out.append({"file": r["file"], "car": f"{r['maker']} {r['model']}", "mass_g": round(b.mass * 1000),
                    "friction": round(b.friction, 2), "want": identify.zone_of(r["maker"]),
                    "got": scene.ZONES[z] if seated else None, "seated": seated})
        out[-1]["ok"] = out[-1]["got"] == out[-1]["want"]
    return out


def nudge(model, data, arm, box, dist=0.028):
    """つかむ直前に、箱を横から押してずらす(外乱)。力を加えるだけで、位置は書き換えない"""
    names = [model.body(i).name for i in range(model.nbody) if model.body(i).name.startswith("box")]
    b = data.body(min(names, key=lambda n: np.hypot(*(data.body(n).xpos[:2] - box[:2]))))
    u = np.array([-np.sin(box[3]), np.cos(box[3])])
    start, mass = b.xpos[:2].copy(), model.body(b.name).mass[0]
    for _ in range(3000):
        moved = u @ (b.xpos[:2] - start)
        if moved > dist:
            break
        b.xfrc_applied[:2] = u * mass * (9.81 + 60 * (0.12 - u @ b.cvel[3:5]))
        arm.step()
    b.xfrc_applied[:] = 0
    arm.hold(0.3)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=0, help="箱の並び・重さ・摩擦・写真を決める番号")
    p.add_argument("--backend", choices=["local", "gemini", "truth"], default="local",
                   help="truthは動作だけの試験用。VLMを使わず正解を渡す")
    p.add_argument("--model", help="VLMのモデル名")
    p.add_argument("--video", help="動画の保存先(MP4)")
    p.add_argument("--nudge", type=int, default=0, help="この順番の箱を、つかむ直前に横へずらす")
    p.add_argument("--slot-error", type=float, default=4.0, help="アームが覚えている枠の位置の誤差の最大[mm]")
    p.add_argument("--out", help="結果の保存先(JSON)")
    a = p.parse_args()

    rows = choose_photos(a.seed)
    boxes = scene.layout([ROOT / "evaluation" / "images" / r["file"] for r in rows], a.seed)
    model, data = scene.build(boxes)
    arm = Arm(model, data)
    rec = None
    if a.video:
        from record import Recorder
        Path(a.video).parent.mkdir(parents=True, exist_ok=True)
        rec = Recorder(model, data, arm, a.video)
        arm.on_step = rec.step

    def ask(img):
        if a.backend == "truth":
            b = min(range(len(boxes)), key=lambda i: np.hypot(*(data.body(boxes[i].name).xpos[:2] - sorter.target[:2])))
            return {"candidates": [{"maker": rows[b]["maker"], "model": rows[b]["model"], "reason": ""}], "seconds": 0.0}
        if rec:
            rec.pause(0.8, "識別中…")
        ans = identify.ask(img, a.backend, a.model)
        ans["local"] = a.backend == "local"
        if rec:
            rec.pause(2.0, f"識別に{ans['seconds']:.0f}秒(待ち時間を省略)")
        return ans

    e = a.slot_error / 1000
    err = np.random.default_rng(a.seed + 100).uniform(-e, e, (len(scene.ZONES), len(scene.SLOT_X), 2))
    sorter = Sorter(arm, ask, identify.decide, err, log=lambda *x: print(*x, flush=True))
    if rec:
        rec.sorter = sorter
        rec.card("車種を見分けて仕分けるロボットアーム",
                 ["写真から車のメーカーをVLMが答え、アームがメーカー別の枠にはめ込みます。",
                  "箱の重さと摩擦、枠の位置の誤差(最大4mm)は、アームに知らせていません。",
                  "映像は等速です。VLMの待ち時間だけを省略し、秒数を画面に出します。"], 6)
    t = time.time()

    def hook(n, box):
        if n + 1 == a.nudge:
            sorter.state = "外乱: 箱を横に押してずらす"
            if rec:
                rec.pause(1.5, None)
            nudge(model, data, arm, box)

    stats = sorter.run(before_grasp=hook if a.nudge else None)
    if rec:
        rec.pause(1.5, None)
    result = score(model, data, boxes, rows)
    for r in result:
        print("○" if r["ok"] else "×", r)
    good = sum(r["ok"] for r in result)
    print(f"{good}/{len(result)} 正しい枠。シミュレーション内 {data.time:.0f}秒、実時間 {time.time() - t:.0f}秒")
    if rec:
        waits = [x["seconds"] for p in stats for x in p.get("answers", [])]
        rec.card(f"{len(result)}箱中{good}箱が、正しい枠に入りました",
                 [f"枠に入れずに残した箱: {sum(not r['seated'] for r in result)}箱",
                  f"省略したVLMの待ち時間: {len(waits)}回、合計{sum(waits):.0f}秒",
                  "箱は指との摩擦だけで持ち上げています。シミュレータはMuJoCoです。"], 6)
        rec.close()
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        summary = {"seed": a.seed, "backend": a.backend, "slot_error_mm": a.slot_error, "nudge": a.nudge,
                   "sim_seconds": round(data.time, 1), "correct": good, "boxes": result, "picks": stats}
        Path(a.out).write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
