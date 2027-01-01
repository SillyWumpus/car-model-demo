"""箱に貼った写真を手首のカメラで撮り、VLMがメーカーを当てられるかを50枚で測る。アームの動作は含まない。

例: python robot/evaluate_eye.py --out robot/results/eye_local.jsonl   (途中で止めても、続きから測れる)
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import identify  # noqa: E402
import scene  # noqa: E402
from arm import Arm  # noqa: E402
from task import CONFIDENT, Sorter, zoom  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backend", choices=["local", "gemini"], default="local")
    p.add_argument("--model")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(x)["file"]: json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()} if out.exists() else {}
    with open(ROOT / "evaluation" / "labels.csv", encoding="utf-8-sig") as f:
        labels = list(csv.DictReader(f))
    for i, r in enumerate(labels):
        if r["file"] in done:
            continue
        boxes = scene.layout([ROOT / "evaluation" / "images" / r["file"]], i)
        model, data = scene.build(boxes)
        b = boxes[0]
        _, img = Sorter(Arm(model, data), None, None).look(np.array([*b.pos, 0.06, b.yaw]))
        answers = [identify.ask(img, a.backend, a.model)]
        zone, conf = identify.decide(answers)
        if conf < CONFIDENT:
            answers.append(identify.ask(zoom(img), a.backend, a.model))
            zone, conf = identify.decide(answers)
        d = {"file": r["file"], "car": f"{r['maker']} {r['model']}", "want": identify.zone_of(r["maker"]), "zone": zone,
             "conf": round(conf, 2), "answers": answers}
        done[r["file"]] = d
        with open(out, "a", encoding="utf-8") as f:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
        print(f"{len(done)}/{len(labels)} {d['car']} → {zone}({conf:.0%}) {'○' if zone == d['want'] else '×'}", flush=True)
    rows = list(done.values())
    sure = [d for d in rows if d["conf"] >= CONFIDENT]
    first = sum(identify.zone_of(d["answers"][0]["candidates"][0]["maker"]) == d["want"] for d in rows if d["answers"][0]["candidates"])
    print(f"最初の答えの第1候補で置き場が正しい: {first}/{len(rows)}")
    print(f"アームが置くと決めた: {len(sure)}/{len(rows)}、そのうち正しい: {sum(d['zone'] == d['want'] for d in sure)}/{len(sure)}")


if __name__ == "__main__":
    main()
