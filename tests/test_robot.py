"""ロボットの置き場の決め方と、1箱の把持・はめ込みの試験。VLMは使わない。"""
import sys
import unittest
from pathlib import Path

try:
    import cv2  # noqa: F401
    import mujoco  # noqa: F401
    import numpy as np
except ImportError:
    raise unittest.SkipTest("ロボット用のパッケージ(robot/requirements.txt)がありません")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "robot"))
import identify  # noqa: E402
import scene  # noqa: E402
from arm import Arm  # noqa: E402
from task import Sorter  # noqa: E402


def answer(*makers):
    return {"candidates": [{"maker": m, "model": "", "reason": ""} for m in makers]}


class Decide(unittest.TestCase):
    def test_zone(self):
        self.assertEqual([identify.zone_of(m) for m in ("Toyota", "ホンダ", "ニッサン", "レクサス")],
                         ["トヨタ", "ホンダ", "日産", "その他"])

    def test_agreement(self):
        self.assertEqual(identify.decide([answer("トヨタ", "トヨタ", "トヨタ")]), ("トヨタ", 1.0))
        self.assertEqual(identify.decide([answer("日産", "ホンダ", "スズキ")])[1], 0.5)
        self.assertEqual(identify.decide([answer()]), (None, 0.0))


class Grasp(unittest.TestCase):
    def test_pick_and_insert(self):
        boxes = scene.layout([ROOT / "evaluation" / "images" / "car_001.jpg"], 5)
        model, data = scene.build(boxes)
        self.assertEqual(model.neq, 1)  # 拘束は左右の指をそろえる1つだけ。箱は固定していない
        arm = Arm(model, data)
        s = Sorter(arm, None, None, np.full((4, 2, 2), 0.003), log=lambda *a: None)
        box, _ = s.look(s.survey()[0])
        self.assertLess(np.hypot(*(box[:2] - boxes[0].pos)), 0.001)
        hold = s.grasp(box)
        self.assertGreater(arm.tactile_f.min(), 2)
        self.assertAlmostEqual(hold["weight"] / 9.81, boxes[0].mass, delta=0.03)
        self.assertIsNotNone(s.insert("ホンダ", hold))
        self.assertAlmostEqual(data.body("box0").xpos[2], 0.03, delta=0.001)


if __name__ == "__main__":
    unittest.main()
