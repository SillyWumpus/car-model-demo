"""車種を見分けて、メーカー別の駐車枠に入れる一連の動作。"""
import numpy as np

import scene
import vision
from arm import GRIP_MAX, KP_POS

GRASP_DEPTH = 0.020     # 上面から指の基準点を下ろす深さ[m]
SAFE_Z = 0.19           # 移動するときの手先の高さ[m]
CAM_OFFSET = 0.07       # 手首カメラの取り付け位置(手先のx方向)[m]
VIEW_Z = 0.285          # 写真を撮るときの手先の高さ[m]
CONFIDENT = 0.6         # まとまりがこれ未満なら、近づいて撮り直す


def zoom(img, keep=0.7):
    """2回目に聞くときに使う、写真の中央の拡大"""
    h, w = img.shape[:2]
    y, x = round(h * (1 - keep) / 2), round(w * (1 - keep) / 2)
    return img[y:h - y, x:w - x].copy()


class Sorter:
    def __init__(self, arm, ask, decide, slot_error=None, log=print):
        self.arm, self.ask, self.decide, self.log = arm, ask, decide, log
        self.wrist = vision.Camera(arm.m, arm.d, "wrist", 1600, 1200)
        self.overhead = vision.Camera(arm.m, arm.d, "overhead", 1600, 1200)
        self.slot_error = slot_error if slot_error is not None else np.zeros((4, 2, 2))
        self.used = [0] * len(scene.ZONES)
        self.state = ""          # 画面に出す、いまの動作
        self.shot = None         # 最後にVLMへ渡した画像
        self.answer = None
        self.zone = None
        self.target = None       # いま扱っている箱の位置(カメラで見た値)
        self.stats = []

    # --- 見る ---
    def survey(self):
        self.state = "全体を見て箱を探す"
        self.arm.grip_force = None
        self.arm.move([self.arm.pos[0], self.arm.pos[1], max(self.arm.pos[2], SAFE_Z)])
        self.arm.move([0.36, 0.34, 0.34], 0.0, speed=0.6)
        _, xyz = self.overhead.shoot()
        return vision.find_boxes(xyz, region=((0.25, 0.75), (-0.60, 0.06)))

    def look(self, box, z=VIEW_Z):
        """箱の真上にカメラを運び、位置を測り直して写真の面を切り出す"""
        yaw = box[3]
        xy = box[:2] - CAM_OFFSET * np.array([np.cos(yaw), np.sin(yaw)])
        self.arm.move([*xy, max(z, SAFE_Z)], yaw, speed=0.6)
        self.arm.hold(0.2)
        rgb, xyz = self.wrist.shoot()
        found = [b for b in vision.find_boxes(xyz) if np.hypot(*(b[:2] - box[:2])) < 0.05]
        if not found:
            return None, None
        b = min(found, key=lambda b: np.hypot(*(b[:2] - box[:2])))
        return b, vision.rectify(self.wrist, rgb, b)

    def identify(self, box):
        """VLMに聞く。候補のメーカーが割れたら、高さを変えて撮り直し、もう一度聞く"""
        answers, zone, conf = [], None, 0.0
        for z in (VIEW_Z, VIEW_Z - 0.045):
            self.state = "車種を見分ける" if not answers else "自信が低いので撮り直す"
            b, img = self.look(box, z)
            if b is None:
                continue
            box, self.shot, self.answer = b, img if not answers else zoom(img), None
            answers.append(self.ask(self.shot))
            self.answer = answers[-1]
            zone, conf = self.decide(answers)
            self.log(f"  識別 {[c['maker'] + ' ' + c['model'] for c in answers[-1]['candidates']]}"
                     f" {answers[-1]['seconds']}秒 → {zone}(まとまり {conf:.0%})")
            if conf >= CONFIDENT:
                break
        return box, zone, conf, answers

    # --- つかむ ---
    def grasp(self, box):
        a = self.arm
        x, y, top, yaw = box
        self.state = "箱へ下ろす"
        a.grip_force, a.grip_open = None, 0.04
        a.move([x, y, top + 0.05], yaw, speed=0.5)
        a.zero_force()
        if a.move([x, y, top - GRASP_DEPTH], speed=0.2, until=lambda: a.contact_force()[2] > 10):
            self.log("  下ろす途中で何かに触れた")
            return None
        # 弱い力でつかみ、少し持ち上げながら、滑りを感じたら力を足す
        self.state = "弱い力でつかむ"
        a.grip_force = 2.5
        a.hold(0.35)
        if a.gap() < 0.045 or a.tactile_f.min() < 1.0:
            return None
        self.state = "滑りを見ながら持ち上げる"
        a.slip_dist, peak = 0.0, [0.0]

        def tighten():
            peak[0] = max(peak[0], a.slip_speed)
            if a.slip_speed > 0.0015:
                a.grip_force = min(a.grip_force + 45 * a.m.opt.timestep, GRIP_MAX)
        a.move([x, y, top - GRASP_DEPTH + 0.025], speed=0.04, each=tighten)
        for _ in range(300):
            a.step()
            tighten()
        weight = -a.contact_force()[2]
        if a.gap() < 0.045 or weight < 0.5:
            return None
        a.payload = weight
        need = a.grip_force
        a.grip_force = min(need * 1.4 + 1, GRIP_MAX)  # 運ぶときの揺れに備えた余裕
        a.hold(0.2)
        # 滑った分、箱は指に対して下がっている。底が床に着く高さの計算に使う
        drop = a.slip_dist
        self.log(f"  つかんだ: 重さ {weight / 9.81 * 1000:.0f}g、必要だった力 {need:.1f}N、滑り {drop * 1000:.1f}mm")
        return {"weight": weight, "grip": a.grip_force, "need": need, "slip": drop,
                "seat": scene.BOX[2] - GRASP_DEPTH + drop}

    # --- 入れる ---
    def insert(self, zone, hold):
        a = self.arm
        zi = scene.ZONES.index(zone)
        i = self.used[zi]
        xy = scene.slot_center(zi, i) + self.slot_error[zi, i]  # アームが覚えている位置には誤差がある
        self.state = f"{zone}の枠へ運ぶ"
        a.move([a.pos[0], a.pos[1], SAFE_Z], speed=0.35)
        a.move([*xy, SAFE_Z], 0.0, speed=0.5)
        seat = hold["seat"]
        a.move([*xy, seat + scene.WALL_H + 0.012], speed=0.3)
        # 縁に当たると箱が指の間で回ろうとする。はめ込みの間だけ強く握る
        a.grip_force = float(np.clip(hold["need"] * 4, 35, GRIP_MAX))
        a.hold(0.2)
        a.zero_force()
        self.state = "触れるまで下ろす"
        a.move([*xy, seat - 0.004], speed=0.06, until=lambda: a.contact_force()[2] > 3, settle=0.1)
        t0, searched = a.t, 0.0
        if a.tcp_pos()[2] > seat + 0.006:
            # 枠の縁に乗った。下へ軽く押しながら、うず巻きを描いて穴を探す
            self.state = "縁に当たったので穴を探る"
            searched = self.search(xy, seat + 0.006)
            if searched is None:
                self.log("  穴が見つからない")
                a.move([*a.tcp_pos()[:2], SAFE_Z], speed=0.2)
                return None
        self.state = "底まで押し込む"
        here = a.tcp_pos()
        a.pos = here.copy()
        a.move([here[0], here[1], seat - 0.007], speed=0.05, until=lambda: a.contact_force()[2] > 9, settle=0.1)
        press = a.contact_force()[2]
        self.state = "放す"
        a.payload = 0.0
        a.pos = a.tcp_pos()
        a.grip_force, a.grip_open = None, 0.036
        a.hold(0.35)
        a.move([a.pos[0], a.pos[1], SAFE_Z], speed=0.3)
        self.used[zi] += 1
        return {"slot": (zi, i), "search_s": round(a.t - t0, 1) if searched else 0.0,
                "search_mm": round(searched * 1000, 1), "press": round(float(press), 1)}

    def search(self, xy, done_z, press=3.0, pitch=0.0012, rmax=0.0085, speed=0.012):
        """高さがdone_zより下がるまで探る。見つけた位置のずれ[m]を返す。見つからなければNone"""
        a, dt = self.arm, self.arm.m.opt.timestep
        a.kp = np.array([3000.0, 3000.0, 0.0])  # 横は硬く(摩擦に負けない)、縦は力だけで押す
        a.vel, a.acc, a.push = np.zeros(3), np.zeros(3), np.array([0, 0, -press])
        th, found = 0.0, None
        while (r := pitch * th / (2 * np.pi)) < rmax:
            th += speed * dt / max(r, 0.0008)
            a.pos = np.array([xy[0] + r * np.cos(th), xy[1] + r * np.sin(th), a.tcp_pos()[2]])
            a.step()
            if a.tcp_pos()[2] < done_z:
                found = float(r)
                break
        a.kp, a.push = KP_POS.copy(), np.zeros(3)
        a.pos = a.tcp_pos()
        return found

    def put_back(self, box, hold):
        """入れられなかった箱を、元の場所へ静かに戻す"""
        a = self.arm
        self.state = "元の場所へ戻す"
        a.move([box[0], box[1], SAFE_Z], box[3], speed=0.5)
        a.hold(0.2)
        a.zero_force()
        a.move([box[0], box[1], hold["seat"] - 0.004], speed=0.1, until=lambda: a.contact_force()[2] > 3)
        a.payload, a.pos = 0.0, a.tcp_pos()
        a.grip_force, a.grip_open = None, 0.038
        a.hold(0.3)

    def give_up(self, box, zone, known, skip):
        """うまくいかなかった箱は、識別の結果を覚えておき、3回まで試す"""
        near = [1 for p, _ in known if np.hypot(*(box[:2] - p)) < 0.03]
        (skip.append(box[:2]) if len(near) >= 2 else known.append((box[:2], zone)))

    def run(self, before_grasp=None, max_picks=20):
        """箱がなくなるまで続ける。つかみ損ねたら、探すところからやり直す"""
        skip = []   # 置き場がいっぱい、または識別できなかった箱の位置
        known = []  # 識別が済んだ箱の (位置, 置き場)。つかみ直すときにVLMへ聞き直さない
        for n in range(max_picks):
            boxes = [b for b in self.survey() if all(np.hypot(*(b[:2] - p)) > 0.03 for p in skip)]
            if not boxes:
                break
            box = min(boxes, key=lambda b: np.hypot(*(b[:2] - self.arm.pos[:2])))
            self.log(f"[{n + 1}] 残り{len(boxes)}箱。({box[0]:.3f}, {box[1]:.3f}) 向き{np.degrees(box[3]):.0f}°")
            self.zone, self.target, self.shot, self.answer = None, box, None, None
            rec = {"start": self.arm.t, "seen": box.tolist()}
            zone = next((z for p, z in known if np.hypot(*(box[:2] - p)) < 0.03), None)
            if zone is None:
                box, zone, conf, answers = self.identify(box)
                rec.update(conf=conf, answers=answers, looks=len(answers))
            else:
                box, _ = self.look(box)
            rec["zone"] = self.zone = zone
            self.stats.append(rec)
            if rec.get("conf", 1.0) < CONFIDENT:
                self.log("  撮り直しても候補が割れたままなので、置かずに人の確認を待つ")
                self.state, self.zone = "迷ったので、人の確認を待つ", None
                self.arm.hold(2.0)
                skip.append(box[:2])
                continue
            if zone is None or self.used[scene.ZONES.index(zone)] >= len(scene.SLOT_X):
                self.log(f"  {zone}の枠に空きがないか、識別できないため、残す")
                self.state, self.zone = f"{zone}の枠が満杯なので、残す" if zone else "識別できないので、残す", None
                self.arm.hold(2.0)
                skip.append(box[:2])
                continue
            if before_grasp:
                before_grasp(n, box)
            for attempt in range(1, 4):
                rec["attempts"] = attempt
                hold = self.grasp(box)
                if hold:
                    break
                self.log("  つかめていない。見直してやり直す")
                self.state = "つかめていないので、見直す"
                self.arm.grip_force = None
                self.arm.move([*self.arm.pos[:2], SAFE_Z], speed=0.4)
                again, _ = self.look(box)
                if again is None:
                    break
                box = again
            if not hold:
                self.give_up(box, zone, known, skip)
                continue
            rec["hold"] = hold
            rec["place"] = self.insert(zone, hold)
            if rec["place"] is None:
                self.put_back(box, hold)
                self.give_up(box, zone, known, skip)
            rec["end"] = self.arm.t
            self.log(f"  置いた: {rec['place']}")
        self.state = "完了"
        self.arm.move([0.36, 0.34, 0.34], 0.0, speed=0.5)
        return self.stats
