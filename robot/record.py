"""シミュレーションを動画にする。場面の映像に、VLMへ渡した写真、答え、力の値を重ねる。"""
import subprocess

import cv2
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = "/System/Library/Fonts/ヒラギノ角ゴシック W{}.ttc"
W, H, PANEL = 1920, 1080, 500
INK, DIM, LINE = (28, 32, 38), (110, 118, 128), (214, 218, 224)
ACCENT = {"トヨタ": (200, 42, 46), "ホンダ": (40, 106, 190), "日産": (110, 110, 118), "その他": (214, 138, 20)}


def font(size, weight=6):
    try:
        return ImageFont.truetype(FONT.format(weight), size)
    except OSError:
        return ImageFont.load_default(size)


class Recorder:
    def __init__(self, model, data, arm, path, fps=30, camera="main"):
        self.d, self.arm, self.camera, self.fps = data, arm, camera, fps
        self.r = mujoco.Renderer(model, H, W - PANEL)
        self.inset = mujoco.Renderer(model, 300, 440)
        self.sorter = None
        self.next_t = 0.0
        self.trace = []
        self.f = {k: font(*v) for k, v in {"h": (30,), "b": (26,), "s": (21, 3), "n": (34,)}.items()}
        self._card_key, self._card = None, None
        self.ff = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps),
             "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
             str(path)], stdin=subprocess.PIPE)

    def step(self):
        """物理の1ステップごとに呼ばれ、fpsに合うときだけ1コマ書く"""
        if self.d.time >= self.next_t:
            self.next_t += 1 / self.fps
            self.trace.append((self.arm.tactile_f.mean(), max(self.arm.contact_force()[2], 0)))
            self.write()

    def write(self, note=None):
        self.r.update_scene(self.d, camera=self.camera)
        view = self.r.render().copy()
        self.inset.update_scene(self.d, camera="close")
        view[20:328, 20:468] = 255
        view[24:324, 24:464] = self.inset.render()
        self.ff.stdin.write(np.hstack([view, self.panel(note)]).tobytes())

    def card(self, title, lines, seconds):
        """文字だけの画面"""
        im = Image.new("RGB", (W, H), (30, 38, 48))
        g = ImageDraw.Draw(im)
        g.text((180, 250), title, font=font(64), fill="white")
        for i, x in enumerate(lines):
            g.text((180, 410 + 78 * i), x, font=font(38, 3), fill=(214, 222, 232))
        for _ in range(round(seconds * self.fps)):
            self.ff.stdin.write(im.tobytes())

    def pause(self, seconds, note):
        """物理を止めたまま、同じ場面を指定の長さだけ見せる"""
        for _ in range(round(seconds * self.fps)):
            self.write(note)

    def panel(self, note):
        s, a = self.sorter, self.arm
        im = Image.new("RGB", (PANEL, H), "white")
        g = ImageDraw.Draw(im)
        g.text((28, 26), "いまの動作", font=self.f["s"], fill=DIM)
        g.text((28, 56), (s.state if s else "") or "準備", font=self.f["b"], fill=INK)
        g.line((28, 112, PANEL - 28, 112), fill=LINE, width=2)
        g.text((28, 128), "VLMに渡した写真", font=self.f["s"], fill=DIM)
        if s and s.shot is not None:
            if self._card_key != id(s.shot):
                self._card_key = id(s.shot)
                self._card = Image.fromarray(cv2.resize(s.shot, (444, 296), interpolation=cv2.INTER_AREA))
            im.paste(self._card, (28, 162))
        if note:
            g.text((28, 474), note, font=self.f["b"], fill=INK)
        elif s and s.answer:
            g.text((28, 474), f"ローカルVLMの答え({s.answer['seconds']:.0f}秒)" if s.answer.get("local", True)
                   else f"VLMの答え({s.answer['seconds']:.0f}秒)", font=self.f["s"], fill=DIM)
            for i, c in enumerate(s.answer["candidates"]):
                g.text((28, 508 + 38 * i), f"{i + 1}. {c['maker']} {c['model']}"[:22], font=self.f["b" if i == 0 else "s"],
                       fill=INK if i == 0 else DIM)
            if s.zone:
                g.rounded_rectangle((28, 636, PANEL - 28, 688), 8, fill=ACCENT[s.zone])
                g.text((PANEL / 2, 662), f"{s.zone}の枠へ", font=self.f["b"], fill="white", anchor="mm")
        g.line((28, 716, PANEL - 28, 716), fill=LINE, width=2)
        for k, (label, v, top, col) in enumerate((
                ("指の把持力", a.tactile_f.mean(), 40, (34, 120, 92)), ("手首が受ける上向きの力", max(a.contact_force()[2], 0), 15, (176, 74, 40)))):
            y = 734 + k * 166
            g.text((28, y), label, font=self.f["s"], fill=DIM)
            g.text((PANEL - 28, y - 6), f"{v:.1f} N", font=self.f["b"], fill=INK, anchor="ra")
            box = (28, y + 36, PANEL - 28, y + 140)
            g.rectangle(box, outline=LINE, width=2)
            pts = [p[k] for p in self.trace[-222:]]
            if len(pts) > 1:
                g.line([(28 + 2 * i, box[3] - 2 - min(p / top, 1) * 100) for i, p in enumerate(pts)], fill=col, width=3)
        return np.asarray(im)

    def close(self):
        self.ff.stdin.close()
        self.ff.wait()
        self.r.close()
        self.inset.close()
