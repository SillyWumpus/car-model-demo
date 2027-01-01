"""カメラの画像と奥行きから、箱の位置と向きを求め、写真の面だけを正面から見た画像に直す。"""
import cv2
import mujoco
import numpy as np

TOP_RANGE = (0.045, 0.075)  # 箱の上面とみなす高さ[m]


class Camera:
    def __init__(self, model, data, name, w=1280, h=960):
        self.m, self.d, self.name, self.w, self.h = model, data, name, w, h
        self.r = mujoco.Renderer(model, h, w)
        self.f = h / 2 / np.tan(np.radians(model.camera(name).fovy[0]) / 2)

    def shoot(self):
        """カラー画像と、画素ごとの世界座標(手先の姿勢とカメラの取り付け位置から計算)を返す"""
        self.r.update_scene(self.d, camera=self.name)
        rgb = self.r.render().copy()
        self.r.enable_depth_rendering()
        self.r.update_scene(self.d, camera=self.name)
        z = self.r.render().copy()
        self.r.disable_depth_rendering()
        u, v = np.meshgrid(np.arange(self.w) + 0.5, np.arange(self.h) + 0.5)
        p = np.stack([(u - self.w / 2) * z / self.f, -(v - self.h / 2) * z / self.f, -z], -1)
        cam = self.d.camera(self.name)
        return rgb, p @ cam.xmat.reshape(3, 3).T + cam.xpos

    def project(self, pts):
        cam = self.d.camera(self.name)
        p = (np.asarray(pts) - cam.xpos) @ cam.xmat.reshape(3, 3)
        return np.stack([self.w / 2 - self.f * p[:, 0] / p[:, 2], self.h / 2 + self.f * p[:, 1] / p[:, 2]], -1)


def find_boxes(xyz, region=None, size=(0.090, 0.060)):
    """上面の高さにある、箱と同じ大きさのまとまりを探す。[x, y, 上面の高さ, 向き] の一覧を返す"""
    z = xyz[..., 2]
    mask = (z > TOP_RANGE[0]) & (z < TOP_RANGE[1])
    if region is not None:
        (x0, x1), (y0, y1) = region
        mask &= (xyz[..., 0] > x0) & (xyz[..., 0] < x1) & (xyz[..., 1] > y0) & (xyz[..., 1] < y1)
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab = cv2.connectedComponents(mask)
    out = []
    for i in range(1, n):
        p = xyz[lab == i]
        if len(p) < 300:
            continue
        (cx, cy), (a, b), deg = cv2.minAreaRect((p[:, :2] * 1000).astype(np.float32))
        if a < b:
            a, b, deg = b, a, deg + 90
        if abs(a - size[0] * 1000) > 8 or abs(b - size[1] * 1000) > 8:
            continue  # 一部しか見えていない、または箱ではない
        yaw = (np.radians(deg) + np.pi / 2) % np.pi - np.pi / 2
        out.append(np.array([cx / 1000, cy / 1000, np.median(p[:, 2]), yaw]))
    return out


def rectify(cam, rgb, box, size=(0.090, 0.060), px=960):
    """箱の上面の四隅から、写真を正面から見た画像に直す。遠近のゆがみと傾きが取れる"""
    x, y, z, yaw = box
    c, s = np.cos(yaw), np.sin(yaw)
    lx, ly = size[0] / 2, size[1] / 2
    corners = [[x + c * a - s * b, y + s * a + c * b, z] for a, b in ((-lx, ly), (lx, ly), (lx, -ly), (-lx, -ly))]
    h = round(px * size[1] / size[0])
    M = cv2.getPerspectiveTransform(cam.project(corners).astype(np.float32),
                                    np.float32([[0, 0], [px, 0], [px, h], [0, h]]))
    return cv2.warpPerspective(rgb, M, (px, h), flags=cv2.INTER_AREA)
