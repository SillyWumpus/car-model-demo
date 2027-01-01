"""Pandaアームの制御。関節トルクを直接計算する手先インピーダンス制御と、把持力の制御。

使ってよい情報は、関節の角度と速度、手首の力センサー、指先の触覚(接触力と滑り)だけにする。
箱の位置・重さ・摩擦の真の値は読まない。
"""
import mujoco
import numpy as np

DOWN = np.diag([1.0, -1.0, -1.0])  # 手先を真下に向け、指の開く方向をy軸に合わせた姿勢
KP_POS = np.array([900.0, 900.0, 900.0])   # 手先の位置のばね[N/m]
KP_ROT = np.array([45.0, 45.0, 30.0])      # 手先の姿勢のばね[Nm/rad]
GRIP_MAX = 60.0                            # 指1本の把持力の上限[N](実機の連続把持力70Nより小さくする)


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class Arm:
    def __init__(self, model, data, on_step=None):
        self.m, self.d = model, data
        self.on_step = on_step
        self.q_adr = np.array([model.joint(f"joint{i}").qposadr[0] for i in range(1, 8)])
        self.v_adr = np.array([model.joint(f"joint{i}").dofadr[0] for i in range(1, 8)])
        self.q_rng = np.array([model.joint(f"joint{i}").range for i in range(1, 8)])
        self.f_q = [model.joint(f"finger_joint{i}").qposadr[0] for i in (1, 2)]
        self.f_v = [model.joint(f"finger_joint{i}").dofadr[0] for i in (1, 2)]
        self.tcp = model.site("tcp").id
        self.ft_site = model.site("ft").id
        self.ft_adr = model.sensor("ft_force").adr[0]
        self.hand_mass = model.body_subtreemass[model.body("hand").id]
        pads = [model.body("left_finger").id, model.body("right_finger").id]
        self.pad_side = {g: s for s, b in enumerate(pads) for g in range(model.ngeom) if model.geom_bodyid[g] == b}
        self.q_home = data.qpos[self.q_adr].copy()
        self.pos, self.yaw = self.tcp_pos(), 0.0       # いまの目標
        self.vel, self.acc, self.yaw_vel = np.zeros(3), np.zeros(3), 0.0
        self.payload = 0.0                             # 持っている物の重さの推定[N]
        self.kp = KP_POS.copy()                        # 手先のばね。作業に応じて変える
        self.push = np.zeros(3)                        # 追加で加える力[N]
        self.grip_force = None                         # None: 開く(位置制御) / 数値: 指1本の把持力[N]
        self.grip_open = 0.04                          # 開くときの指1本の幅[m]
        self.force = np.zeros(3)                       # 手先に外からかかる力(ならし後)
        self.tare = np.zeros(3)
        self.tactile_f = np.zeros(2)
        self.slip_speed = 0.0
        self.slip_dist = 0.0
        self.J = np.zeros((6, model.nv))
        self.cf = np.zeros(6)

    # --- センサー ---
    @property
    def t(self):
        return self.d.time

    def tcp_pos(self):
        return self.d.site_xpos[self.tcp].copy()

    def tcp_yaw(self):
        R = self.d.site_xmat[self.tcp].reshape(3, 3)
        return float(np.arctan2(R[1, 0], R[0, 0]))

    def gap(self):
        """指の間の幅[m]"""
        return float(self.d.qpos[self.f_q[0]] + self.d.qpos[self.f_q[1]])

    def _sense(self):
        # 手首の力センサー。手の自重を引き、外からの力(世界座標)にしてから、ならす
        R = self.d.site_xmat[self.ft_site].reshape(3, 3)
        raw = -(R @ self.d.sensordata[self.ft_adr:self.ft_adr + 3]) - np.array([0, 0, -9.81 * self.hand_mass])
        a = self.m.opt.timestep / 0.02
        self.force += a * (raw - self.force)
        # 指先の触覚: 指ごとの押す力と、接触点での滑りの速さ
        fn, slip = np.zeros(2), []
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            s = self.pad_side.get(int(c.geom[0]), self.pad_side.get(int(c.geom[1])))
            if s is None or c.efc_address < 0:
                continue
            mujoco.mj_contactForce(self.m, self.d, i, self.cf)
            fn[s] += self.cf[0]
            if self.cf[0] > 0.05:
                slip.append((self.cf[0], self._tangent_speed(c)))
        self.tactile_f += a * (fn - self.tactile_f)
        v = sum(f * s for f, s in slip) / sum(f for f, _ in slip) if slip else 0.0
        self.slip_speed += a * (v - self.slip_speed)
        self.slip_dist += v * self.m.opt.timestep

    def _tangent_speed(self, c):
        v = []
        for g in c.geom:
            b = self.m.geom_bodyid[g]
            res = self.d.cvel[b]
            ref = self.d.subtree_com[self.m.body_rootid[b]]
            v.append(res[3:] + np.cross(res[:3], c.pos - ref))
        n = c.frame[:3]
        dv = v[1] - v[0]
        return float(np.linalg.norm(dv - n * (n @ dv)))

    def contact_force(self):
        return self.force - self.tare

    def zero_force(self):
        self.tare = self.force.copy()

    # --- 制御 ---
    def step(self):
        m, d = self.m, self.d
        mujoco.mj_jacSite(m, d, self.J[:3], self.J[3:], self.tcp)
        J = self.J[:, self.v_adr]
        qv = d.qvel[self.v_adr]
        R = d.site_xmat[self.tcp].reshape(3, 3)
        e_pos = np.clip(self.pos - d.site_xpos[self.tcp], -0.05, 0.05)
        Re = (rot_z(self.yaw) @ DOWN) @ R.T
        e_rot = 0.5 * np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]])
        # 手先から見た慣性に合わせて減衰を決める(減衰比 約1)
        M = np.zeros((m.nv, m.nv))
        mujoco.mj_fullM(m, d, M)
        Mi = np.linalg.inv(M[np.ix_(self.v_adr, self.v_adr)])
        L = np.linalg.inv(J @ Mi @ J.T + 1e-4 * np.eye(6))
        Dp, Dr = 2 * np.sqrt(self.kp * np.diag(L)[:3]), 2 * np.sqrt(KP_ROT * np.diag(L)[3:])
        v = J @ qv
        F = np.concatenate([self.kp * e_pos + Dp * (self.vel - v[:3]) + self.push + L[:3, :3] @ self.acc
                            + [0, 0, self.payload],
                            KP_ROT * e_rot + Dr * (np.array([0, 0, self.yaw_vel]) - v[3:])])
        # 余った1自由度で、ひじを楽な姿勢に保つ
        q = d.qpos[self.q_adr]
        q_ref = self.q_home.copy()
        q_ref[0] = np.arctan2(self.pos[1], self.pos[0])
        Jbar = Mi @ J.T @ L
        tau0 = 12 * (q_ref - q) - 5 * qv
        tau = J.T @ F + (np.eye(7) - J.T @ Jbar.T) @ tau0 + d.qfrc_bias[self.v_adr]
        d.ctrl[:7] = np.clip(tau, m.actuator_ctrlrange[:7, 0], m.actuator_ctrlrange[:7, 1])
        if self.grip_force is None:
            g, gv = self.gap() / 2, (d.qvel[self.f_v[0]] + d.qvel[self.f_v[1]]) / 2
            d.ctrl[7] = np.clip(2 * (600 * (self.grip_open - g) - 25 * gv), -60, 60)
        else:
            gv = (d.qvel[self.f_v[0]] + d.qvel[self.f_v[1]]) / 2
            d.ctrl[7] = -2 * np.clip(self.grip_force, 0, GRIP_MAX) - 2 * 20 * gv
        mujoco.mj_step(m, d)
        self._sense()
        if self.on_step:
            self.on_step()

    def hold(self, seconds):
        self.vel, self.acc, self.yaw_vel = np.zeros(3), np.zeros(3), 0.0
        for _ in range(round(seconds / self.m.opt.timestep)):
            self.step()

    def move(self, pos, yaw=None, speed=0.35, until=None, settle=0.15, each=None):
        """なめらかに動く。until()が真になったら、その場で止めて真を返す"""
        p0, y0 = self.pos.copy(), self.yaw
        p1 = np.asarray(pos, float)
        dy = 0.0 if yaw is None else wrap(yaw - y0)
        T = max(np.linalg.norm(p1 - p0) * 1.875 / speed, abs(dy) * 1.875 / 2.0, 0.2)
        n = round(T / self.m.opt.timestep)
        for i in range(1, n + 1):
            s = i / n
            a, b = s ** 3 * (10 - 15 * s + 6 * s * s), 30 * s * s * (1 - s) ** 2 / T
            self.pos, self.vel = p0 + a * (p1 - p0), b * (p1 - p0)
            self.acc = 60 * s * (1 - s) * (1 - 2 * s) / T ** 2 * (p1 - p0)
            self.yaw, self.yaw_vel = y0 + a * dy, b * dy
            self.step()
            if each:
                each()
            if until and until():
                self.vel, self.acc, self.yaw_vel = np.zeros(3), np.zeros(3), 0.0
                return True
        self.hold(settle)
        return bool(until and until())
