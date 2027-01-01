"""シミュレーションの場面を組み立てる。机、Pandaアーム、車の写真を貼った箱、メーカー別の駐車枠。

箱の重さと摩擦は毎回ばらつかせ、値はアームの制御側には渡さない(採点と記録にだけ使う)。
"""
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
PANDA = HERE / "assets" / "franka_emika_panda" / "panda.xml"

BOX = np.array([0.090, 0.060, 0.060])  # 箱の大きさ[m]。写真は上の面(90x60mm)に貼る
CLEARANCE = 0.002                      # 枠と箱のすき間(片側)[m]
WALL_H, WALL_T = 0.020, 0.006
ZONES = ["トヨタ", "ホンダ", "日産", "その他"]
ZONE_RGB = [(0.80, 0.16, 0.18), (0.16, 0.42, 0.75), (0.55, 0.55, 0.58), (0.90, 0.62, 0.16)]
SLOT_Y = [0.14, 0.26, 0.38, 0.50]
SLOT_X = [0.37, 0.50]
HOME = [0, 0, 0, -1.57079, 0, 1.57079, -0.7853]
SOURCE = ((0.34, 0.60), (-0.48, -0.04))  # 箱を置く範囲(x, y)


@dataclass
class BoxInfo:
    """場面を作る側だけが知っている情報。制御には使わない"""
    name: str
    photo: str
    mass: float
    friction: float
    pos: tuple
    yaw: float


def slot_center(zone, i):
    return np.array([SLOT_X[i], SLOT_Y[zone]])


def layout(photos, seed):
    """箱の位置・向き・重さ・摩擦を乱数で決める。箱どうしは指が入る間隔をあける"""
    rng = np.random.default_rng(seed)
    for _ in range(2000):
        pts = []
        for _ in range(400):
            p = np.array([rng.uniform(*SOURCE[0]), rng.uniform(*SOURCE[1])])
            if np.hypot(*p) < 0.68 and all(np.hypot(*(p - q)) > 0.128 for q in pts):
                pts.append(p)
                if len(pts) == len(photos):
                    break
        if len(pts) == len(photos):
            break
    else:
        raise RuntimeError("箱を並べられません")
    return [BoxInfo(f"box{i}", str(f), float(rng.uniform(0.15, 0.70)), float(rng.uniform(0.35, 0.9)),
                    tuple(p), float(rng.uniform(-1.1, 1.1))) for i, (f, p) in enumerate(zip(photos, pts))]


def _photo(path):
    """写真を3:2に収める。はみ出す分は切らず、白い余白を付ける"""
    im = Image.open(path).convert("RGB")
    w, h = 960, 640
    im.thumbnail((w - 24, h - 24))
    bg = Image.new("RGB", (w, h), "white")
    bg.paste(im, ((w - im.width) // 2, (h - im.height) // 2))
    return np.asarray(bg)


def build(boxes):
    spec = mujoco.MjSpec.from_file(str(PANDA))
    spec.option.timestep = 0.001
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1920, 1200
    spec.visual.quality.shadowsize = 4096
    spec.visual.headlight.ambient = [0.35] * 3
    spec.visual.headlight.diffuse = [0.45] * 3
    spec.visual.headlight.specular = [0, 0, 0]
    spec.visual.map.znear = 0.01

    # 位置制御のモーターを外し、関節トルクを直接指令する形に替える
    for a in list(spec.actuators):
        spec.delete(a)
    for k in list(spec.keys):
        spec.delete(k)
    for i, lim in enumerate([87, 87, 87, 87, 12, 12, 12]):
        a = spec.add_actuator(name=f"tau{i + 1}", target=f"joint{i + 1}", trntype=mujoco.mjtTrn.mjTRN_JOINT)
        a.set_to_motor()
        a.ctrlrange, a.ctrllimited = [-lim, lim], True
    grip = spec.add_actuator(name="grip", target="split", trntype=mujoco.mjtTrn.mjTRN_TENDON)
    grip.set_to_motor()
    grip.ctrlrange, grip.ctrllimited = [-140, 140], True  # 1本の指あたり最大70N(実機の連続把持力)

    hand = spec.body("hand")
    hand.add_site(name="tcp", pos=[0, 0, 0.1034], size=[0.004] * 3, rgba=[0, 0, 0, 0])
    hand.add_site(name="ft", pos=[0, 0, 0], size=[0.004] * 3, rgba=[0, 0, 0, 0])
    spec.add_sensor(name="ft_force", type=mujoco.mjtSensor.mjSENS_FORCE, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="ft")
    # 手首カメラ。手のひらの横に付け、指先の方向を見る
    hand.add_camera(name="wrist", pos=[0.07, 0, 0.02], xyaxes=[0, 1, 0, 1, 0, 0], fovy=30)
    # 動画用に、指先を横から見るカメラ。制御には使わない
    eye, at = np.array([0.24, 0.13, 0.03]), np.array([0, 0, 0.115])
    back = (eye - at) / np.linalg.norm(eye - at)
    right = np.cross([0, 0, -1], back)
    right /= np.linalg.norm(right)
    hand.add_camera(name="close", pos=eye, xyaxes=[*right, *np.cross(back, right)], fovy=44)
    for side in ("left_finger", "right_finger"):
        for g in spec.body(side).geoms:
            if g.contype:
                g.friction, g.condim = [0.3, 0.005, 0.0001], 4  # 接触の摩擦は箱側の値(大きい方)で決まる
                g.solref = [0.004, 1]

    w = spec.worldbody
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[0.86, 0.89, 0.93], rgb2=[0.62, 0.68, 0.76], width=256, height=1536)
    w.add_light(pos=[0.2, -0.5, 1.8], dir=[0.1, 0.25, -1], diffuse=[0.55] * 3, specular=[0.1] * 3, castshadow=True)
    w.add_light(pos=[1.2, 0.8, 1.6], dir=[-0.5, -0.4, -1], diffuse=[0.25] * 3, specular=[0] * 3, castshadow=False)
    w.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.55, 0.75, 0.02], pos=[0.35, 0, -0.02],
               rgba=[0.30, 0.33, 0.37, 1], friction=[0.6, 0.005, 0.0001])
    w.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3, 3, 0.1], pos=[0, 0, -0.75],
               rgba=[0.72, 0.74, 0.77, 1])
    w.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.14, 0.14, 0.355], pos=[0, 0, -0.395], rgba=[0.5, 0.52, 0.55, 1])
    w.add_camera(name="overhead", pos=[0.47, -0.26, 1.15], xyaxes=[0, -1, 0, 1, 0, 0], fovy=36)
    w.add_camera(name="main", pos=[1.42, -0.42, 0.86], fovy=40, mode=mujoco.mjtCamLight.mjCAMLIGHT_TARGETBODY,
                 targetbody="aim")
    w.add_body(name="aim", pos=[0.40, 0.03, 0.10])

    half = BOX / 2
    for z, rgb in enumerate(ZONE_RGB):
        for i in range(len(SLOT_X)):
            cx, cy = slot_center(z, i)
            ix, iy = half[0] + CLEARANCE, half[1] + CLEARANCE
            for sx, sy, px, py in ((ix + WALL_T, WALL_T / 2, 0, iy + WALL_T / 2), (ix + WALL_T, WALL_T / 2, 0, -iy - WALL_T / 2),
                                   (WALL_T / 2, iy, ix + WALL_T / 2, 0), (WALL_T / 2, iy, -ix - WALL_T / 2, 0)):
                w.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[sx, sy, WALL_H / 2], pos=[cx + px, cy + py, WALL_H / 2],
                           rgba=[*rgb, 1], friction=[0.3, 0.005, 0.0001], name=f"wall{z}_{i}_{px:.3f}_{py:.3f}")
            w.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[ix, iy, 0.0004], pos=[cx, cy, 0.0004], contype=0, conaffinity=0,
                       rgba=[*(0.5 + 0.5 * np.array(rgb)), 1])

    for b in boxes:
        im = _photo(b.photo)
        t = spec.add_texture(name=b.name, type=mujoco.mjtTexture.mjTEXTURE_2D, width=im.shape[1], height=im.shape[0], nchannel=3)
        t.data = im.tobytes()
        m = spec.add_material(name=b.name, specular=0, shininess=0, emission=0.08, rgba=[0.6, 0.6, 0.6, 1])
        m.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = b.name
        # 写真の上が、箱の向き(yaw)0のときにアームから見て奥(+x)ではなく左右に正しく見えるよう、長辺をx軸に合わせる
        body = w.add_body(name=b.name, pos=[*b.pos, half[2]], quat=[np.cos(b.yaw / 2), 0, 0, np.sin(b.yaw / 2)])
        body.add_freejoint(name=b.name)
        body.add_geom(name=b.name, type=mujoco.mjtGeom.mjGEOM_BOX, size=half, mass=b.mass, rgba=[0.78, 0.66, 0.50, 1],
                      friction=[b.friction, 0.005, 0.0001], condim=4, solref=[0.004, 1])
        body.add_geom(name=b.name + "_photo", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="label", pos=[0, 0, half[2] + 0.0003],
                      material=b.name, contype=0, conaffinity=0, mass=0)
    lx, ly = half[0] - 0.001, half[1] - 0.001
    v = [-lx, -ly, 0, lx, -ly, 0, lx, ly, 0, -lx, ly, 0, 0, 0, -0.0002]
    spec.add_mesh(name="label", uservert=v, usertexcoord=[0, 1, 1, 1, 1, 0, 0, 0, 0.5, 0.5],
                  userface=[0, 1, 2, 0, 2, 3, 0, 4, 1, 1, 4, 2, 2, 4, 3, 3, 4, 0],
                  userfacetexcoord=[0, 1, 2, 0, 2, 3, 0, 4, 1, 1, 4, 2, 2, 4, 3, 3, 4, 0],
                  inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
    model = spec.compile()
    data = mujoco.MjData(model)
    for i, q in enumerate(HOME):
        data.qpos[model.joint(f"joint{i + 1}").qposadr[0]] = q
    for j in ("finger_joint1", "finger_joint2"):
        data.qpos[model.joint(j).qposadr[0]] = 0.04
    mujoco.mj_forward(model, data)
    return model, data
