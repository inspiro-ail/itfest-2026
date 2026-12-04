"""Кинематика рук G1 29 DOF по модели MuJoCo (только расчёт, без симуляции):
положения ладоней, IK для двух ладоней, моменты от веса рук, положение камеры.
Всё в системе таза (x вперёд, y влево, z вверх)."""
import math

import mujoco
import numpy as np

import config as C

ARM_JOINTS = [f"{s}_{j}_joint" for s in ("left", "right")
              for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
                        "wrist_roll", "wrist_pitch", "wrist_yaw")]
WAIST_JOINTS = ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
# индексы моторов в LowCmd/LowState (unitree_hg): ноги 0..11, талия 12..14, руки 15..28
ARM_MOTOR_IDX = list(range(15, 29))
WAIST_MOTOR_IDX = [12, 13, 14]

# точка контакта ладони в системе wrist_yaw_link (внутренняя сторона кисти-заглушки)
PALM_SITE = {"left": (0.115, -0.040, 0.010), "right": (0.115, 0.040, 0.010)}
ARMS_HOME = np.array([0.25, 0.20, 0.0, 0.95, 0.0, 0.0, 0.0,      # руки опущены
                      0.25, -0.20, 0.0, 0.95, 0.0, 0.0, 0.0])
ARMS_T = np.array([-0.3, 1.4, 0.0, 1.2, 0.0, 0.0, 0.0,           # руки в стороны (буква Т), чуть вперёд:
                   -0.3, -1.4, 0.0, 1.2, 0.0, 0.0, 0.0])        # ладони ~0.2 м выше таза и выше стола
ARMS_NOMINAL = np.array([-0.6, 0.25, 0.0, 0.8, 0.0, 0.0, 0.0,    # опорная поза IK: предплечья вперёд
                         -0.6, -0.25, 0.0, 0.8, 0.0, 0.0, 0.0])
FINGER_TILT_MAX = math.radians(15)


def rot_rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    return Rz @ Ry @ Rx


class Kinematics:
    """Не потокобезопасен: каждому потоку — свой экземпляр."""

    def __init__(self):
        spec = mujoco.MjSpec.from_file(C.G1_XML)
        for side in ("left", "right"):
            spec.body(f"{side}_wrist_yaw_link").add_site(name=f"{side}_palm", pos=list(PALM_SITE[side]),
                                                         size=[0.01, 0.01, 0.01])
        self.m = spec.compile()
        self.d = mujoco.MjData(self.m)
        self.qadr = np.array([self.m.jnt_qposadr[self.m.joint(n).id] for n in ARM_JOINTS])
        self.vadr = np.array([self.m.jnt_dofadr[self.m.joint(n).id] for n in ARM_JOINTS])
        self.wadr = np.array([self.m.jnt_qposadr[self.m.joint(n).id] for n in WAIST_JOINTS])
        ids = [self.m.joint(n).id for n in ARM_JOINTS]
        self.lo, self.hi = self.m.jnt_range[ids, 0].copy(), self.m.jnt_range[ids, 1].copy()
        self.site = {s: self.m.site(f"{s}_palm").id for s in ("left", "right")}
        self.d.qpos[0:7] = [0, 0, 0, 1, 0, 0, 0]          # таз в начале координат

    def _set(self, q14, waist=None):
        self.d.qpos[self.qadr] = q14
        self.d.qpos[self.wadr] = 0.0 if waist is None else waist
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)

    def palms(self, q14, waist=None):
        self._set(q14, waist)
        return self.d.site_xpos[self.site["left"]].copy(), self.d.site_xpos[self.site["right"]].copy()

    def camera_in_pelvis(self, waist=None):
        """(R, t) камеры в системе таза; оси камеры: x вперёд, y влево, z вверх."""
        self._set(ARMS_HOME, waist)
        b = self.m.body("torso_link").id
        tR, tp = self.d.xmat[b].reshape(3, 3).copy(), self.d.xpos[b].copy()
        return tR @ rot_rpy(*C.CAM_RPY), tR @ np.array(C.CAM_XYZ) + tp

    def gravity(self, q14, waist=None):
        """Моменты в суставах рук от их веса (Н·м) — подаются как tau, чтобы руки не провисали."""
        self.d.qpos[self.qadr] = q14
        self.d.qpos[self.wadr] = 0.0 if waist is None else waist
        self.d.qvel[:] = 0
        mujoco.mj_forward(self.m, self.d)
        return self.d.qfrc_bias[self.vadr].copy()

    def ik(self, target_l, target_r, q_init=None, rot_weight=0.25, iters=80, waist=None, inward=(0.0, 1.0, 0.0)):
        """Ладони в точки target_l/target_r, ладонью внутрь (к коробке; inward — ось "влево"
        коробки в системе таза). waist — углы талии (yaw, roll, pitch), руки считаются с ними.
        Возвращает (q14, наибольшая ошибка положения, м)."""
        q = np.clip((ARMS_NOMINAL if q_init is None else np.asarray(q_init, float)).copy(), self.lo, self.hi)
        targets = {"left": np.asarray(target_l, float), "right": np.asarray(target_r, float)}
        jacp, jacr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        err_max = 0.0
        for side, sl in (("left", slice(0, 7)), ("right", slice(7, 14))):
            cols = self.vadr[sl]
            sid = self.site[side]
            for _ in range(iters):
                self._set(q, waist)
                ep = targets[side] - self.d.site_xpos[sid]
                R = self.d.site_xmat[sid].reshape(3, 3)
                er = np.cross(R[:, 1], inward)              # ладонь смотрит внутрь
                fx, lim = R[:, 0], math.sin(FINGER_TILT_MAX)
                if abs(fx[2]) > lim:                        # кисть не опускать пальцами вниз
                    t = np.array([fx[0], fx[1], np.clip(fx[2], -lim, lim)])
                    er = er + 2.0 * np.cross(fx, t / np.linalg.norm(t))
                if np.linalg.norm(ep) < 1e-4 and np.linalg.norm(er) < 1e-3:
                    break
                mujoco.mj_jacSite(self.m, self.d, jacp, jacr, sid)
                J = np.vstack([jacp[:, cols], rot_weight * jacr[:, cols]])
                e = np.concatenate([ep, rot_weight * er])
                JJt = J @ J.T + 0.02 * np.eye(6)
                dq = J.T @ np.linalg.solve(JJt, e)
                N = np.eye(7) - J.T @ np.linalg.solve(JJt, J)
                dq += 0.05 * N @ (ARMS_NOMINAL[sl] - q[sl])
                q[sl] = np.clip(q[sl] + np.clip(dq, -0.3, 0.3), self.lo[sl], self.hi[sl])
            self._set(q, waist)
            err_max = max(err_max, float(np.linalg.norm(targets[side] - self.d.site_xpos[sid])))
        return q, err_max

    def grasp_poses(self, box, pelvis_h, waist_yaw=0.0, waist_pitch=0.0):
        """Позы рук для захвата коробки с центром box (система базы, z от пола).
        waist_yaw/waist_pitch — корпус повёрнут к коробке и наклонён вперёд (руки достают дальше
        и вбок без шагов); ладони сжимают коробку поперёк направления корпуса.
        Возвращает {фаза: (q14, ошибка IK, талия (yaw, roll, pitch))} в порядке выполнения.
        Переноска, передача и отпускание — с прямым корпусом."""
        bx, by = float(box[0]), float(box[1])
        wz = np.array([waist_yaw, 0.0, waist_pitch])
        c, s = math.cos(waist_yaw), math.sin(waist_yaw)
        zc = float(box[2]) - pelvis_h                      # центр коробки относительно таза
        hw = C.BOX_SIZE[0] / 2
        zt = zc + C.GRASP_Z_UP
        y_open, y_sq = hw + C.OPEN_MARGIN, hw - C.SQUEEZE
        cx, cz = C.CARRY_POS
        if C.ARMS_STYLE == "front":
            ready = (bx - 0.14, by, y_open + 0.03, zt + 0.06)       # над краем стола, шире коробки
        else:
            ready = (bx, by, y_open + 0.12, zt + 0.10)              # по бокам коробки, шире и выше
        P = [("ready", ready),
             ("open", (bx, by, y_open, zt)),                         # по бокам коробки
             ("squeeze", (bx, by, y_sq, zt)),                        # сжать
             ("lift", (bx - 0.02, by, y_sq, zt + C.LIFT)),           # приподнять
             ("carry", (cx, 0.0, y_sq, cz)),                         # прижать ближе к телу
             ("offer", (cx + C.OFFER_REACH, 0.0, y_sq, cz + 0.02)),  # протянуть человеку
             ("release", (cx + C.OFFER_REACH, 0.0, hw + 0.08, cz + 0.02))]   # разжать
        reach = {"ready", "open", "squeeze", "lift"}           # у стола — корпус к коробке
        out, q = {}, None
        for name, (x, yc, yo, z) in P:
            if name in reach:
                dx = x - bx                                     # смещения от коробки — в осях корпуса
                tl = [bx + c * dx - s * yo, yc + s * dx + c * yo, z]
                tr = [bx + c * dx + s * yo, yc + s * dx - c * yo, z]
                w, inward = wz, (-s, c, 0.0)
            else:
                tl, tr, w, inward = [x, yc + yo, z], [x, yc - yo, z], np.zeros(3), (0.0, 1.0, 0.0)
            q, err = self.ik(tl, tr, q_init=q, waist=w, inward=inward)
            out[name] = (q.copy(), err, w.copy())
        return out
