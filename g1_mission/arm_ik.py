"""Кинематика рук G1: прямая задача, обратная (IK) для точки ладони и
гравитационные моменты. Всё в системе таза (pelvis): x вперёд, y влево, z вверх.
Используется и в симуляции, и на реальном роботе (нужен только пакет mujoco)."""
import math

import mujoco
import numpy as np

from .model import ARM_JOINTS, WAIST_JOINTS, joint_dof_adr, joint_qpos_adr, robot_spec

# Нормальная поза "руки опущены" (как у штатного контроллера в покое)
ARMS_HOME = np.array([0.25, 0.20, 0.0, 0.95, 0.0, 0.0, 0.0,
                      0.25, -0.20, 0.0, 0.95, 0.0, 0.0, 0.0])
# Опорная поза для IK (предплечья вперёд, локти слегка в стороны)
ARMS_NOMINAL = np.array([-0.6, 0.25, 0.0, 0.8, 0.0, 0.0, 0.0,
                         -0.6, -0.25, 0.0, 0.8, 0.0, 0.0, 0.0])


FINGER_TILT_MAX = math.radians(15)


class ArmKinematics:
    def __init__(self, wrist_dof=3):
        self.m = robot_spec(hand_collision=False).compile()
        self.d = mujoco.MjData(self.m)
        self.qadr = joint_qpos_adr(self.m, ARM_JOINTS)
        self.vadr = joint_dof_adr(self.m, ARM_JOINTS)
        self.waist_qadr = joint_qpos_adr(self.m, WAIST_JOINTS)
        self.lo = self.m.jnt_range[[self.m.joint(n).id for n in ARM_JOINTS], 0].copy()
        self.hi = self.m.jnt_range[[self.m.joint(n).id for n in ARM_JOINTS], 1].copy()
        if wrist_dof < 3:   # G1 23 DOF: нет wrist pitch/yaw
            for k in (5, 6, 12, 13):
                self.lo[k] = self.hi[k] = 0.0
        self.site = {s: self.m.site(f"{s}_palm").id for s in ("left", "right")}
        self.d.qpos[0:7] = [0, 0, 0, 1, 0, 0, 0]  # таз в начале координат, без поворота
        self.q = ARMS_HOME.copy()
        self.base_waist = None

    def set_base(self, roll=0.0, pitch=0.0, waist=None):
        """Наклон таза (по IMU) и фактические углы талии: тогда цели IK задаются в
        "горизонтальной" системе таза (начало в тазе, оси x/y горизонтальны) —
        наклон корпуса вперёд, когда руки с коробкой вынесены, компенсируется."""
        cr, sr = math.cos(roll / 2), math.sin(roll / 2)
        cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
        self.d.qpos[3:7] = [cr * cp, sr * cp, cr * sp, -sr * sp]   # q = qy(pitch) * qx(roll)
        self.base_waist = None if waist is None else np.asarray(waist, float)

    def _set(self, q14, waist=None):
        self.d.qpos[self.qadr] = q14
        if waist is None:
            waist = self.base_waist
        self.d.qpos[self.waist_qadr] = 0.0 if waist is None else waist
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)

    def palms(self, q14, waist=None):
        """Позиции ладоней (left, right) в системе таза."""
        self._set(q14, waist)
        return (self.d.site_xpos[self.site["left"]].copy(),
                self.d.site_xpos[self.site["right"]].copy())

    def arm_segments(self, q14, waist=None):
        """Отрезки рук (плечо-локоть-запястье-ладонь) обеих сторон в системе таза —
        чтобы выбросить свои руки из облака камеры."""
        self._set(q14, waist)
        segs = []
        for s in ("left", "right"):
            pts = [self.d.xpos[self.m.body(f"{s}_{n}").id].copy()
                   for n in ("shoulder_pitch_link", "elbow_link", "wrist_roll_link")]
            pts.append(self.d.site_xpos[self.site[s]].copy())
            segs += list(zip(pts[:-1], pts[1:]))
        return segs

    def body_pose(self, name, waist=None):
        """Поза тела (pos, R) в системе таза при данных углах талии."""
        self._set(self.q, waist)
        b = self.m.body(name).id
        return self.d.xpos[b].copy(), self.d.xmat[b].reshape(3, 3).copy()

    def gravity(self, q14):
        """Моменты в суставах рук, компенсирующие вес рук (Н·м)."""
        self.d.qpos[self.qadr] = q14
        self.d.qvel[:] = 0
        mujoco.mj_forward(self.m, self.d)
        return self.d.qfrc_bias[self.vadr].copy()

    def ik(self, target_l, target_r, q_init=None, rot_weight=0.25, iters=60):
        """IK для обеих рук. Цель: точки ладоней в target_l/target_r, кисть
        ориентирована ладонью внутрь (к коробке).
        Возвращает (q14, ошибка положения в м)."""
        q = (ARMS_NOMINAL if q_init is None else np.asarray(q_init)).astype(float).copy()
        q = np.clip(q, self.lo, self.hi)
        targets = {"left": np.asarray(target_l, float), "right": np.asarray(target_r, float)}
        jacp = np.zeros((3, self.m.nv))
        jacr = np.zeros((3, self.m.nv))
        err_max = 0.0
        for side, sl in (("left", slice(0, 7)), ("right", slice(7, 14))):
            cols = self.vadr[sl]
            for _ in range(iters):
                self._set(q)
                sid = self.site[side]
                ep = targets[side] - self.d.site_xpos[sid]
                R = self.d.site_xmat[sid].reshape(3, 3)
                # ладонь смотрит внутрь (ось y кисти || y таза); наклон кисти вниз/вверх
                # (вращение вокруг y) свободен — так рука дотягивается до низкого стола
                er = np.cross(R[:, 1], [0, 1, 0])
                # пальцы (ось x кисти) — не круче FINGER_TILT_MAX к горизонту:
                # кисть, опущенная пальцами вниз, цепляет столешницу
                fx = R[:, 0]
                lim = math.sin(FINGER_TILT_MAX)
                if abs(fx[2]) > lim:
                    t = np.array([fx[0], fx[1], np.clip(fx[2], -lim, lim)])
                    t /= np.linalg.norm(t)
                    er = er + 2.0 * np.cross(fx, t)
                if np.linalg.norm(ep) < 1e-4 and np.linalg.norm(er) < 1e-3:
                    break
                mujoco.mj_jacSite(self.m, self.d, jacp, jacr, sid)
                J = np.vstack([jacp[:, cols], rot_weight * jacr[:, cols]])
                e = np.concatenate([ep, rot_weight * er])
                lam = 0.02
                JJt = J @ J.T + lam * np.eye(6)
                dq = J.T @ np.linalg.solve(JJt, e)
                # слабое притяжение к опорной позе в нуль-пространстве
                N = np.eye(7) - J.T @ np.linalg.solve(JJt, J)
                dq += 0.05 * N @ (ARMS_NOMINAL[sl] - q[sl])
                q[sl] = np.clip(q[sl] + np.clip(dq, -0.3, 0.3), self.lo[sl], self.hi[sl])
            self._set(q)
            err_max = max(err_max, float(np.linalg.norm(targets[side] - self.d.site_xpos[self.site[side]])))
        return q, err_max
