"""Симуляция площадки чемпионата в MuJoCo с тем же интерфейсом, что и у реального
робота (real_robot.py): odom(), move(), set_arms(), lidar(), tick().

Ноги — RL-политика Unitree (unitree_rl_gym, G1 12 DOF, g1_walk/assets/motion.pt),
вместо штатного контроллера ходьбы LocoClient. Руки и талия — PD, как arm_sdk.
Лидар — лучи (mj_multiRay) по схеме MID-360: 360° по азимуту, -52..+7° по углу места.
Одометрия — с искусственным дрейфом (3 % по пути, 1°/м по курсу).
"""
import math
import os
import sys

import mujoco
import numpy as np

from . import config as C
from .model import (ARM_JOINTS, LEG_JOINTS, ROOT, WAIST_JOINTS, joint_dof_adr,
                    joint_qpos_adr, robot_spec)
from .arm_ik import ARMS_HOME

sys.path.insert(0, os.path.join(ROOT, "g1_walk"))
from room_walk import NumpyPolicy, gravity_orientation  # noqa: E402

G = mujoco.mjtGeom
SIM_WALL_H = 1.0          # высокие стенки арены
WALL_NAMES = ("wall_far", "wall_left", "wall_right", "wall_near")


def yaw_of(q):
    qw, qx, qy, qz = q
    return math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))


def build_scene(table_pos=(1.3, 0.4), table_yaw=0.3, table_size=(1.0, 0.6), table_h=0.76,
                box_offset=(0.0, -0.10), box_yaw=0.15, box_mass=0.6, distractor=True,
                person_pos=(-0.9, 0.3), person_yaw=0.0,
                tables=None, box_table=0, zone_shift=(0.0, 0.0, 0.0)):
    """table_pos/table_yaw — в системе старта (робот стоит в (0,0) и смотрит по +x).
    box_offset — положение коробки в системе стола (x вдоль длинной стороны).
    tables — список столов [dict(pos, yaw, size, h), ...]; коробка на столе box_table.
    Если tables не задан — один стол из table_pos/table_yaw/table_size/table_h.
    zone_shift = (dx, dy, yaw) — центр и поворот огороженной зоны относительно
    старта робота (робота поставили не точно в центр / не параллельно стенкам)."""
    if tables is None:
        tables = [dict(pos=table_pos, yaw=table_yaw, size=table_size, h=table_h)]
    spec = robot_spec(hand_collision=True)
    spec.option.timestep = 0.004
    spec.option.iterations = 20
    spec.option.ls_iterations = 10
    spec.option.noslip_iterations = 3   # без "ползучести" коробки в ладонях
    # пирамидальный конус трения (по умолчанию): на нём обучена политика ног;
    # с эллиптическим конусом робот падает
    spec.visual.global_.offwidth = 1280
    # все геомы робота — в группу 3 (лидар их не видит, коллизии работают)
    # Биты коллизий: стопы 1/1, кисти 2/2, остальное тело 4/0 (без самоколлизий —
    # как в 12-DOF модели, на которой обучена политика ног), сцена 3/7.
    for g in spec.geoms:
        if g.group == 0:
            g.group = 3
        if g.contype == 1:
            foot = g.type == G.mjGEOM_SPHERE and "ankle_roll" in g.parent.name
            if not foot:
                g.contype, g.conaffinity = 4, 0
    w = spec.worldbody
    spec.default.geom.contype = 3
    spec.default.geom.conaffinity = 7
    tex = spec.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D,
                           builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER, mark=mujoco.mjtMark.mjMARK_EDGE,
                           rgb1=[0.25, 0.3, 0.35], rgb2=[0.2, 0.25, 0.3], markrgb=[0.6, 0.6, 0.6],
                           width=300, height=300)
    spec.add_material(name="grid", textures=["", "grid"], texrepeat=[8, 8], texuniform=True)
    w.add_geom(name="floor", type=G.mjGEOM_PLANE, size=[0, 0, 0.05], material="grid", group=0)
    w.add_light(pos=[2, 0, 4], dir=[0, 0, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, castshadow=0)
    # арена из config (в системе зоны = системе старта при zone_shift = 0): стенки по
    # внутренним граням ZONE_X/ZONE_Y, в ближней стенке проём DOOR_W у левой стенки
    WALL_H, WALL_T = SIM_WALL_H, 0.05
    zx0, zx1 = C.ZONE_X
    zy0, zy1 = C.ZONE_Y
    zb = w.add_body(name="zone", pos=[zone_shift[0], zone_shift[1], 0],
                    quat=[math.cos(zone_shift[2] / 2), 0, 0, math.sin(zone_shift[2] / 2)])
    gy0 = zy1 - C.DOOR_W if C.DOOR_W else zy1
    walls = [("wall_far", (zx1, zx1 + WALL_T), (zy0 - WALL_T, zy1 + WALL_T)),
             ("wall_left", (zx0 - WALL_T, zx1 + WALL_T), (zy1, zy1 + WALL_T)),
             ("wall_right", (zx0 - WALL_T, zx1 + WALL_T), (zy0 - WALL_T, zy0)),
             ("wall_near", (zx0 - WALL_T, zx0), (zy0 - WALL_T, gy0))]
    for name, (ax, bx_), (ay, by_) in walls:
        zb.add_geom(name=name, type=G.mjGEOM_BOX, pos=[(ax + bx_) / 2, (ay + by_) / 2, WALL_H / 2],
                    size=[(bx_ - ax) / 2, (by_ - ay) / 2, WALL_H / 2], rgba=[1, 0.85, 0.1, 1], group=0)
    # столы
    th = 0.03
    for i, t in enumerate(tables):
        L, Wd = t["size"]
        h = t["h"]
        tq = [math.cos(t["yaw"] / 2), 0, 0, math.sin(t["yaw"] / 2)]
        tb = w.add_body(name="table" if i == 0 else f"table{i}", pos=[t["pos"][0], t["pos"][1], 0], quat=tq)
        tb.add_geom(type=G.mjGEOM_BOX, pos=[0, 0, h - th / 2], size=[L / 2, Wd / 2, th / 2],
                    rgba=[0.55, 0.4, 0.25, 1], group=0, friction=[0.6, 0.01, 0.001])
        for sx in (-1, 1):
            for sy in (-1, 1):
                tb.add_geom(type=G.mjGEOM_BOX, pos=[sx * (L / 2 - 0.04), sy * (Wd / 2 - 0.04), (h - th) / 2],
                            size=[0.025, 0.025, (h - th) / 2], rgba=[0.3, 0.3, 0.3, 1], group=0)
    t = tables[box_table]
    table_pos, table_yaw, table_h = t["pos"], t["yaw"], t["h"]
    # коробка
    bx, by, bz = C.BOX_SIZE
    c, s = math.cos(table_yaw), math.sin(table_yaw)
    wx = table_pos[0] + c * box_offset[0] - s * box_offset[1]
    wy = table_pos[1] + s * box_offset[0] + c * box_offset[1]
    by_ = table_yaw + box_yaw
    box = w.add_body(name="box", pos=[wx, wy, table_h + bz / 2 + 0.002],
                     quat=[math.cos(by_ / 2), 0, 0, math.sin(by_ / 2)])
    box.add_freejoint(name="box_free")
    box.add_geom(name="box_geom", type=G.mjGEOM_BOX, size=[bx / 2, by / 2, bz / 2], mass=box_mass,
                 rgba=[0.75, 0.55, 0.3, 1], group=0, friction=[1.2, 0.02, 0.001], condim=4)
    if distractor:
        # рабочий стол команды с ноутбуком ВНЕ зоны — не должен приниматься за цель
        d = w.add_body(name="work_table", pos=[-1.2, -2.0, 0])
        d.add_geom(type=G.mjGEOM_BOX, pos=[0, 0, 0.735], size=[0.6, 0.35, 0.015], rgba=[0.8, 0.8, 0.8, 1], group=0)
        d.add_geom(type=G.mjGEOM_BOX, pos=[0, 0, 0.36], size=[0.55, 0.3, 0.36], rgba=[0.5, 0.5, 0.5, 1], group=0)
        d.add_geom(type=G.mjGEOM_BOX, pos=[0.1, 0, 0.85], size=[0.15, 0.12, 0.10], rgba=[0.1, 0.1, 0.1, 1], group=0)
    if person_pos is not None:
        # член команды, которому надо отдать коробку (ноги, торс, руки, голова)
        q = [math.cos(person_yaw / 2), 0, 0, math.sin(person_yaw / 2)]
        p = w.add_body(name="person", pos=[person_pos[0], person_pos[1], 0], quat=q)
        skin, cloth, jeans = [0.9, 0.75, 0.6, 1], [0.2, 0.4, 0.8, 1], [0.15, 0.2, 0.35, 1]
        for sy in (-0.1, 0.1):
            p.add_geom(type=G.mjGEOM_CAPSULE, fromto=[0, sy, 0.08, 0, sy, 0.85], size=[0.07, 0, 0], rgba=jeans, group=0)
        p.add_geom(type=G.mjGEOM_BOX, pos=[0, 0, 1.17], size=[0.11, 0.2, 0.3], rgba=cloth, group=0)
        for sy in (-0.26, 0.26):   # руки слегка вперёд — готов принять коробку
            p.add_geom(type=G.mjGEOM_CAPSULE, fromto=[0, sy, 1.42, 0.25, sy * 0.8, 1.05], size=[0.045, 0, 0],
                       rgba=cloth, group=0)
        p.add_geom(type=G.mjGEOM_SPHERE, pos=[0, 0, 1.62], size=[0.11, 0, 0], rgba=skin, group=0)
    return spec


class SimRobot:
    def __init__(self, scene_kwargs=None, odom_drift=True, seed=0, n_rays=5000):
        self.spec = build_scene(**(scene_kwargs or {}))
        self.m = self.spec.compile()
        self.d = mujoco.MjData(self.m)
        m = self.m
        self.leg_q = joint_qpos_adr(m, LEG_JOINTS)
        self.leg_v = joint_dof_adr(m, LEG_JOINTS)
        self.arm_q = joint_qpos_adr(m, ARM_JOINTS)
        self.arm_v = joint_dof_adr(m, ARM_JOINTS)
        self.waist_q = joint_qpos_adr(m, WAIST_JOINTS)
        self.waist_v = joint_dof_adr(m, WAIST_JOINTS)
        self.act = {n: i for i, n in enumerate(m.actuator(i).name for i in range(m.nu))}
        jn = lambda j: j.replace("_joint", "")
        self.leg_act = np.array([self.act[jn(j)] for j in LEG_JOINTS])
        self.arm_act = np.array([self.act[jn(j)] for j in ARM_JOINTS])
        self.waist_act = np.array([self.act[jn(j)] for j in WAIST_JOINTS])
        self.lidar_site = m.site("lidar").id
        self.box_body = m.body("box").id

        import yaml
        with open(os.path.join(ROOT, "g1_walk", "assets", "g1.yaml")) as f:
            cfg = yaml.safe_load(f)
        self.kps = np.array(cfg["kps"], float)
        self.kds = np.array(cfg["kds"], float)
        self.default = np.array(cfg["default_angles"], float)
        self.cmd_scale = np.array(cfg["cmd_scale"], float)
        self.cfg = cfg
        self.policy = NumpyPolicy(os.path.join(ROOT, "g1_walk", "assets", "motion.pt"))
        self.decim = round(C.CONTROL_DT / m.opt.timestep)
        self.obs = np.zeros(cfg["num_obs"], np.float32)
        self.action = np.zeros(12, np.float32)
        self.leg_target = self.default.copy()

        # стартовая поза
        self.d.qpos[self.leg_q] = self.default
        self.d.qpos[self.arm_q] = ARMS_HOME
        self.d.qpos[2] = 0.79
        mujoco.mj_forward(m, self.d)
        self.cmd = np.zeros(3)
        self.cmd_target = np.zeros(3)
        self.waist_target = np.zeros(3)
        self.arm_target = ARMS_HOME.copy()
        self.arm_tau = np.zeros(14)
        self.arm_kp = np.array([C.ARM_KP] * 5 + [C.WRIST_KP] * 2 + [C.ARM_KP] * 5 + [C.WRIST_KP] * 2)
        self.arm_kd = np.array([C.ARM_KD] * 5 + [C.WRIST_KD] * 2 + [C.ARM_KD] * 5 + [C.WRIST_KD] * 2)
        self.arm_enabled = False
        self.counter = 0
        self.phase_t = 0.0
        # стойка без шагов (как штатный контроллер G1 при нулевой скорости)
        self.stand_req = False
        self.standing = False
        self.stand_t = 0.0
        self.stand_dx = 0.04              # первую секунду — стопы рядом, потом до 0.075
        self.stand_req_t = 0.0
        self.q_stand0 = self.default.copy()
        self.foot_bodies = [m.body("left_ankle_roll_link").id, m.body("right_ankle_roll_link").id]
        self.pelvis_body = m.body("pelvis").id

        self.rng = np.random.default_rng(seed)
        self.n_rays = n_rays
        self.lidar_period = 0.1
        self.next_lidar = 0.0
        self.odom_drift = odom_drift
        self.odom_pose = np.zeros(3)
        self._prev_true = self.true_pose()
        self._origin = self.true_pose()  # система старта = начальная поза

    # ---------- интерфейс робота ----------
    def now(self):
        return self.d.time

    def true_pose(self):
        q = self.d.qpos
        return np.array([q[0], q[1], yaw_of(q[3:7])])

    def odom(self):
        return self.odom_pose.copy()

    def pelvis_height(self):
        return float(self.d.qpos[2])

    def tilt(self):
        """(крен, тангаж) таза, рад — как IMU."""
        w, x, y, z = self.d.qpos[3:7]
        roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
        pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
        return roll, pitch

    def waist_state(self):
        return self.d.qpos[self.waist_q].copy()

    def set_waist_pitch(self, a):
        self.waist_target[2] = a

    def move(self, vx, vy, wz):
        self.cmd_target[:] = [vx, vy, wz]

    def stop(self):
        self.cmd_target[:] = 0

    def stand_still(self, on=True):
        """Стоять на месте без переступаний (руки вытянуты к столу). Включается
        в момент двойной опоры; пока стоит, команды скорости игнорируются."""
        if on and not self.stand_req:
            self.stand_req_t = self.d.time
        self.stand_req = bool(on)
        if not on:
            self.standing = False

    def is_standing(self):
        return self.standing

    def arm_state(self):
        return self.d.qpos[self.arm_q].copy()

    def set_arms(self, q14, tau_ff=None):
        if q14 is None:
            self.arm_enabled = False
            return
        self.arm_enabled = True
        self.arm_target = np.asarray(q14, float).copy()
        self.arm_tau = np.zeros(14) if tau_ff is None else np.asarray(tau_ff, float)

    def say(self, text):
        pass

    def camera_frame(self, w=640, h=480):
        """Кадр с камеры в голове (как cam_server.py на роботе): JPEG + глубина + K."""
        import cv2
        from .model import SIM_CAM_FOVY
        from .vision import Frame
        if not hasattr(self, "_rends"):
            self._rends = {}
        if (w, h) not in self._rends:
            rd = mujoco.Renderer(self.m, h, w)
            rd.enable_depth_rendering()
            self._rends[(w, h)] = (mujoco.Renderer(self.m, h, w), rd)
        rc, rd = self._rends[(w, h)]
        cam = self.m.camera("head_cam").id
        rc.update_scene(self.d, camera=cam)
        rgb = rc.render()
        rd.update_scene(self.d, camera=cam)
        depth = rd.render().astype(np.float32)
        depth[depth > 8.0] = 0.0
        ok, jpg = cv2.imencode(".jpg", rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])
        f = (h / 2) / math.tan(math.radians(SIM_CAM_FOVY) / 2)
        return Frame(jpg.tobytes(), w, h, depth, np.array([f, f, w / 2, h / 2]), self.d.time)

    def fallen(self):
        return self.d.qpos[2] < 0.5

    def box_pos(self):
        return self.d.xpos[self.box_body].copy()

    def lidar(self):
        """Новое облако (Nx3, система робота на полу: x вперёд, z вверх) или None."""
        if self.d.time < self.next_lidar:
            return None
        self.next_lidar = self.d.time + self.lidar_period
        n = self.n_rays
        az = self.rng.uniform(-math.pi, math.pi, n)
        el = np.radians(self.rng.uniform(-52, 7, n))
        yaw = yaw_of(self.d.qpos[3:7])
        dirs = np.c_[np.cos(el) * np.cos(az + yaw), np.cos(el) * np.sin(az + yaw), np.sin(el)]
        org = self.d.site_xpos[self.lidar_site].copy()
        dist = np.zeros(n)
        geomid = np.zeros(n, np.int32)
        mask = np.array([1, 0, 0, 0, 0, 0], np.uint8)
        mujoco.mj_multiRay(self.m, self.d, org, dirs.flatten(), mask, 1, -1, geomid, dist, None, n, C.LIDAR_MAX_RANGE)
        ok = (dist > C.LIDAR_MIN_RANGE) & (dist < C.LIDAR_MAX_RANGE)
        Pw = org + dirs[ok] * dist[ok, None]
        Pw += self.rng.normal(0, 0.01, Pw.shape)
        # мировая -> система робота (истинная поза, как после трансформации по IMU)
        px, py = self.d.qpos[0], self.d.qpos[1]
        c, s = math.cos(yaw), math.sin(yaw)
        dx, dy = Pw[:, 0] - px, Pw[:, 1] - py
        return np.c_[c * dx + s * dy, -s * dx + c * dy, Pw[:, 2]], self.d.time

    def tick(self):
        """Один шаг управления (0.02 с)."""
        # плавный разгон, как у штатного контроллера
        dv = np.array([1.0, 1.0, 2.0]) * C.CONTROL_DT
        self.cmd += np.clip(self.cmd_target - self.cmd, -dv, dv)
        if self.stand_req and not self.standing:
            fl, fr = (self.d.xpos[b] for b in self.foot_bodies)
            yaw = yaw_of(self.d.qpos[3:7])
            dx = math.cos(yaw) * (fl[0] - fr[0]) + math.sin(yaw) * (fl[1] - fr[1])
            # обе стопы на полу, рядом (не посреди шага), корпус почти не едет
            if (max(fl[2], fr[2]) < 0.04 and abs(fl[2] - fr[2]) < 0.006 and abs(dx) < (self.stand_dx if self.d.time - self.stand_req_t < 1.0 else 0.075)
                    and np.linalg.norm(self.d.qvel[:2]) < 0.12):
                self.standing = True
                self.stand_t = self.d.time
                self.q_stand0 = self.d.qpos[self.leg_q].copy()
        if self.standing:
            self.cmd[:] = 0
            self.action[:] = 0
            self.phase_t = 0.0
        else:
            self._policy_step()
        for _ in range(self.decim):
            self._physics_step()
        self._update_odom()

    # ---------- внутреннее ----------
    def _policy_step(self):
        d = self.d
        o = self.obs
        n = 12
        moving = np.linalg.norm(self.cmd) > 0.02
        o[:3] = d.qvel[3:6] * self.cfg["ang_vel_scale"]
        o[3:6] = gravity_orientation(d.qpos[3:7])
        o[6:9] = self.cmd * self.cmd_scale
        o[9:21] = (d.qpos[self.leg_q] - self.default) * self.cfg["dof_pos_scale"]
        o[21:33] = d.qvel[self.leg_v] * self.cfg["dof_vel_scale"]
        o[33:45] = self.action
        phase = self.phase_t % 0.8 / 0.8
        o[45:47] = [math.sin(2 * math.pi * phase), math.cos(2 * math.pi * phase)]
        self.phase_t += C.CONTROL_DT
        self.action = self.policy(o)
        self.leg_target = self.action * self.cfg["action_scale"] + self.default

    def _physics_step(self):
        d = self.d
        if self.standing:
            self._stand_ctrl()
        else:
            d.ctrl[self.leg_act] = (self.leg_target - d.qpos[self.leg_q]) * self.kps - d.qvel[self.leg_v] * self.kds
        d.ctrl[self.waist_act] = (self.waist_target - d.qpos[self.waist_q]) * 300 - d.qvel[self.waist_v] * 5
        tgt = self.arm_target if self.arm_enabled else ARMS_HOME
        tau = (tgt - d.qpos[self.arm_q]) * self.arm_kp - d.qvel[self.arm_v] * self.arm_kd
        if self.arm_enabled:
            tau += self.arm_tau
        else:
            tau += d.qfrc_bias[self.arm_v]
        d.ctrl[self.arm_act] = tau
        mujoco.mj_step(self.m, d)

    def _stand_ctrl(self):
        """Стойка: жёсткий PD к стоячей позе + удержание центра масс над стопами
        голеностопами (pitch/roll)."""
        d = self.d
        f = min(1.0, (d.time - self.stand_t) / 0.4)
        tgt = self.q_stand0 + f * (self.default - self.q_stand0)
        yaw = yaw_of(d.qpos[3:7])
        c, s = math.cos(yaw), math.sin(yaw)
        e = d.subtree_com[self.pelvis_body] - 0.5 * (d.xpos[self.foot_bodies[0]] + d.xpos[self.foot_bodies[1]])
        v = d.qvel[0:2]
        ex, ey = c * e[0] + s * e[1] - 0.03, -s * e[0] + c * e[1]
        vx, vy = c * v[0] + s * v[1], -s * v[0] + c * v[1]
        tgt[[4, 10]] += 10.0 * ex + 2.0 * vx
        tgt[[5, 11]] -= 10.0 * ey + 2.0 * vy
        self.leg_target = tgt
        d.ctrl[self.leg_act] = (tgt - d.qpos[self.leg_q]) * self.kps * 3 - d.qvel[self.leg_v] * self.kds * 3

    def _update_odom(self):
        cur = self.true_pose()
        prev = self._prev_true
        self._prev_true = cur
        dx, dy = cur[0] - prev[0], cur[1] - prev[1]
        c, s = math.cos(prev[2]), math.sin(prev[2])
        fwd, lat = c * dx + s * dy, -s * dx + c * dy
        dyaw = math.atan2(math.sin(cur[2] - prev[2]), math.cos(cur[2] - prev[2]))
        if self.odom_drift:
            fwd *= 1.03
            dyaw += math.radians(1.0) * math.hypot(dx, dy)
        o = self.odom_pose
        c, s = math.cos(o[2]), math.sin(o[2])
        o[0] += c * fwd - s * lat
        o[1] += s * fwd + c * lat
        o[2] = math.atan2(math.sin(o[2] + dyaw), math.cos(o[2] + dyaw))
