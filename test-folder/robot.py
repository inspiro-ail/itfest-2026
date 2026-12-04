"""Реальный Unitree G1 (EDU, 29 DOF) через unitree_sdk2_python. Лидар не используется.

  Ходьба — штатный контроллер Unitree: LocoClient.SetVelocity (робот в режиме ходьбы с пульта).
  Руки   — rt/arm_sdk: свой поток 50 Гц, плавное включение (вес 0..1), min-jerk траектории,
           компенсация веса рук. Ноги всегда у штатного контроллера.
  Поза   — rt/odommodestate (x, y, курс); если её нет — счисление по командам и курсу IMU.
"""
import math
import os
import sys
import threading
import time

import numpy as np

import config as C
from arms import ARM_MOTOR_IDX, ARMS_HOME, WAIST_MOTOR_IDX, Kinematics

_SDK = os.path.join(C.ROOT, "unitree_sdk2_python")
if os.path.isdir(_SDK) and _SDK not in sys.path:
    sys.path.insert(0, _SDK)

ODOM_TOPICS = ("rt/odommodestate", "rt/lf/odommodestate")


class ArmTraj:
    """Плавное движение рук (min-jerk) в пространстве суставов."""

    def __init__(self, q0):
        self.q0 = np.array(q0, float)
        self.q1 = self.q0.copy()
        self.t0, self.T = 0.0, 1e-3

    def go(self, now, q, T):
        self.q0 = self.at(now)
        self.q1 = np.array(q, float)
        self.t0, self.T = now, max(T, 1e-3)

    def at(self, now):
        s = min(max((now - self.t0) / self.T, 0.0), 1.0)
        s = s * s * s * (10 - 15 * s + 6 * s * s)
        return self.q0 + (self.q1 - self.q0) * s

    def done(self, now):
        return now - self.t0 >= self.T


class Robot:
    def __init__(self, iface=None, log=print):
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
        from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
        from unitree_sdk2py.utils.crc import CRC

        self.log = log
        ChannelFactoryInitialize(0, iface) if iface else ChannelFactoryInitialize(0)
        self.lock = threading.Lock()
        self.low = None
        self.odom_msg, self.odom_t = None, 0.0
        self.sub_low = ChannelSubscriber("rt/lowstate", LowState_)
        self.sub_low.Init(self._on_low, 10)
        self.sub_odom = []
        for t in ODOM_TOPICS:
            s = ChannelSubscriber(t, SportModeState_)
            s.Init(self._on_odom, 10)
            self.sub_odom.append(s)

        self.loco = LocoClient()
        self.loco.SetTimeout(3.0)
        self.loco.Init()

        self.kin = Kinematics()                     # только для потока рук
        self.arm_pub = ChannelPublisher("rt/arm_sdk", LowCmd_)
        self.arm_pub.Init()
        self.arm_cmd = unitree_hg_msg_dds__LowCmd_()
        self.crc = CRC()
        self.arm_on = False                         # руки под нашим управлением
        self.arm_w = 0.0                            # вес arm_sdk 0..1
        self.traj = None
        kp = [C.ARM_KP] * 5 + [C.WRIST_KP] * 2
        kd = [C.ARM_KD] * 5 + [C.WRIST_KD] * 2
        self.kp, self.kd = np.array(kp * 2), np.array(kd * 2)

        self.cmd = np.zeros(3)                      # vx, vy, wz
        self.cmd_sent = None
        self.dr = np.zeros(3)                       # счисление пути
        self.dr_t = time.monotonic()
        self.running = True
        threading.Thread(target=self._arm_loop, daemon=True).start()
        threading.Thread(target=self._vel_loop, daemon=True).start()

    # ---------- состояние ----------
    def _on_low(self, msg):
        self.low = msg

    def _on_odom(self, msg):
        with self.lock:
            self.odom_msg, self.odom_t = msg, time.monotonic()

    def wait_ready(self, timeout=10.0):
        t0 = time.monotonic()
        while self.low is None and time.monotonic() - t0 < timeout:
            time.sleep(0.05)
        time.sleep(1.0)
        info = dict(lowstate=self.low is not None, odom=self.odom_msg is not None)
        try:
            code, fsm = self.loco.GetFsmId()
            info["fsm_id"] = fsm if code == 0 else f"ошибка {code}"
        except Exception as e:  # noqa: BLE001
            info["fsm_id"] = f"ошибка {e}"
        return info

    def tilt(self):
        if self.low is None:
            return 0.0, 0.0
        return float(self.low.imu_state.rpy[0]), float(self.low.imu_state.rpy[1])

    def fallen(self):
        r, p = self.tilt()
        return abs(r) > 0.8 or abs(p) > 0.8

    def arm_state(self):
        if self.low is None:
            return ARMS_HOME.copy()
        return np.array([self.low.motor_state[i].q for i in ARM_MOTOR_IDX], float)

    def waist_state(self):
        """Талия (yaw, roll, pitch), рад."""
        if self.low is None:
            return np.zeros(3)
        return np.array([self.low.motor_state[i].q for i in WAIST_MOTOR_IDX], float)

    def pose(self):
        """(x, y, курс) — одометрия робота, если свежая, иначе счисление пути."""
        with self.lock:
            m, t = self.odom_msg, self.odom_t
        if m is not None and time.monotonic() - t < 0.5:
            return np.array([m.position[0], m.position[1], m.imu_state.rpy[2]], float)
        return self.dr.copy()

    def odom_ok(self):
        with self.lock:
            return self.odom_msg is not None and time.monotonic() - self.odom_t < 0.5

    # ---------- ходьба ----------
    def move(self, vx, vy=0.0, wz=0.0):
        v = math.hypot(vx, vy)
        if v < C.MIN_STEP_CMD:
            vx = vy = 0.0
        elif v < C.MIN_VX:                        # G1 почти не шагает медленнее MIN_VX
            vx, vy = vx * C.MIN_VX / v, vy * C.MIN_VX / v
        self.cmd[:] = [vx, vy, wz]

    def stop(self):
        self.cmd[:] = 0.0

    def _vel_loop(self):
        while self.running:
            c = self.cmd.copy()
            try:
                if np.abs(c).max() < 1e-3:
                    if self.cmd_sent is None or np.abs(self.cmd_sent).max() > 1e-3:
                        self.loco.StopMove()
                else:
                    # длительность 0.6 с: если программа зависнет, робот сам остановится
                    self.loco.SetVelocity(float(c[0]), float(c[1]), float(c[2]), 0.6)
                self.cmd_sent = c
            except Exception as e:  # noqa: BLE001
                self.log(f"[ходьба] ошибка: {e}")
            # счисление пути (если нет одометрии)
            now = time.monotonic()
            dt, self.dr_t = now - self.dr_t, now
            yaw = self.low.imu_state.rpy[2] if self.low is not None else self.dr[2]
            cs = self.cmd_sent if self.cmd_sent is not None else np.zeros(3)
            self.dr[0] += (math.cos(yaw) * cs[0] - math.sin(yaw) * cs[1]) * dt * 0.9
            self.dr[1] += (math.sin(yaw) * cs[0] + math.cos(yaw) * cs[1]) * dt * 0.9
            self.dr[2] = yaw
            time.sleep(0.1)

    # ---------- руки ----------
    def arms_to(self, q, T, waist=None):
        """Начать движение рук к q (и талии к waist = (yaw, roll, pitch), по умолчанию прямо)
        за T с (включает arm_sdk плавно)."""
        now = time.monotonic()
        w = np.zeros(3) if waist is None else np.asarray(waist, float)
        with self.lock:
            if self.traj is None:
                self.traj = ArmTraj(np.concatenate([self.arm_state(), np.zeros(3)]))
            self.traj.go(now, np.concatenate([q, w]), T)
            self.arm_on = True

    def arms_done(self):
        with self.lock:
            return self.traj is None or self.traj.done(time.monotonic())

    def arms_release(self):
        """Отдать руки штатному контроллеру (вес плавно в 0 за ~1.5 с)."""
        with self.lock:
            self.arm_on = False

    def _arm_loop(self):
        dt = 1.0 / C.CONTROL_HZ
        nxt = time.monotonic()
        while self.running or self.arm_w > 0:
            nxt += dt
            time.sleep(max(0.0, nxt - time.monotonic()))
            if self.low is None:
                continue
            with self.lock:
                on, traj = self.arm_on, self.traj
            self.arm_w += float(np.clip((1.0 if on else 0.0) - self.arm_w, -dt / 1.5, dt / 1.0))
            if self.arm_w <= 0.0 and not on:
                with self.lock:
                    self.traj = None
                continue
            qw = traj.at(time.monotonic()) if traj is not None else np.concatenate([self.arm_state(), np.zeros(3)])
            q, wst = qw[:14], qw[14:]
            tau = self.kin.gravity(q, wst) * C.GRAVITY_COMP
            cmd = self.arm_cmd
            cmd.motor_cmd[29].q = self.arm_w             # вес arm_sdk
            for k, i in enumerate(ARM_MOTOR_IDX):
                mc = cmd.motor_cmd[i]
                mc.q, mc.dq, mc.tau, mc.kp, mc.kd = float(q[k]), 0.0, float(tau[k]), float(self.kp[k]), float(self.kd[k])
            for k, i in enumerate(WAIST_MOTOR_IDX):      # талия (arm_sdk управляет и ею): прямо или к коробке
                mc = cmd.motor_cmd[i]
                mc.q, mc.dq, mc.tau, mc.kp, mc.kd = float(wst[k]), 0.0, 0.0, C.WAIST_KP, C.WAIST_KD
            cmd.crc = self.crc.Crc(cmd)
            self.arm_pub.Write(cmd)

    def shutdown(self):
        """Стоп ходьбы, руки плавно отдать контроллеру."""
        self.stop()
        try:
            self.loco.StopMove()
        except Exception:  # noqa: BLE001
            pass
        self.arms_release()
        t_end = time.monotonic() + 2.0
        while self.arm_w > 0 and time.monotonic() < t_end:
            time.sleep(0.05)
        self.running = False
