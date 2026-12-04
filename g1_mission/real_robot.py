"""Реальный Unitree G1 (EDU) через unitree_sdk2_python, тот же интерфейс, что у SimRobot.

  Ходьба   — штатный контроллер Unitree (LocoClient.SetVelocity), робот в режиме ходьбы.
  Руки     — rt/arm_sdk (LowCmd_ hg, вес motor_cmd[29].q = 0..1 плавно смешивает наши
             команды с командами штатного контроллера; ноги остаются за ним).
  Лидар    — rt/utlidar/cloud_livox_mid360 (PointCloud2, 10 Гц).
  Одометрия — rt/odommodestate (SportModeState_), резерв — счисление по командам + IMU.

Запуск — g1_mission/run_real.py. Робот ВСЕГДА на страховочном кране!
"""
import math
import threading
import time

import numpy as np

from . import config as C
from .arm_ik import ArmKinematics
from .model import ARM_MOTOR_IDX, WAIST_MOTOR_IDX


def rot_rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    return Rz @ Ry @ Rx


def rot_between(a, b):
    """Поворот, переводящий единичный вектор a в b."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3) if c > 0 else -np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * (1 / (1 + c))


def fit_floor(P, iters=300, thr=0.02, rng=np.random.default_rng(0)):
    """RANSAC: плоскость пола (нормаль почти вертикальна). Возвращает (n, d, inliers): n·p + d = 0."""
    best = (None, None, 0)
    if len(P) < 50:
        return best
    for _ in range(iters):
        s = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0])
        if np.linalg.norm(n) < 1e-6:
            continue
        n /= np.linalg.norm(n)
        if abs(n[2]) < 0.85:
            continue
        if n[2] < 0:
            n = -n
        d = -float(n @ s[0])
        k = int((np.abs(P @ n + d) < thr).sum())
        if k > best[2]:
            best = (n, d, k)
    return best


def decode_pointcloud2(msg):
    """PointCloud2_ -> Nx3 float32 (поля x, y, z)."""
    off = {f.name: f.offset for f in msg.fields}
    step = msg.point_step
    raw = msg.data if isinstance(msg.data, (bytes, bytearray)) else bytes(msg.data)
    buf = np.frombuffer(raw, dtype=np.uint8)
    n = len(buf) // step
    if n == 0:
        return np.zeros((0, 3), np.float32)
    rows = buf[: n * step].reshape(n, step)
    out = np.empty((n, 3), np.float32)
    for i, k in enumerate("xyz"):
        o = off[k]
        out[:, i] = rows[:, o:o + 4].copy().view(np.float32).ravel()
    return out[np.isfinite(out).all(1)]


class RealRobot:
    STAND_COMP = C.REAL_STAND_COMP   # см. config: недолёт к точке захвата на проскакивание
    def __init__(self, iface=None, kin=None, log=print):
        from unitree_sdk2py.core.channel import (ChannelFactoryInitialize, ChannelPublisher,
                                                 ChannelSubscriber)
        from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
        from unitree_sdk2py.idl.sensor_msgs.msg.dds_ import PointCloud2_
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
        from unitree_sdk2py.utils.crc import CRC

        self.log = log
        if iface:
            ChannelFactoryInitialize(0, iface)
        else:
            ChannelFactoryInitialize(0)
        self.kin = kin or ArmKinematics(wrist_dof=C.WRIST_DOF)
        self.lock = threading.Lock()

        self.loco = LocoClient()
        self.loco.SetTimeout(3.0)
        self.loco.Init()

        self.low = None
        self.odom_msg = None
        self.odom_t = 0.0
        self.cloud = None
        self.cloud_new = False
        self.sub_low = ChannelSubscriber("rt/lowstate", LowState_)
        self.sub_low.Init(self._on_low, 10)
        self.sub_odom = []
        for t in C.ODOM_TOPICS:
            s = ChannelSubscriber(t, SportModeState_)
            s.Init(self._on_odom, 10)
            self.sub_odom.append(s)
        self.sub_cloud = ChannelSubscriber(C.LIDAR_TOPIC, PointCloud2_)
        self.sub_cloud.Init(self._on_cloud, 2)

        self.arm_pub = ChannelPublisher("rt/arm_sdk", LowCmd_)
        self.arm_pub.Init()
        self.arm_cmd = unitree_hg_msg_dds__LowCmd_()
        self.crc = CRC()
        self.waist_pitch = 0.0
        self.arm_target = None
        self.arm_tau = np.zeros(14)
        self.arm_weight = 0.0
        self.arm_enable = False
        kp = [C.ARM_KP] * 5 + [C.WRIST_KP] * 2
        kd = [C.ARM_KD] * 5 + [C.WRIST_KD] * 2
        self.arm_kp = np.array(kp * 2)
        self.arm_kd = np.array(kd * 2)

        # лидар: внешняя калибровка (лидар -> torso_link) и поправка по полу
        self.R_ext = rot_rpy(*C.LIDAR_RPY)
        self.t_ext = np.array(C.LIDAR_XYZ)
        self.z_offset = C.PELVIS_HEIGHT     # высота таза над полом
        self.calibrated = not C.LIDAR_AUTOCAL
        self.cal_pts = []

        # команда скорости — отдельный поток (RPC не должен тормозить цикл управления)
        self.cmd = np.zeros(3)
        self.cmd_sent = None
        self.running = True
        self.vel_thread = threading.Thread(target=self._vel_loop, daemon=True)
        self.vel_thread.start()

        # счисление пути, если одометрии нет
        self.dr_pose = np.zeros(3)
        self.dr_t = time.monotonic()
        self.next_tick = time.monotonic()
        self.audio = None

    # ---------- подписки ----------
    def _on_low(self, msg):
        self.low = msg

    def _on_odom(self, msg):
        with self.lock:
            self.odom_msg = msg
            self.odom_t = time.monotonic()

    def _on_cloud(self, msg):
        with self.lock:
            self.cloud = msg
            self.cloud_new = True

    def wait_ready(self, timeout=10.0):
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            if self.low is not None:
                break
            time.sleep(0.05)
        ok_low = self.low is not None
        time.sleep(1.0)
        info = dict(lowstate=ok_low, odom=self.odom_msg is not None, lidar=self.cloud is not None)
        try:
            code, fsm = self.loco.GetFsmId()
            info["fsm_id"] = fsm if code == 0 else f"err {code}"
        except Exception as e:  # noqa: BLE001
            info["fsm_id"] = f"err {e}"
        return info

    # ---------- интерфейс робота ----------
    def now(self):
        return time.monotonic()

    def odom(self):
        with self.lock:
            m, t = self.odom_msg, self.odom_t
        if m is not None and time.monotonic() - t < 0.5:
            return np.array([m.position[0], m.position[1], m.imu_state.rpy[2]], float)
        return self.dr_pose.copy()

    def pelvis_height(self):
        return self.z_offset

    def move(self, vx, vy, wz):
        if getattr(self, "_stand", False):
            self.cmd[:] = 0
            return
        # реальный G1 почти не шагает при |v| < MIN_VX: явные малые команды поднимаем
        # до MIN_VX (иначе последние сантиметры у стола он не проходит), совсем малые — ноль
        v = math.hypot(vx, vy)
        if v < C.MIN_STEP_CMD:
            vx = vy = 0.0
        elif v < C.MIN_VX:
            vx, vy = vx * C.MIN_VX / v, vy * C.MIN_VX / v
        self.cmd[:] = [vx, vy, wz]

    def stop(self):
        self.cmd[:] = 0

    def stand_still(self, on=True):
        """Захват у стола: стоять без шагов. Штатный контроллер G1 при нулевой скорости
        (StopMove) стоит на месте; [ТЕСТ-ДЕНЬ] проверить, что с вытянутыми руками
        он не переступает к столу."""
        self._stand = bool(on)
        if on:
            self.cmd[:] = 0

    def is_standing(self):
        return getattr(self, "_stand", False)

    def arm_state(self):
        if self.low is None:
            return np.zeros(14)
        return np.array([self.low.motor_state[i].q for i in ARM_MOTOR_IDX], float)

    def tilt(self):
        """(крен, тангаж) таза по IMU, рад."""
        if self.low is None:
            return 0.0, 0.0
        return float(self.low.imu_state.rpy[0]), float(self.low.imu_state.rpy[1])

    def set_waist_pitch(self, a):
        """Тангаж талии (рад, <0 — корпус назад); действует, пока руки под arm_sdk."""
        self.waist_pitch = float(a)

    def waist_state(self):
        if self.low is None:
            return np.zeros(3)
        return np.array([self.low.motor_state[i].q for i in WAIST_MOTOR_IDX], float)

    def set_arms(self, q14, tau_ff=None):
        if q14 is None:
            self.arm_enable = False
            return
        if self.arm_target is None or not self.arm_enable:
            self.arm_enable = True
        self.arm_target = np.asarray(q14, float).copy()
        self.arm_tau = np.zeros(14) if tau_ff is None else np.asarray(tau_ff, float)

    def say(self, text):
        try:
            if self.audio is None:
                from unitree_sdk2py.g1.audio.g1_audio_client import AudioClient
                self.audio = AudioClient()
                self.audio.SetTimeout(1.0)
                self.audio.Init()
            threading.Thread(target=self.audio.TtsMaker, args=(text, 1), daemon=True).start()
        except Exception:  # noqa: BLE001
            pass

    def fallen(self):
        if self.low is None:
            return False
        r, p = self.low.imu_state.rpy[0], self.low.imu_state.rpy[1]
        return abs(r) > 0.8 or abs(p) > 0.8

    def tick(self):
        """Ждём следующий такт 50 Гц, публикуем команду рукам, ведём счисление пути."""
        self.next_tick += C.CONTROL_DT
        dt = self.next_tick - time.monotonic()
        if dt > 0:
            time.sleep(dt)
        else:
            self.next_tick = time.monotonic()
        self._publish_arms()
        self._dead_reckon()

    # ---------- лидар ----------
    def lidar(self):
        with self.lock:
            if not self.cloud_new:
                return None
            msg = self.cloud
            self.cloud_new = False
        P = decode_pointcloud2(msg)
        r = np.linalg.norm(P, axis=1)
        P = P[(r > C.LIDAR_MIN_RANGE) & (r < C.LIDAR_MAX_RANGE)]
        B = self.to_base(P)
        if not self.calibrated:
            self.cal_pts.append(B)
            if len(self.cal_pts) >= 8:
                self._autocal()
            return None
        # для поиска стола и человека нужны точки 0.08..2.2 (низкие стенки зоны — для привязки к карте) м над полом
        B = B[(B[:, 2] > 0.08) & (B[:, 2] < 2.2)]
        return B, time.monotonic()

    def to_base(self, P):
        """Точки лидара -> система робота на полу (x вперёд, y влево, z вверх от пола)."""
        pt = P @ self.R_ext.T + self.t_ext                                   # torso_link
        waist = self.waist_state()
        tp, tR = self.kin.body_pose("torso_link", waist)                    # torso -> pelvis
        pp = pt @ tR.T + tp
        if self.low is not None:
            r, p = self.low.imu_state.rpy[0], self.low.imu_state.rpy[1]
        else:
            r = p = 0.0
        Rl = rot_rpy(r, p, 0.0)                                              # pelvis -> горизонт
        B = pp @ Rl.T
        B[:, 2] += self.z_offset
        return B

    def _autocal(self):
        """Поправка крена/тангажа лидара и высоты по полу (робот стоит на старте)."""
        B = np.vstack(self.cal_pts)
        self.cal_pts = []
        h = np.hypot(B[:, 0], B[:, 1])
        cand = B[(h > 0.6) & (h < 3.5) & (np.abs(B[:, 2]) < 0.35)]
        n, d, k = fit_floor(cand)
        if n is None or k < 200:
            self.log(f"[лидар] пол не найден (кандидатов {len(cand)}, inliers {k}) — "
                     f"калибровка по умолчанию, ПРОВЕРЬТЕ LIDAR_RPY в config.py")
            self.calibrated = True
            return
        tilt = math.degrees(math.acos(min(1.0, n[2])))
        # поворот, выравнивающий нормаль пола с вертикалью, переносим в систему лидара
        Rc = rot_between(n, np.array([0, 0, 1.0]))
        if tilt < 15:
            # Rc действует в системе горизонта; при стоящем роботе она почти совпадает с torso
            self.R_ext = Rc @ self.R_ext
            self.t_ext = Rc @ self.t_ext
        floor_z = -d  # высота пола в текущих координатах (n ≈ z)
        self.z_offset -= floor_z
        self.calibrated = True
        self.log(f"[лидар] калибровка по полу: наклон {tilt:.1f}°, пол был на z={floor_z:+.3f} м, "
                 f"высота таза теперь {self.z_offset:.3f} м (точек пола {k})")
        if tilt >= 15:
            self.log("[лидар] наклон > 15° — вероятно, неверный LIDAR_RPY (лидар перевёрнут?). "
                     "Проверьте снимок run_real --dry-run в g1_mission/logs/")

    # ---------- руки ----------
    def _publish_arms(self):
        if self.low is None:
            return
        target_w = 1.0 if self.arm_enable else 0.0
        rate = C.CONTROL_DT / (1.0 if self.arm_enable else 1.5)
        self.arm_weight += float(np.clip(target_w - self.arm_weight, -rate, rate))
        if self.arm_weight <= 0.0 and not self.arm_enable:
            if self.arm_target is None:
                return
        q = self.arm_target if self.arm_target is not None else self.arm_state()
        cmd = self.arm_cmd
        cmd.motor_cmd[29].q = self.arm_weight
        for k, i in enumerate(ARM_MOTOR_IDX):
            mc = cmd.motor_cmd[i]
            mc.q = float(q[k])
            mc.dq = 0.0
            mc.tau = float(self.arm_tau[k])
            mc.kp = float(self.arm_kp[k])
            mc.kd = float(self.arm_kd[k])
        for k, i in enumerate(WAIST_MOTOR_IDX):   # талия: ровно, наклон назад — только тангаж
            mc = cmd.motor_cmd[i]
            wq = self.waist_pitch if k == 2 else 0.0
            mc.q, mc.dq, mc.tau, mc.kp, mc.kd = wq, 0.0, 0.0, C.WAIST_KP, C.WAIST_KD
        cmd.crc = self.crc.Crc(cmd)
        self.arm_pub.Write(cmd)
        if self.arm_weight <= 0.0 and not self.arm_enable:
            self.arm_target = None

    # ---------- ходьба ----------
    def _vel_loop(self):
        period = 0.1
        while self.running:
            c = self.cmd.copy()
            try:
                if np.abs(c).max() < 1e-3:
                    if self.cmd_sent is None or np.abs(self.cmd_sent).max() > 1e-3:
                        self.loco.StopMove()
                else:
                    # duration 0.6 с: если программа зависнет, робот сам остановится
                    self.loco.SetVelocity(float(c[0]), float(c[1]), float(c[2]), 0.6)
                self.cmd_sent = c
            except Exception as e:  # noqa: BLE001
                self.log(f"[loco] ошибка: {e}")
            time.sleep(period)

    def _dead_reckon(self):
        now = time.monotonic()
        dt, self.dr_t = now - self.dr_t, now
        c = self.cmd_sent if self.cmd_sent is not None else np.zeros(3)
        p = self.dr_pose
        yaw = self.low.imu_state.rpy[2] if self.low is not None else p[2] + c[2] * dt
        cy, sy = math.cos(yaw), math.sin(yaw)
        p[0] += (cy * c[0] - sy * c[1]) * dt * 0.9
        p[1] += (sy * c[0] + cy * c[1]) * dt * 0.9
        p[2] = yaw

    def shutdown(self):
        """Остановить ходьбу и плавно отдать руки штатному контроллеру."""
        self.cmd[:] = 0
        try:
            self.loco.StopMove()
        except Exception:  # noqa: BLE001
            pass
        self.arm_enable = False
        t_end = time.monotonic() + 1.3
        while time.monotonic() < t_end and self.arm_target is not None:
            self.tick()
        self.running = False
