"""
G1 ходит в комнате 3 x 3 м. Когда впереди стена (ближе WALL_DIST), робот
останавливается и поворачивается на 45 градусов; если стена всё ещё впереди —
ещё на 45, и так далее. Ходьба — готовая RL-политика Unitree (unitree_rl_gym,
G1 12 DOF, ноги), команды: [vx, vy, wz].

Запуск:
    python g1_walk\\room_walk.py              # с окном MuJoCo
    python g1_walk\\room_walk.py --headless   # без окна (быстрая проверка)
"""
import argparse
import math
import os
import time
import warnings

import mujoco
import mujoco.viewer
import numpy as np
import torch
import yaml

warnings.filterwarnings("ignore", message=".*torch.jit.load.*")
HERE = os.path.dirname(os.path.abspath(__file__))

# --- параметры поведения ---
WALK_SPEED = 0.5            # м/с вперёд
TURN_STEP = math.radians(45)
TURN_RATE_MAX = 1.0         # рад/с (максимум, на котором обучена политика)
TURN_GAIN = 6.0             # чем больше, тем резче доводка в конце поворота
WALL_DIST = 0.7             # м: ближе — поворачиваем
PAUSE = 2.85               # с: стоим между поворотами (полный круг ~30 с)
NUM_TURNS = 8               # 8 x 45° = 360°, потом стоим
SIM_DT = 0.005              # шаг физики, с (0.01 — ещё быстрее, но физика грубее)
WALL_GROUP = 3              # группа геомов стен в room_scene.xml


def gravity_orientation(q):
    qw, qx, qy, qz = q
    return np.array([2 * (-qz * qx + qw * qy),
                     -2 * (qz * qy + qw * qx),
                     1 - 2 * (qw * qw + qz * qz)])


def yaw_of(q):
    qw, qx, qy, qz = q
    return math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class NumpyPolicy:
    """Та же сеть (LSTM 64 + MLP 32 ELU), что и motion.pt, но на numpy:
    в ~50 раз быстрее вызова torch для одного наблюдения."""

    def __init__(self, path):
        sd = {k: v.numpy().astype(np.float32) for k, v in torch.jit.load(path).state_dict().items()}
        # sigmoid(x) = 0.5 + 0.5*tanh(x/2): заранее делим строки i,f,o на 2,
        # тогда все 4 гейта LSTM считаются одним вызовом tanh.
        s = np.full(256, 0.5, dtype=np.float32)
        s[128:192] = 1.0  # гейт g — обычный tanh
        self.W = np.hstack([sd["memory.weight_ih_l0"], sd["memory.weight_hh_l0"]]) * s[:, None]
        self.b = (sd["memory.bias_ih_l0"] + sd["memory.bias_hh_l0"]) * s
        self.W1, self.b1 = sd["actor.0.weight"], sd["actor.0.bias"]
        self.W2, self.b2 = sd["actor.2.weight"], sd["actor.2.bias"]
        self.xh = np.zeros(47 + 64, dtype=np.float32)  # [obs, h]
        self.c = np.zeros(64, dtype=np.float32)

    def __call__(self, obs):
        self.xh[:47] = obs
        t = np.tanh(self.W @ self.xh + self.b)
        self.c = (0.5 + 0.5 * t[64:128]) * self.c + (0.5 + 0.5 * t[:64]) * t[128:192]
        h = (0.5 + 0.5 * t[192:]) * np.tanh(self.c)
        self.xh[47:] = h
        x = self.W1 @ h + self.b1
        x = np.maximum(x, 0) + np.minimum(np.exp(np.minimum(x, 0)) - 1, 0)  # ELU
        return self.W2 @ x + self.b2


class RoomWalker:
    def __init__(self):
        with open(os.path.join(HERE, "assets", "g1.yaml")) as f:
            c = yaml.safe_load(f)
        # Политика работает на 50 Гц (0.02 с). Шаг физики 0.005 вместо 0.002 из
        # конфига: поведение то же, а считается в ~2.5 раза быстрее.
        self.dt = SIM_DT
        self.decim = round(c["simulation_dt"] * c["control_decimation"] / SIM_DT)
        self.kps = np.array(c["kps"], dtype=np.float32)
        self.kds = np.array(c["kds"], dtype=np.float32)
        self.default = np.array(c["default_angles"], dtype=np.float32)
        self.ang_vel_scale = c["ang_vel_scale"]
        self.dof_pos_scale = c["dof_pos_scale"]
        self.dof_vel_scale = c["dof_vel_scale"]
        self.action_scale = c["action_scale"]
        self.cmd_scale = np.array(c["cmd_scale"], dtype=np.float32)
        self.n_act = c["num_actions"]
        self.obs = np.zeros(c["num_obs"], dtype=np.float32)

        self.m = mujoco.MjModel.from_xml_path(os.path.join(HERE, "room_scene.xml"))
        self.d = mujoco.MjData(self.m)
        self.m.opt.timestep = self.dt
        self.m.opt.iterations = 10      # вместо 100 по умолчанию: быстрее, результат тот же
        self.m.opt.ls_iterations = 10
        self.policy = NumpyPolicy(os.path.join(HERE, "assets", "motion.pt"))

        self.action = np.zeros(self.n_act, dtype=np.float32)
        self.target_q = self.default.copy()
        self.cmd = np.zeros(3, dtype=np.float32)
        self.counter = 0

        self.mode = "pause"
        self.pause_start = 0.0
        self.done = False
        self.yaw0 = None
        self.target_yaw = 0.0
        self.turns = 0
        self.wall_mask = np.zeros(6, dtype=np.uint8)
        self.wall_mask[WALL_GROUP] = 1

    # расстояние до стены по направлению взгляда (луч из таза)
    def wall_distance(self):
        yaw = yaw_of(self.d.qpos[3:7])
        start = self.d.qpos[0:3].copy()
        direction = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        geomid = np.zeros(1, dtype=np.int32)
        dist = mujoco.mj_ray(self.m, self.d, start, direction, self.wall_mask, 1, -1, geomid)
        return dist if dist >= 0 else float("inf")

    def behavior(self):
        # Стоит на месте PAUSE секунд, затем поворачивается на 45°, и так по кругу.
        yaw = yaw_of(self.d.qpos[3:7])
        if self.yaw0 is None:
            self.yaw0 = yaw
            self.target_yaw = yaw
        if self.mode == "pause":
            # держим текущий курс, чтобы ошибка не накапливалась
            err = wrap(self.target_yaw - yaw)
            self.cmd[:] = [0.0, 0.0, float(np.clip(TURN_GAIN * err, -TURN_RATE_MAX, TURN_RATE_MAX))]
            if self.turns >= NUM_TURNS:
                if not self.done:
                    self.done = True
                    print(f"[t={self.d.time:6.1f}s] полный круг: {NUM_TURNS} x 45° = 360°, стою")
            elif self.d.time - self.pause_start > PAUSE:
                self.mode = "turn"
                self.turns += 1
                self.target_yaw = wrap(self.yaw0 + self.turns * TURN_STEP)  # от исходного курса
                print(f"[t={self.d.time:6.1f}s] поворот #{self.turns} на 45°")
        if self.mode == "turn":
            err = wrap(self.target_yaw - yaw)
            if abs(err) < math.radians(2):
                self.mode = "pause"
                self.pause_start = self.d.time
            else:
                self.cmd[:] = [0.0, 0.0, float(np.clip(TURN_GAIN * err, -TURN_RATE_MAX, TURN_RATE_MAX))]

    def policy_step(self):
        d = self.d
        qj = (d.qpos[7:] - self.default) * self.dof_pos_scale
        dqj = d.qvel[6:] * self.dof_vel_scale
        phase = (self.counter * self.dt) % 0.8 / 0.8
        n = self.n_act
        o = self.obs
        o[:3] = d.qvel[3:6] * self.ang_vel_scale
        o[3:6] = gravity_orientation(d.qpos[3:7])
        o[6:9] = self.cmd * self.cmd_scale
        o[9:9 + n] = qj
        o[9 + n:9 + 2 * n] = dqj
        o[9 + 2 * n:9 + 3 * n] = self.action
        o[9 + 3 * n:9 + 3 * n + 2] = [math.sin(2 * math.pi * phase), math.cos(2 * math.pi * phase)]
        self.action = self.policy(o)
        self.target_q = self.action * self.action_scale + self.default

    def step(self):
        d = self.d
        d.ctrl[:] = (self.target_q - d.qpos[7:]) * self.kps - d.qvel[6:] * self.kds
        mujoco.mj_step(self.m, d)
        self.counter += 1
        if self.counter % self.decim == 0:
            self.behavior()
            self.policy_step()

    def fallen(self):
        return self.d.qpos[2] < 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--duration", type=float, default=120.0, help="секунд симуляции")
    ap.add_argument("--speed", type=float, default=1.0,
                    help="ускорение воспроизведения относительно реального времени")
    args = ap.parse_args()

    w = RoomWalker()
    if args.headless:
        while w.d.time < args.duration and not w.fallen():
            w.step()
    else:
        # без теней и отражений окно рисуется в ~4 раза быстрее
        w.m.vis.quality.shadowsize = 0
        w.m.mat_reflectance[:] = 0
        frame = 1 / 30  # перерисовка ~30 кадров/с, остальное время — на физику
        # панели скрыты (показать: Tab / Shift+Tab в окне)
        with mujoco.viewer.launch_passive(w.m, w.d, show_left_ui=False, show_right_ui=False) as viewer:
            wall0, sim0 = time.perf_counter(), w.d.time
            last_sync = 0.0
            while viewer.is_running() and w.d.time < args.duration:
                # догоняем "ускоренные часы": sim_time = speed * wall_time
                target_sim = sim0 + args.speed * (time.perf_counter() - wall0)
                while w.d.time < target_sim and time.perf_counter() - last_sync < frame:
                    w.step()
                now = time.perf_counter()
                if now - last_sync >= frame:
                    viewer.sync()
                    last_sync = now
                else:
                    time.sleep(0.001)
            real = (w.d.time - sim0) / max(time.perf_counter() - wall0, 1e-9)
            print(f"Скорость воспроизведения: запрошено {args.speed:g}x, получилось {real:.1f}x")
    x, y, z = w.d.qpos[:3]
    print(f"Готово: t={w.d.time:.1f}s, поворотов={w.turns}, позиция=({x:+.2f}, {y:+.2f}), "
          f"высота таза={z:.2f} {'(УПАЛ)' if w.fallen() else ''}")


if __name__ == "__main__":
    main()
