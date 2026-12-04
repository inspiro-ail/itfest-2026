"""Прогон миссии в симуляции.

    python -m g1_mission.run_sim                 # окно MuJoCo, сценарий 0
    python -m g1_mission.run_sim --scenario 3
    python -m g1_mission.run_sim --headless --all   # все сценарии без окна, сводка
"""
import argparse
import math
import time
import warnings

import mujoco as _mj
import numpy as np

warnings.filterwarnings("ignore")

from . import config as C  # noqa: E402
from .arm_ik import ArmKinematics  # noqa: E402
from .mission import Mission  # noqa: E402
from .perception import zone_wall_dist  # noqa: E402
from .sim_robot import WALL_NAMES, SimRobot  # noqa: E402

# Расстановки (система старта: робот в 0.5 м перед проёмом на его оси, смотрит по +x
# вглубь зоны 3x4; стенки x=-0.5..2.5, y=-3.5..+0.5; человек в проёме в (-0.55, 0)).
# Стол 70x70x78, коробка в любом месте столешницы.
_T = dict(table_size=C.TABLE_SIZE, table_h=C.TABLE_H, person_pos=(-0.55, 0.0), person_yaw=0.0)
SCENARIOS = [
    dict(_T, table_pos=(1.1, -1.5), table_yaw=0.0, box_offset=(-0.15, 0.10), box_yaw=0.2),
    dict(_T, table_pos=(1.9, -0.4), table_yaw=0.4, box_offset=(0.0, 0.0), box_yaw=-0.3),
    dict(_T, table_pos=(0.7, -2.9), table_yaw=0.0, box_offset=(0.20, -0.20), box_yaw=0.0),
    dict(_T, table_pos=(2.0, -3.0), table_yaw=0.8, box_offset=(-0.2, 0.15), box_yaw=0.5),
    dict(_T, table_pos=(0.5, -1.3), table_yaw=-0.3, box_offset=(0.1, -0.15), box_yaw=0.1),
]
PERSON_REACH = 0.55   # м, коробка ближе к человеку — он её берёт


C_HIT_N = 0.0   # порог силы контакта со столом, Н (0 — любое касание)


def _hit_summary(hits, t0):
    """{часть робота: (макс. сила, состояние, время первого касания)}"""
    out = {}
    for t, st, part in hits:
        name, f = part.rsplit(" ", 1)
        f = float(f.rstrip("Н"))
        if name not in out:
            out[name] = [f, st, t - t0]
        else:
            out[name][0] = max(out[name][0], f)
    return out


def _wall_dist(p, shift=(0.0, 0.0, 0.0)):
    """Расстояние от точки (мир) до стенок арены (с проёмом); shift — смещение/поворот зоны."""
    c, s_ = math.cos(shift[2]), math.sin(shift[2])
    dx, dy = p[0] - shift[0], p[1] - shift[1]
    z = (c * dx + s_ * dy, -s_ * dx + c * dy)
    return float(zone_wall_dist(np.array(z)))


def random_scene(seed, shift=False, **_):
    """Стол 70x70x78 в случайном месте зоны (целиком внутри, не вплотную к старту),
    коробка в случайном месте столешницы, человек в проёме (±5..10 см).
    shift — робота поставили неточно: до ±0.1 м вдоль проёма, ±0.05 м по глубине, ±5°."""
    rng = np.random.default_rng(seed)
    if shift:
        zs = (float(rng.uniform(-0.05, 0.05)), float(rng.uniform(-0.1, 0.1)),
              float(rng.uniform(-math.radians(5), math.radians(5))))
    else:
        zs = (0.0, 0.0, 0.0)
    zc, zsn = math.cos(zs[2]), math.sin(zs[2])
    Z = lambda q: (zs[0] + zc * q[0] - zsn * q[1], zs[1] + zsn * q[0] + zc * q[1])   # зона -> мир
    L, W = C.TABLE_SIZE
    half = math.hypot(L, W) / 2
    for _ in range(5000):
        yaw = float(rng.uniform(-math.pi / 4, math.pi / 4))
        pos = (float(rng.uniform(C.ZONE_X[0], C.ZONE_X[1])), float(rng.uniform(C.ZONE_Y[0], C.ZONE_Y[1])))
        c, s_ = math.cos(yaw), math.sin(yaw)
        corners = [(pos[0] + c * u - s_ * v, pos[1] + s_ * u + c * v)
                   for u in (-L / 2, L / 2) for v in (-W / 2, W / 2)]
        if min(float(zone_wall_dist(np.array(q))) for q in corners) < 0.05:
            continue
        if math.hypot(*pos) < 0.9 + half:
            continue
        break
    off = (float(rng.uniform(-(L / 2 - 0.13), L / 2 - 0.13)), float(rng.uniform(-(W / 2 - 0.13), W / 2 - 0.13)))
    person = Z((C.PERSON_HINT[0] + float(rng.uniform(-0.05, 0.05)), float(rng.uniform(-0.1, 0.1))))
    t = dict(pos=Z(pos), yaw=yaw + zs[2], size=C.TABLE_SIZE, h=C.TABLE_H)
    return dict(tables=[t], box_table=0, box_offset=off, box_yaw=float(rng.uniform(-0.4, 0.4)),
                person_pos=person, person_yaw=zs[2], zone_shift=zs)


class SimHandover:
    """Имитация члена команды: "берёт" коробку, если робот поднёс её к нему
    (центр коробки ближе 0.55 м к человеку) и держит так 0.8 с.
    На реальном роботе это определяется по смещению ладоней, когда человек тянет."""

    def __init__(self, robot):
        self.r = robot
        self.t0 = None
        pid = robot.m.body("person").id if "person" in [robot.m.body(i).name for i in range(robot.m.nbody)] else None
        self.person = None if pid is None else robot.d.xpos[pid][:2].copy()

    def __call__(self):
        if self.person is not None:
            if np.linalg.norm(self.r.box_pos()[:2] - self.person) > PERSON_REACH:
                self.t0 = None
                return False
        if self.t0 is None:
            self.t0 = self.r.now()
        return self.r.now() - self.t0 > 0.8


def run(scn_idx, headless, seed=0, speed=1.0, verbose=True, kin=None, scn=None):
    if scn is None:
        scn = SCENARIOS[scn_idx]
    if "tables" in scn:
        k = scn["box_table"]
        if any(scn.get("zone_shift", (0, 0, 0))):
            zs = scn["zone_shift"]
            print(f"зона смещена относительно робота: ({zs[0]:+.2f}, {zs[1]:+.2f}) м, {math.degrees(zs[2]):+.1f}°")
        print(f"столов: {len(scn['tables'])}, коробка на столе #{k + 1} "
              f"в ({scn['tables'][k]['pos'][0]:.2f}, {scn['tables'][k]['pos'][1]:.2f})")
    robot = SimRobot(scene_kwargs=scn, seed=seed)
    robot.handover_taken = SimHandover(robot)
    logs = []

    def log(msg):
        logs.append(msg)
        if verbose:
            print(msg)

    m = Mission(robot, log=log, kin=kin)
    next_vis = [0.0]
    if C.SENSOR == "camera":
        from .vision import CamToBase, CameraCloud
        m.sensor = CameraCloud(lambda: robot.camera_frame(640, 480),
                               CamToBase(ArmKinematics(wrist_dof=C.WRIST_DOF), robot.waist_state, robot.tilt),
                               robot.now, threaded=False, log=log)
    if C.VISION:
        from .vision import CamToBase, VisionLocator
        m.vision = VisionLocator(robot.camera_frame,
                                 CamToBase(ArmKinematics(wrist_dof=C.WRIST_DOF), robot.waist_state,
                                           robot.tilt, robot.pelvis_height),
                                 m.pose, log=log, threaded=False)

    def vision_tick():
        # камера + Gemini (в симуляции синхронно: время модели стоит, пока ждём ответ)
        if m.vision is not None and robot.now() >= next_vis[0] and not m.done:
            next_vis[0] = robot.now() + C.VISION_PERIOD
            m.vision.step(robot.now)
    box_at_handover = None
    robot_at_handover = np.full(3, np.nan)
    # ~1 с до старта: робот стоит, лидар уже видит площадку
    for _ in range(int(1.0 / C.CONTROL_DT)):
        vision_tick()
        m.tick()
        robot.tick()
    m.start()
    wall_ids = {robot.m.geom(n).id for n in WALL_NAMES}
    min_wall = math.inf          # минимальное расстояние таза до стенки за прогон
    wall_touch = False           # касание стенки любой частью робота
    # геомы столов (тела table*), робот = всё, что не мир/столы/коробка/стенки/человек
    tb_bodies = {i for i in range(robot.m.nbody) if robot.m.body(i).name.startswith("table")}
    non_robot = tb_bodies | {0} | {i for i in range(robot.m.nbody)
                                   if robot.m.body(i).name in ("box", "person", "work_table", "zone")}
    table_hits = []              # (время, состояние, часть робота)

    def step():
        nonlocal box_at_handover, min_wall, wall_touch
        vision_tick()
        m.tick()
        robot.tick()
        min_wall = min(min_wall, _wall_dist(robot.true_pose(), scn.get("zone_shift", (0, 0, 0))))
        for i in range(robot.d.ncon):
            g1, g2 = robot.d.contact[i].geom1, robot.d.contact[i].geom2
            b1, b2 = robot.m.geom_bodyid[g1], robot.m.geom_bodyid[g2]
            for bt, br in ((b1, b2), (b2, b1)):
                if bt in tb_bodies and br not in non_robot:
                    f6 = np.zeros(6)
                    _mj.mj_contactForce(robot.m, robot.d, i, f6)
                    if abs(f6[0]) < C_HIT_N:          # лёгкое касание кромки — не удар
                        continue
                    part = robot.m.body(br).name + f" {abs(f6[0]):.0f}Н"
                    if not table_hits or table_hits[-1][2] != part or robot.now() - table_hits[-1][0] > 0.5:
                        table_hits.append((robot.now(), m.state, part))
            if (g1 in wall_ids) != (g2 in wall_ids):
                other = g2 if g1 in wall_ids else g1
                bn = robot.m.body(robot.m.geom_bodyid[other]).name
                if robot.m.geom_bodyid[other] != 0 and bn != "box" and not wall_touch:
                    wall_touch = f"{bn} о {robot.m.geom(g1 if g1 in wall_ids else g2).name} ({m.state}, {robot.now() - m.t_start:.1f}с)"
        # где коробка в момент, когда робот разжимает руки
        if ((m.state == "HANDOVER" and m.sub == 2) or m.holding) and box_at_handover is None:
            box_at_handover = robot.box_pos()
            robot_at_handover[:] = robot.true_pose()
        return not m.done and not robot.fallen()

    if headless:
        while step():
            pass
        # робот держит коробку протянутой — проверяем, что она не выпадает
        for _ in range(int(3.0 / C.CONTROL_DT)):
            m.tick()
            robot.tick()
    else:
        import mujoco.viewer
        robot.m.vis.quality.shadowsize = 0
        with mujoco.viewer.launch_passive(robot.m, robot.d, show_left_ui=False, show_right_ui=False) as v:
            v.cam.lookat[:] = [0, 0, 0.5]
            v.cam.distance, v.cam.azimuth, v.cam.elevation = 6.5, -140, -45
            wall0, sim0 = time.perf_counter(), robot.now()
            running = True
            while v.is_running() and running:
                target = sim0 + speed * (time.perf_counter() - wall0)
                while robot.now() < target and running:
                    running = step()
                v.sync()
                time.sleep(0.005)
            # после финиша: если держит коробку — стоит с ней, пока окно открыто
            t_end = time.perf_counter() + 3
            wall1, sim1 = time.perf_counter(), robot.now()
            while v.is_running() and (m.holding or time.perf_counter() < t_end):
                while robot.now() < sim1 + speed * (time.perf_counter() - wall1):
                    m.tick()
                    robot.tick()
                v.sync()
                time.sleep(0.01)

    t_total = robot.now() - m.t_start
    ok = m.success and not robot.fallen()
    # успех: коробка в руках (не на полу) и робот вернулся к старту (не дальше 0.4 м)
    # успех: коробка в руках у робота (не на полу), робот у старта (в радиусе поиска
    # человека — член команды стоит за линией старта), коробка поднесена к человеку (< 0.55 м)
    person = robot.handover_taken.person
    held = (box_at_handover is not None and box_at_handover[2] > 0.5
            and np.linalg.norm(robot_at_handover[:2]) < C.PERSON_RADIUS
            and (person is None or np.linalg.norm(box_at_handover[:2] - person) < PERSON_REACH))
    inside = min_wall > 0.12 and not wall_touch and not table_hits
    held = held and inside
    if m.holding:
        b_end = robot.box_pos()
        print(f"   через 3 с после передачи: коробка на высоте {b_end[2]:.2f} м, "
              f"робот {np.round(robot.true_pose()[:2], 2)}")
        held = held and b_end[2] > 0.5
    if C.STOP_IN_FRONT:
        # режим "дойти и остановиться": центр коробки прямо перед тазом
        tp, b = robot.true_pose(), robot.box_pos()
        c, s_ = math.cos(tp[2]), math.sin(tp[2])
        rx = c * (b[0] - tp[0]) + s_ * (b[1] - tp[1])
        ry = -s_ * (b[0] - tp[0]) + c * (b[1] - tp[1])
        goal_x = C.GRASP_BOX_X + (m.plan["excess"] if m.plan else 0.0)
        print(f"   перед коробкой: центр коробки {rx:.2f} м впереди, {ry:+.2f} м вбок "
              f"(цель {goal_x:.2f}, 0)")
        held = (abs(rx - goal_x) < 0.06 and abs(ry) < 0.06 and min_wall > 0.12
                and not wall_touch and not table_hits)
    pts = 10 if (ok and held) else sum(1 for k in ("автономная ходьба", "обнаружение коробки",
                                                    "захват коробки", "возврат в исходную позицию с коробкой")
                                       if k in m.stages)
    print(f"== сценарий {scn_idx if scn_idx >= 0 else 'случайный'}: {'УСПЕХ' if ok and held else 'НЕУДАЧА'} за {t_total:.1f} с, "
          f"баллы {pts}, этапы {list(m.stages)}"
          + (f", при передаче: робот {np.round(robot_at_handover[:2], 2)}, коробка {np.round(box_at_handover, 2)}"
             + (f", до человека {np.linalg.norm(box_at_handover[:2] - person):.2f} м" if person is not None else "")
             if box_at_handover is not None else "")
          + f", мин. до стенки {min_wall:.2f} м" + (f" (КАСАНИЕ СТЕНКИ: {wall_touch})" if wall_touch else "")
          + (" (УДАР О СТОЛ: " + ", ".join(f"{k} до {v[0]:.0f}Н ({v[1]}, {v[2]:.1f}с)" for k, v in _hit_summary(table_hits, m.t_start).items()) + ")"
             if table_hits else "")
          + (" (РОБОТ УПАЛ)" if robot.fallen() else ""))
    return ok and held, t_total, pts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", type=int, default=0)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--random", type=int, default=None, metavar="SEED",
                    help="4 стола в случайных местах, коробка на случайном (SEED — номер расстановки)")
    ap.add_argument("--shift", action="store_true",
                    help="робот стоит не в центре зоны и не параллельно стенкам (до ±0.3 м, ±8°)")
    ap.add_argument("--one", type=int, default=None, metavar="SEED",
                    help="один стол, коробка в любом месте столешницы, затем поиск человека")
    ap.add_argument("--one-all", type=int, default=0, metavar="N",
                    help="прогнать N расстановок --one без окна, сводка")
    ap.add_argument("--random-all", type=int, default=0, metavar="N",
                    help="прогнать N случайных расстановок без окна, сводка")
    ap.add_argument("--vision", action="store_true", help="камера + Gemini (нужен ключ)")
    ap.add_argument("--lidar", action="store_true", help="восприятие по лидару (по умолчанию — камера глубины)")
    ap.add_argument("--grasp-only", action="store_true",
                    help="подойти с опущенными руками, взять коробку, приподнять, поставить обратно")
    ap.add_argument("--goto-only", action="store_true", help="дойти до коробки и остановиться перед ней")
    a = ap.parse_args()
    C.VISION = a.vision
    C.SENSOR = "lidar" if a.lidar else "camera"
    C.STOP_IN_FRONT = a.goto_only
    C.GRASP_ONLY = a.grasp_only
    kin = ArmKinematics(wrist_dof=C.WRIST_DOF)
    one = lambda sd: random_scene(sd, n_tables=1, shift=a.shift, anywhere=True)
    if a.one_all:
        res = []
        for sd in range(a.one_all):
            print(f"--- один стол, расстановка {sd} ---")
            res.append(run(-1, True, sd, verbose=not a.quiet, kin=kin, scn=one(sd)))
        print(f"ИТОГО: успехов {sum(r[0] for r in res)}/{len(res)}, баллы {sum(r[2] for r in res)}, "
              f"время {sum(r[1] for r in res):.1f} с")
    elif a.one is not None:
        run(-1, a.headless, a.one, a.speed, kin=kin, scn=one(a.one))
    elif a.random_all:
        res = []
        for sd in range(a.random_all):
            print(f"--- случайная расстановка {sd} ---")
            res.append(run(-1, True, sd, verbose=not a.quiet, kin=kin, scn=random_scene(sd, shift=a.shift)))
        print(f"ИТОГО: успехов {sum(r[0] for r in res)}/{len(res)}, баллы {sum(r[2] for r in res)}, "
              f"время {sum(r[1] for r in res):.1f} с")
    elif a.random is not None:
        run(-1, a.headless, a.random, a.speed, kin=kin, scn=random_scene(a.random, shift=a.shift))
    elif a.all:
        res = [run(i, True, a.seed, verbose=not a.quiet, kin=kin) for i in range(len(SCENARIOS))]
        print(f"ИТОГО: успехов {sum(r[0] for r in res)}/{len(res)}, баллы {sum(r[2] for r in res)}, "
              f"время {sum(r[1] for r in res):.1f} с")
    else:
        run(a.scenario, a.headless, a.seed, a.speed, kin=kin)


if __name__ == "__main__":
    main()
