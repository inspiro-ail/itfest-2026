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
from .sim_robot import SimRobot  # noqa: E402

# Расстановки стола (в системе старта; робот в центре зоны 4x4, стенки на ±2 м):
# организаторы позицию заранее не объявляют
SCENARIOS = [
    dict(table_pos=(1.3, 0.4), table_yaw=0.3, box_offset=(0.0, -0.12), box_yaw=0.15),
    dict(table_pos=(0.9, -1.2), table_yaw=1.2, box_offset=(0.25, 0.14), box_yaw=-0.3),
    dict(table_pos=(1.3, 0.0), table_yaw=0.0, box_offset=(-0.2, -0.13), box_yaw=0.0, table_h=0.72),
    dict(table_pos=(-1.2, 1.0), table_yaw=-0.5, box_offset=(0.1, -0.12), box_yaw=0.6, table_h=0.80,
         person_pos=(0.3, -1.1)),
    dict(table_pos=(-0.8, -1.3), table_yaw=math.pi / 2, box_offset=(0.0, 0.12), box_yaw=0.1,
         table_size=(1.2, 0.7), person_pos=(1.0, 0.6)),
]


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
    """Расстояние от точки (мир) до стенок зоны 4x4 (центр/поворот — shift)."""
    c, s = math.cos(shift[2]), math.sin(shift[2])
    dx, dy = p[0] - shift[0], p[1] - shift[1]
    u, v = c * dx + s * dy, -s * dx + c * dy
    return min(u + 2.0, 2.0 - u, v + 2.0, 2.0 - v)


def random_scene(seed, n_tables=4, shift=False, anywhere=False):
    """n столов в случайных местах зоны 4x4 вокруг старта (не ближе 1.6 м друг к другу
    и 1.1 м от старта, целиком внутри стенок); коробка — на случайном столе, у края,
    к которому можно подойти, не выходя за стенки. Член команды — внутри зоны
    рядом со стартом или сразу за стенкой.
    anywhere=True — коробка в любом месте столешницы (не обязательно у края)."""
    rng = np.random.default_rng(seed)
    if shift:   # робота поставили не в центр и не ровно: до ±0.3 м и ±8°
        zs = (float(rng.uniform(-0.3, 0.3)), float(rng.uniform(-0.3, 0.3)),
              float(rng.uniform(-math.radians(8), math.radians(8))))
    else:
        zs = (0.0, 0.0, 0.0)
    zc, zsn = math.cos(zs[2]), math.sin(zs[2])
    Z = lambda q: (zs[0] + zc * q[0] - zsn * q[1], zs[1] + zsn * q[0] + zc * q[1])   # зона -> мир
    for _ in range(2000):
        tables = []
        for _ in range(n_tables):
            for _ in range(500):
                pos = Z((float(rng.uniform(-1.45, 1.45)), float(rng.uniform(-1.45, 1.45))))
                if math.hypot(*pos) < 1.1:
                    continue
                if all(math.hypot(pos[0] - t["pos"][0], pos[1] - t["pos"][1]) > 1.6 for t in tables):
                    tables.append(dict(pos=pos, yaw=float(rng.uniform(-math.pi / 2, math.pi / 2)),
                                       size=(0.8, 0.5), h=float(rng.uniform(0.70, 0.80))))
                    break
        if len(tables) == n_tables:
            break
    L, W = 0.8, 0.5
    for _ in range(1000):
        k = int(rng.integers(len(tables)))
        t = tables[k]
        if anywhere:
            # любая точка столешницы (коробка целиком на столе)
            off = (float(rng.uniform(-(L / 2 - 0.13), L / 2 - 0.13)),
                   float(rng.uniform(-(W / 2 - 0.13), W / 2 - 0.13)))
            # ближайший край — оттуда подойдёт робот
            gaps = [(L / 2 - off[0], (1, 0)), (L / 2 + off[0], (-1, 0)),
                    (W / 2 - off[1], (0, 1)), (W / 2 + off[1], (0, -1))]
            nl = min(gaps)[1]
        else:
            side = int(rng.integers(4))                       # у какого края коробка
            along = float(rng.uniform(-0.2, 0.2))
            inset = 0.12 + float(rng.uniform(0.02, 0.06))     # центр коробки от края
            off, nl = [((L / 2 - inset, along * W), (1, 0)), ((-(L / 2 - inset), along * W), (-1, 0)),
                       ((along * L, W / 2 - inset), (0, 1)), ((along * L, -(W / 2 - inset)), (0, -1))][side]
        c, s_ = math.cos(t["yaw"]), math.sin(t["yaw"])
        box = np.array([t["pos"][0] + c * off[0] - s_ * off[1], t["pos"][1] + s_ * off[0] + c * off[1]])
        n = np.array([c * nl[0] - s_ * nl[1], s_ * nl[0] + c * nl[1]])
        # робот должен встать у этого края внутри стенок (с запасом)
        if _wall_dist(box + n * 0.38, zs) >= C.ZONE_MARGIN + 0.08:
            break
    if rng.uniform() < 0.7:
        # член команды внутри зоны, рядом со стартом, не у стола
        for _ in range(500):
            ang = float(rng.uniform(-math.pi, math.pi))
            dist = float(rng.uniform(0.9, 1.4))
            person = (dist * math.cos(ang), dist * math.sin(ang))
            if all(math.hypot(person[0] - q["pos"][0], person[1] - q["pos"][1]) > 0.95 for q in tables):
                break
    else:
        # член команды сразу за стенкой (робот не выходит — протягивает коробку через стенку)
        e = 2.0 + 0.30
        for _ in range(200):       # не прямо за столом (иначе к нему не подойти)
            wall = int(rng.integers(4))
            u = float(rng.uniform(-0.7, 0.7))
            person = Z([(e, u), (-e, u), (u, e), (u, -e)][wall])
            if all(math.hypot(person[0] - q["pos"][0], person[1] - q["pos"][1]) > 1.4 for q in tables):
                break
    return dict(tables=tables, box_table=k, box_offset=off, box_yaw=float(rng.uniform(-0.3, 0.3)),
                person_pos=person, person_yaw=math.atan2(-person[1], -person[0]), zone_shift=zs)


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
            if np.linalg.norm(self.r.box_pos()[:2] - self.person) > 0.55:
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
    box_at_handover = None
    robot_at_handover = np.full(3, np.nan)
    # ~1 с до старта: робот стоит, лидар уже видит площадку
    for _ in range(int(1.0 / C.CONTROL_DT)):
        m.tick()
        robot.tick()
    m.start()
    wall_ids = {robot.m.geom(n).id for n in ("wall_s", "wall_n", "wall_w", "wall_e")}
    min_wall = math.inf          # минимальное расстояние таза до стенки за прогон
    wall_touch = False           # касание стенки любой частью робота
    # геомы столов (тела table*), робот = всё, что не мир/столы/коробка/стенки/человек
    tb_bodies = {i for i in range(robot.m.nbody) if robot.m.body(i).name.startswith("table")}
    non_robot = tb_bodies | {0} | {i for i in range(robot.m.nbody)
                                   if robot.m.body(i).name in ("box", "person", "work_table", "zone")}
    table_hits = []              # (время, состояние, часть робота)

    def step():
        nonlocal box_at_handover, min_wall, wall_touch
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
                if robot.m.geom_bodyid[other] != 0 and robot.m.body(robot.m.geom_bodyid[other]).name != "box":
                    wall_touch = True
        # где коробка в момент, когда робот разжимает руки
        if m.state == "HANDOVER" and m.sub == 2 and box_at_handover is None:
            box_at_handover = robot.box_pos()
            robot_at_handover[:] = robot.true_pose()
        return not m.done and not robot.fallen()

    if headless:
        while step():
            pass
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
            t_end = time.perf_counter() + 3
            while v.is_running() and time.perf_counter() < t_end:
                robot.tick()
                v.sync()
                time.sleep(0.02)

    t_total = robot.now() - m.t_start
    ok = m.success and not robot.fallen()
    # успех: коробка в руках (не на полу) и робот вернулся к старту (не дальше 0.4 м)
    # успех: коробка в руках у робота (не на полу), робот у старта (в радиусе поиска
    # человека — член команды стоит за линией старта), коробка поднесена к человеку (< 0.55 м)
    person = robot.handover_taken.person
    held = (box_at_handover is not None and box_at_handover[2] > 0.5
            and np.linalg.norm(robot_at_handover[:2]) < C.PERSON_RADIUS
            and (person is None or np.linalg.norm(box_at_handover[:2] - person) < 0.55))
    inside = min_wall > 0.12 and not wall_touch and not table_hits
    held = held and inside
    pts = 10 if (ok and held) else sum(1 for k in ("автономная ходьба", "обнаружение коробки",
                                                    "захват коробки", "возврат в исходную позицию с коробкой")
                                       if k in m.stages)
    print(f"== сценарий {scn_idx if scn_idx >= 0 else 'случайный'}: {'УСПЕХ' if ok and held else 'НЕУДАЧА'} за {t_total:.1f} с, "
          f"баллы {pts}, этапы {list(m.stages)}"
          + (f", при передаче: робот {np.round(robot_at_handover[:2], 2)}, коробка {np.round(box_at_handover, 2)}"
             + (f", до человека {np.linalg.norm(box_at_handover[:2] - person):.2f} м" if person is not None else "")
             if box_at_handover is not None else "")
          + f", мин. до стенки {min_wall:.2f} м" + (" (КАСАНИЕ СТЕНКИ!)" if wall_touch else "")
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
    a = ap.parse_args()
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
