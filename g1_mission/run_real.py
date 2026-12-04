"""Запуск миссии на реальном Unitree G1.

    python -m g1_mission.run_real --iface 192.168.123.222            # зачётные заезды
    python -m g1_mission.run_real --iface 192.168.123.222 --dry-run  # только восприятие, робот не двигается
    python -m g1_mission.run_real --cam-test                         # камера + OpenCV + Gemini, без робота
    python -m g1_mission.run_real --iface 192.168.123.222 --vision --goto-only   # найти коробку и встать перед ней

Перед запуском:
  1. Робот НА СТРАХОВОЧНОМ КРАНЕ (иначе штраф -100 баллов).
  2. Робот стоит в режиме ходьбы штатного контроллера (с пульта), руки свободны.
  3. Ноутбук в сети 192.168.123.x (или запуск прямо на бортовом компьютере робота).
  4. Робот стоит в центре зоны (внутри низких стенок); ровно выставлять не обязательно —
     зона выравнивается по стенкам, найденным лидаром.

Ctrl+C в любой момент — остановка ходьбы и плавный возврат рук штатному контроллеру.
Пульт Unitree (L1+A и др.) работает независимо от этой программы.
"""
import argparse
import math
import os
import sys
import threading
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")

# SDK лежит в репозитории (unitree_sdk2_python/) и не установлен в системный python
_SDK = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "unitree_sdk2_python")
if os.path.isdir(_SDK) and _SDK not in sys.path:
    sys.path.insert(0, _SDK)

from . import config as C  # noqa: E402
from .arm_ik import ArmKinematics  # noqa: E402
from .mission import Mission  # noqa: E402
from .perception import detect  # noqa: E402

LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")


class Logger:
    def __init__(self):
        os.makedirs(LOG_DIR, exist_ok=True)
        self.f = open(os.path.join(LOG_DIR, time.strftime("run_%Y%m%d_%H%M%S.log")), "a", encoding="utf-8")

    def __call__(self, msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        self.f.write(line + "\n")
        self.f.flush()


def cam_test(url, log, start_evt, quit_evt):
    """Без движения и без подключения к моторам: по ENTER — снимок с камеры робота,
    OpenCV и Gemini, координаты коробки относительно робота (стоящего прямо)."""
    from .vision import CamToBase, fetch_frame, gemini_boxes, locate, opencv_box, save_annotated
    c2b = CamToBase(ArmKinematics(wrist_dof=C.WRIST_DOF), rpy=C.REAL_CAM_RPY)
    i = 0
    while not quit_evt.is_set():
        log("ENTER — снимок, q — выход")
        start_evt.clear()
        while not start_evt.is_set() and not quit_evt.is_set():
            time.sleep(0.05)
        if quit_evt.is_set():
            return
        i += 1
        try:
            f = fetch_frame(url)
        except Exception as e:
            log(f"нет кадра с {url or C.CAM_URL}: {e} (запущен cam_server.py на роботе?)")
            continue
        cv = opencv_box(f, c2b)
        log("OpenCV: " + (f"коробка впереди {cv[0][0]:.2f} м, влево {cv[0][1]:+.2f} м" if cv else "коробки нет"))
        t0 = time.time()
        try:
            bx = gemini_boxes(f.jpg)
            g = locate(f, bx, c2b)
            log(f"Gemini ({time.time() - t0:.1f} с): рамки {bx}; " +
                (f"коробка впереди {g[0][0]:.2f} м, влево {g[0][1]:+.2f} м, высота {g[0][2]:.2f} м ({g[2]})"
                 if g else "коробки нет"))
        except Exception as e:
            g = None
            log(f"Gemini: {str(e).splitlines()[0][:200]}")
        path = os.path.join(LOG_DIR, f"camtest_{i:02d}.jpg")
        res = cv or g
        save_annotated(f, res[1] if res else None, "opencv" if cv else ("gemini" if g else "no box"), path)
        log(f"снимок: {path} — сверьте расстояние рулеткой (от центра робота до центра коробки)")


def save_snapshot(points, det, pose, path):
    """Вид сверху на облако точек с найденными столом/коробкой (для проверки на площадке)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 8))
    if points is not None and len(points):
        P = points[(points[:, 2] > 0.3) & (points[:, 2] < 1.6)]
        sc = ax.scatter(P[:, 0], P[:, 1], c=P[:, 2], s=1, cmap="viridis", vmin=0.3, vmax=1.4)
        fig.colorbar(sc, ax=ax, label="высота, м")
    from .perception import from_zone, zone_polygon
    zc = from_zone(zone_polygon())
    ax.plot(zc[:, 0], zc[:, 1], "-", color="orange", lw=2,
            label=f"стенки зоны (поворот {np.degrees(C.ZONE_YAW):+.1f}°, проём — разрыв)")
    if C.PERSON_HINT is not None:
        ax.plot(*C.PERSON_HINT, "mx", ms=12, mew=3, label="где ждём человека")
    ax.arrow(pose[0], pose[1], 0.4 * math.cos(pose[2]), 0.4 * math.sin(pose[2]), width=0.03, color="red")
    if det is not None:
        c = det.table.corners()
        ax.plot(*np.vstack([c, c[:1]]).T, "b-", lw=2, label=f"стол z={det.table_z:.2f}")
        ax.plot(det.box[0], det.box[1], "rs", ms=12, label=f"коробка ({det.box[0]:.2f},{det.box[1]:.2f})")
    ax.set_aspect("equal")
    ax.grid(True)
    ax.legend(loc="upper right")
    ax.set_title("Вид сверху (система старта: x — вперёд, y — влево)")
    fig.savefig(path, dpi=90)
    plt.close(fig)


def arms_test(robot, kin, log, box_z, start_evt, quit_evt):
    """Пошаговая проверка рук без ходьбы. Коробку держит человек перед роботом
    (центр ~0.36 м перед тазом, на высоте box_z от пола)."""
    m = Mission(robot, log=log, kin=kin)
    for _ in range(int(2.0 / C.CONTROL_DT)):   # дать лидару откалибровать высоту таза
        m.tick()
        robot.tick()
    ph = robot.pelvis_height()
    g = m.grasp_targets(np.array([C.GRASP_BOX_X, 0.0, box_z]), C.BOX_SIZE[0], ph)
    m.grasp = g
    log(f"высота таза {ph:.2f} м; ошибки IK, см: { {k: round(v[1] * 100, 1) for k, v in g.items()} }")
    for name in ("ready", "open", "squeeze", "lift", "carry", "offer", "release", None):
        log(f"ENTER — фаза '{name or 'руки вниз и отдать контроллеру'}' (q — выход)")
        start_evt.clear()
        while not start_evt.is_set() and not quit_evt.is_set():
            m.tick()
            robot.tick()
        if quit_evt.is_set():
            return
        if name is None:
            from .arm_ik import ARMS_HOME
            m.arms(ARMS_HOME, 1.5)
            for _ in range(int(1.6 / C.CONTROL_DT)):
                m.tick()
                robot.tick()
            m.arms(None)
        else:
            m.arms(g[name][0], 1.5)
            for _ in range(int(1.8 / C.CONTROL_DT)):
                m.tick()
                robot.tick()
            pl, pr = m.palms_measured()
            log(f"  {name}: ладони L={np.round(pl, 3)} R={np.round(pr, 3)}, "
                f"сжатие {m.hand_closure(C.BOX_SIZE[0]):.2f} (0 — упор в коробку, 1 — пусто)")
    for _ in range(int(1.5 / C.CONTROL_DT)):
        robot.tick()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iface", default="enp1s0", help="IP адаптера в сети робота (192.168.123.222) или имя интерфейса")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--dry-run", action="store_true", help="не двигаться: проверка лидара и поиска коробки")
    ap.add_argument("--arms-test", action="store_true",
                    help="робот стоит; руки по ENTER проходят фазы захвата (коробку держит человек)")
    ap.add_argument("--box-z", type=float, default=0.86, help="для --arms-test: высота центра коробки, м")
    ap.add_argument("--vision", action="store_true", help="камера робота + OpenCV + Gemini для поиска коробки")
    ap.add_argument("--camera-only", action="store_true",
                    help="без лидара: облако точек из глубины камеры (включает --vision)")
    ap.add_argument("--reloc", action="store_true", help="поправлять позу совмещением лидара с картой старта (ICP)")
    ap.add_argument("--grasp-only", action="store_true",
                    help="подойти с опущенными руками, взять коробку, приподнять, поставить обратно (без переноски)")
    ap.add_argument("--goto-only", action="store_true", help="дойти до коробки и встать ровно перед ней, без захвата")
    ap.add_argument("--cam-test", action="store_true", help="проверка камеры без движения (робот не нужен)")
    ap.add_argument("--cam-url", default=None, help=f"адрес cam_server.py (по умолчанию {C.CAM_URL})")
    a = ap.parse_args()
    log = Logger()
    C.VISION = a.vision or a.camera_only
    C.SENSOR = "camera" if a.camera_only else "lidar"
    C.RELOCALIZE = a.reloc
    C.STOP_IN_FRONT = a.goto_only
    C.GRASP_ONLY = a.grasp_only
    if a.cam_url:
        C.CAM_URL = a.cam_url

    if a.cam_test:
        start_evt, quit_evt = threading.Event(), threading.Event()

        def kb():
            while not quit_evt.is_set():
                s_ = sys.stdin.readline()
                if not s_ or s_.strip().lower() in ("q", "quit", "exit"):
                    quit_evt.set()
                else:
                    start_evt.set()
        threading.Thread(target=kb, daemon=True).start()
        cam_test(a.cam_url, log, start_evt, quit_evt)
        return

    print("=" * 70)
    print("  PHYSICAL AI CHAMPIONSHIP — Unitree G1, автономная миссия")
    print("  !!! Робот должен быть ПРИСТЁГНУТ К СТРАХОВОЧНОМУ КРАНУ (штраф -100) !!!")
    print("=" * 70)
    if not a.dry_run:
        ans = input("Робот пристёгнут к крану? Введите 'да' (или 'yes'): ").strip().lower()
        if ans not in ("да", "yes", "y", "д"):
            print("Отмена.")
            return

    from .real_robot import RealRobot
    kin = ArmKinematics(wrist_dof=C.WRIST_DOF)
    robot = RealRobot(a.iface, kin=kin, log=log)
    info = robot.wait_ready()
    log(f"датчики: {info}")
    if not info["lowstate"]:
        log("НЕТ rt/lowstate — проверьте сеть/интерфейс. Выход.")
        return
    if not info["lidar"] and C.SENSOR != "camera":
        log(f"НЕТ облака {C.LIDAR_TOPIC} — без лидара коробку не найти. Выход.")
        return
    if not info["odom"]:
        log("нет одометрии rt/odommodestate — будет счисление пути по командам (менее точно)")
    if a.dry_run:
        robot.move = lambda *args: None
        robot.set_arms = lambda *args, **kw: None
    cur = {"m": None}
    vision = None
    if C.VISION:
        from .vision import CamToBase, VisionLocator, fetch_frame
        vision = VisionLocator(lambda: fetch_frame(C.CAM_URL, timeout=2.0),
                               CamToBase(ArmKinematics(wrist_dof=C.WRIST_DOF), robot.waist_state,
                                         robot.tilt, robot.pelvis_height, rpy=C.REAL_CAM_RPY),
                               lambda: cur["m"].pose() if cur["m"] is not None else robot.odom(),
                               log=log, threaded=True)
        log(f"камера: {C.CAM_URL}, OpenCV {'вкл' if C.VISION_OPENCV else 'выкл'}, Gemini {C.GEMINI_MODEL} "
            f"раз в {C.GEMINI_PERIOD:.0f} с")
    cam_cloud = None
    if C.SENSOR == "camera":
        from .vision import CamToBase, CameraCloud, fetch_frame
        cam_cloud = CameraCloud(lambda: fetch_frame(C.CAM_URL, timeout=2.0),
                                CamToBase(ArmKinematics(wrist_dof=C.WRIST_DOF), robot.waist_state,
                                          robot.tilt, robot.pelvis_height, rpy=C.REAL_CAM_RPY),
                                robot.now, threaded=True, log=log)
        log("режим: БЕЗ ЛИДАРА — стол и коробка по глубине камеры")
    if C.STOP_IN_FRONT:
        log("режим: дойти до коробки и встать перед ней (без захвата)")

    start_evt = threading.Event()
    quit_evt = threading.Event()

    def keyboard():
        while not quit_evt.is_set():
            s = sys.stdin.readline()
            if not s:
                return
            if s.strip().lower() in ("q", "quit", "exit"):
                quit_evt.set()
            else:
                start_evt.set()

    threading.Thread(target=keyboard, daemon=True).start()

    if a.arms_test:
        try:
            arms_test(robot, kin, log, a.box_z, start_evt, quit_evt)
        except KeyboardInterrupt:
            log("Ctrl+C — АВАРИЙНАЯ ОСТАНОВКА")
        finally:
            quit_evt.set()
            robot.shutdown()
        return

    try:
        for run in range(1, a.runs + 1):
            m = Mission(robot, log=log, kin=kin)
            m.vision = vision
            m.sensor = cam_cloud
            cur["m"] = m
            log(f"===== ЗАЕЗД {run}/{a.runs}: робот в исходной позиции? ENTER — СТАРТ, q — выход =====")
            start_evt.clear()
            last_print = 0.0
            snap_i = 0
            while not start_evt.is_set() and not quit_evt.is_set():
                m.tick()
                robot.tick()
                if robot.now() - last_print > 1.0:
                    last_print = robot.now()
                    d = m.det
                    st = (f"коробка ({d.box[0]:+.2f},{d.box[1]:+.2f}, z={d.box[2]:.2f}), стол z={d.table_z:.2f}, "
                          f"видна {m.det_count} раз" if d is not None else "стол с коробкой НЕ найден")
                    log(f"[ожидание] {('камера ' + ('откалибрована' if cam_cloud.calibrated else 'калибруется')) if cam_cloud else ('лидар ' + ('откалиброван' if robot.calibrated else 'калибруется'))}; {st}")
                    if a.dry_run and robot.calibrated:
                        snap_i += 1
                        if snap_i % 3 == 1:
                            m.fit_zone()       # проверка: видны ли стенки зоны (пишет в лог)
                            path = os.path.join(LOG_DIR, f"snapshot_{time.strftime('%H%M%S')}.png")
                            save_snapshot(m.buf.points(), d, m.pose(), path)
                            log(f"снимок облака: {path}")
            if quit_evt.is_set():
                break
            if a.dry_run:
                log("dry-run: старт пропущен")
                continue
            m.start()
            while not m.done:
                m.tick()
                robot.tick()
            log(f"ЗАЕЗД {run}: {'УСПЕХ' if m.success else 'НЕ ЗАВЕРШЁН'}; этапы: {m.stages}")
            if m.holding:
                # протянул коробку и держит — руки не разжимаем, стоим на месте,
                # пока оператор не решит (ENTER — разжать руки, q — выход)
                log("ДЕРЖУ КОРОБКУ. ENTER — разжать руки, q — выход (руки плавно опустятся — заберите коробку заранее)")
                start_evt.clear()
                while not start_evt.is_set() and not quit_evt.is_set():
                    m.tick()
                    robot.tick()
                if quit_evt.is_set():
                    break
                m.arms(m.arm_goal("release"), 0.6)
                for _ in range(int(1.0 / C.CONTROL_DT)):
                    m.tick()
                    robot.tick()
            robot.move(0, 0, 0)
            robot.set_arms(None)
            for _ in range(int(1.5 / C.CONTROL_DT)):
                robot.tick()
    except KeyboardInterrupt:
        log("Ctrl+C — АВАРИЙНАЯ ОСТАНОВКА")
    finally:
        quit_evt.set()
        robot.shutdown()
        log("остановлено")


if __name__ == "__main__":
    main()
