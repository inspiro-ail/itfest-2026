"""Запуск на реальном G1 (только камера, без лидара и без симуляции).

    python run.py --cam-test                              # робот не нужен: камера + OpenCV, окно
    python run.py --iface 192.168.123.222 --dry-run       # робот подключён, не двигается: видит ли коробку
    python run.py --iface 192.168.123.222 --arms-test     # робот стоит, руки по шагам (коробку держит человек)
    python run.py --iface 192.168.123.222                 # миссия: найти, взять, вернуться, отдать
    python run.py --sim [--scenario N | --seed N] [--speed X]   # то же в симуляции MuJoCo (см. sim.py)

Миссия полностью автономна: старт через --start-delay секунд после запуска, коробка отдаётся,
когда человек потянет её на себя. Один запуск — один заезд. Перед запуском: робот на
страховочном кране, в режиме ходьбы (с пульта), на роботе запущен cam_server.py.
Ctrl+C — стоп ходьбы и плавный возврат рук штатному контроллеру.
"""
import argparse
import math
import os
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import config as C  # noqa: E402
from arms import ARMS_HOME, Kinematics  # noqa: E402
from camera import FrameGrabber, Geometry, Viewer, detect_box, fetch_frame  # noqa: E402

LOG_DIR = os.path.join(HERE, "logs")


class Logger:
    def __init__(self):
        os.makedirs(LOG_DIR, exist_ok=True)
        self.f = open(os.path.join(LOG_DIR, time.strftime("run_%Y%m%d_%H%M%S.log")), "a", encoding="utf-8")

    def __call__(self, msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        self.f.write(line + "\n")
        self.f.flush()


class Keys:
    """ENTER / q из терминала в фоне."""

    def __init__(self):
        self.enter, self.quit = threading.Event(), threading.Event()
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while not self.quit.is_set():
            s = sys.stdin.readline()
            if not s or s.strip().lower() in ("q", "quit", "exit"):
                self.quit.set()
            else:
                self.enter.set()

    def wait(self, log, msg, idle=lambda: time.sleep(0.05)):
        log(msg + "  [ENTER — дальше, q — выход]")
        self.enter.clear()
        while not self.enter.is_set() and not self.quit.is_set():
            idle()
        return not self.quit.is_set()


def check_camera(log, url):
    times, err = [], None
    for _ in range(5):
        t0 = time.monotonic()
        try:
            f = fetch_frame(url)
            times.append(time.monotonic() - t0)
        except Exception as e:
            err = e
            time.sleep(0.3)
    if not times:
        log(f"НЕТ кадров с камеры {url}: {err}")
        log("  на роботе: ssh unitree@192.168.123.164; python3 cam_server.py — должно быть 'камера готова'")
        return None
    ms = 1000 * float(np.median(times))
    log(f"камера: кадр {f.w}x{f.h} за {ms:.0f} мс" + ("" if ms < 150 else " — МЕДЛЕННО (сеть? старый cam_server?)"))
    return f


def calibrate(geo, grabber, tilt_fn, log):
    if not C.CAM_AUTOCAL:
        return
    frames, t_end = [], time.monotonic() + 3.0
    while len(frames) < 5 and time.monotonic() < t_end:
        f = grabber.latest()
        if f is not None and (not frames or f.t != frames[-1].t):
            frames.append(f)
        time.sleep(0.1)
    if frames:
        geo.calibrate(frames, tilt_fn(), log)


def describe(box, edge):
    if box is None:
        return "коробки нет" + (f"; край стола {edge:.2f} м" if edge == edge else "")
    return (f"коробка: впереди {box.xyz[0]:.2f} м, влево {box.xyz[1]:+.2f} м, центр на высоте {box.xyz[2]:.2f} м, "
            f"поворот {math.degrees(box.yaw):+.0f}°{'' if box.yaw_ok else ' (?)'}, точек {box.n}"
            + (f"; край стола {edge:.2f} м" if edge == edge else ""))


def cam_test(a, log):
    """Без робота: камера + OpenCV. Наклон таза считается нулевым (робот стоит ровно)."""
    if check_camera(log, a.cam_url) is None:
        return
    kin = Kinematics()
    geo = Geometry(kin)
    viewer = None if a.no_view else Viewer(log)
    grabber = FrameGrabber(a.cam_url, log, on_frame=viewer.live if viewer else None)
    calibrate(geo, grabber, lambda: (0.0, 0.0), log)
    keys = Keys()
    log("показываю обнаружение раз в секунду; сверьте расстояние рулеткой (от таза до центра коробки). q — выход")
    last, t_print = 0.0, 0.0
    try:
        while not keys.quit.is_set():
            f = grabber.latest()
            if f is None or f.t == last:
                time.sleep(0.02)
                continue
            last = f.t
            box, mask, edge = detect_box(f, geo, (0.0, 0.0))
            if viewer is not None:
                viewer.set_overlay(box, describe(box, edge))
            if time.monotonic() - t_print > 1.0:
                t_print = time.monotonic()
                log(describe(box, edge))
    except KeyboardInterrupt:
        pass
    finally:
        grabber.running = False
        if viewer is not None:
            viewer.close()


def arms_test(robot, kin, geo, keys, log):
    """Робот стоит; коробку держит человек перед роботом на высоте стола."""
    box = np.array([C.STAND_X, 0.0, C.TABLE_H + C.BOX_SIZE[2] / 2])
    g = kin.grasp_poses(box, geo.pelvis_h)
    log(f"коробка (условно) {np.round(box, 2)}, таз {geo.pelvis_h:.2f} м; ошибки IK, см: "
        f"{ {k: round(v[1] * 100, 1) for k, v in g.items()} }")
    for name in ("ready", "open", "squeeze", "lift", "carry", "release"):
        if not keys.wait(log, f"фаза '{name}'"):
            return
        robot.arms_to(g[name][0], 1.5)
        time.sleep(1.7)
        pl, pr = kin.palms(robot.arm_state())
        log(f"  {name}: ладони L={np.round(pl, 3)} R={np.round(pr, 3)}, расстояние {pl[1] - pr[1]:.3f} м")
    if keys.wait(log, "руки вниз"):
        robot.arms_to(ARMS_HOME, 1.5)
        time.sleep(1.7)
    robot.arms_release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iface", default=None, help="IP адаптера в сети робота (192.168.123.222) или имя интерфейса")
    ap.add_argument("--cam-url", default=C.CAM_URL)
    ap.add_argument("--start-delay", type=float, default=C.START_DELAY, help="с до автостарта")
    ap.add_argument("--cam-test", action="store_true", help="камера + OpenCV без робота")
    ap.add_argument("--dry-run", action="store_true", help="робот подключён, но не двигается")
    ap.add_argument("--arms-test", action="store_true", help="руки по шагам, без ходьбы")
    ap.add_argument("--no-view", action="store_true", help="без окна с камерой")
    ap.add_argument("--sim", action="store_true", help="симуляция MuJoCo вместо робота и камеры")
    ap.add_argument("--arms", choices=["t", "front"], default=None,
                    help="как руки идут к коробке: t — в стороны буквой Т, front — вперёд над краем стола "
                         "(по умолчанию ARMS_STYLE из config.py)")
    ap.add_argument("--scenario", type=int, default=0, help="--sim: расстановка из g1_mission (0..)")
    ap.add_argument("--seed", type=int, default=None, help="--sim: случайная расстановка с этим номером")
    ap.add_argument("--speed", type=float, default=1.0, help="--sim: скорость (1 — реальное время, 0 — макс.)")
    ap.add_argument("--table", type=float, nargs="+", default=None, metavar="X Y [YAW]",
                    help="--sim: стол в (X вперёд, Y влево) м от старта, поворот YAW град")
    ap.add_argument("--box", type=float, nargs=2, default=None, metavar="DX DY",
                    help="--sim: коробка смещена от центра стола (по умолчанию -0.15 0 — ближе к роботу)")
    a = ap.parse_args()
    C.CAM_URL = a.cam_url
    if a.arms is not None:
        C.ARMS_STYLE = "T" if a.arms == "t" else "front"
    log = Logger()
    log(f"руки к коробке: {'буквой Т, сверху по бокам' if C.ARMS_STYLE != 'front' else 'вперёд, над краем стола'}")

    if a.sim:
        import sim
        if a.start_delay == C.START_DELAY:
            a.start_delay = 2.0                         # в симуляции ждать незачем
        sim.run(a, log, calibrate, describe)
        return

    if a.cam_test:
        cam_test(a, log)
        return

    print("=" * 70)
    print("  G1: найти коробку камерой, взять, вернуться на старт")
    print("  !!! Робот ПРИСТЁГНУТ К СТРАХОВОЧНОМУ КРАНУ, в режиме ходьбы !!!")
    print("=" * 70)
    if check_camera(log, a.cam_url) is None:
        log("без камеры не работаем. Выход.")
        return

    from robot import Robot
    from mission import Mission
    robot = Robot(a.iface, log=log)
    info = robot.wait_ready()
    log(f"робот: {info}")
    if not info["lowstate"]:
        log("НЕТ rt/lowstate — проверьте кабель, IP адаптера (--iface 192.168.123.222). Выход.")
        robot.shutdown()
        return
    if not info["odom"]:
        log("ВНИМАНИЕ: нет одометрии rt/odommodestate — возврат на старт будет по счислению пути (неточно)")
    if a.dry_run:
        robot.move = lambda *args, **kw: None
        robot.arms_to = lambda *args, **kw: None

    if not a.dry_run and not a.arms_test:
        log("!!! АВТОНОМНЫЙ РЕЖИМ: робот на страховочном кране? Ctrl+C — отмена/остановка в любой момент !!!")
    kin = Kinematics()
    geo = Geometry(kin, robot.tilt)
    viewer = None if a.no_view else Viewer(log)      # видео с камеры всё время, в любом режиме
    grabber = FrameGrabber(a.cam_url, log, on_frame=viewer.live if viewer else None)
    calibrate(geo, grabber, robot.tilt, log)
    try:
        if a.arms_test:
            arms_test(robot, kin, geo, Keys(), log)
            return
        m = Mission(robot, grabber, geo, kin, log=log, viewer=viewer)
        # автономно: обратный отсчёт (камера уже ищет коробку), затем старт без ENTER
        t_end, t_print = time.monotonic() + (1e9 if a.dry_run else a.start_delay), 0.0
        while time.monotonic() < t_end:
            m.tick()
            if time.monotonic() - t_print > 1.0:
                t_print = time.monotonic()
                b = m.last_box
                left = t_end - time.monotonic()
                log(("[dry-run] " if a.dry_run else f"СТАРТ через {left:.0f} с (Ctrl+C — отмена). ")
                    + (describe(b, m.edge_x) if b is not None and m.seen_streak else "коробки в кадре нет"))
            time.sleep(1.0 / C.LOOP_HZ)
        m.start()
        while not m.done:
            t0 = time.monotonic()
            m.tick()
            time.sleep(max(0.0, 1.0 / C.LOOP_HZ - (time.monotonic() - t0)))
        robot.stop()
        log(f"ИТОГ: {'УСПЕХ — коробка передана' if m.success else 'НЕ ЗАВЕРШЕНО'} за {m.elapsed():.0f} с")
        if not m.success and m.holding:
            log("коробка в руках — держу её; заберите и нажмите Ctrl+C (руки плавно опустятся)")
            while True:
                time.sleep(0.5)
        if m.grasp is not None and not m.holding:
            robot.arms_to(ARMS_HOME, 1.5)
            time.sleep(1.6)
            robot.arms_release()
    except KeyboardInterrupt:
        log("Ctrl+C — АВАРИЙНАЯ ОСТАНОВКА")
    finally:
        robot.shutdown()
        grabber.running = False
        if viewer is not None:
            viewer.close()
        log("остановлено")


if __name__ == "__main__":
    main()
