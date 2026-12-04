"""Симуляция для test-folder: тот же mission.py / camera.py / arms.py, что и на реальном G1,
но робот, камера и площадка — в MuJoCo.

    python run.py --sim                      # окно MuJoCo + окно камеры, сценарий 0
    python run.py --sim --scenario 2         # другая расстановка стола (0..N из g1_mission)
    python run.py --sim --seed 5             # случайная расстановка: стол в зоне, коробка где угодно
    python run.py --sim --table 1.5 0.3 20   # свой стол: x вперёд, y влево (м), поворот (град)
    python run.py --sim --table 1.5 0 --box -0.2 0.1   # и коробка: смещение от центра стола (м)
    python run.py --sim --speed 2            # быстрее реального времени (0 — как можно быстрее)
    python run.py --sim --no-view            # без окон, только лог

Что подменяется:
  робот   — g1_mission/sim_robot.py: ноги — RL-политика Unitree (вместо LocoClient),
            руки — PD как arm_sdk, одометрия с дрейфом (3 % по пути, 1°/м по курсу);
  камера  — рендер MuJoCo из головы (цвет + глубина, 640x480, 15 кадров/с) вместо cam_server;
  время   — время симуляции: time.monotonic/time.sleep в mission.py и camera.py идут по нему,
            поэтому медленный компьютер не меняет поведение миссии, только скорость показа;
  человек — стоит в проёме за стартом; когда робот протягивает коробку, тянет её на себя
            (пружина к себе), и держит после того, как робот разжал руки.

Главный поток — физика и окно MuJoCo; миссия — в отдельном потоке (как на роботе).
"""
import math
import sys
import threading
import time as _time
import traceback

import mujoco
import numpy as np

import config as C
import camera as CAM
import mission as MIS
from arms import ARMS_HOME, Kinematics
from camera import Frame, Geometry, Viewer
from robot import ArmTraj

if C.ROOT not in sys.path:
    sys.path.insert(0, C.ROOT)

CAM_W, CAM_H, CAM_FPS = 640, 480, 15
TABLE_RGBA = [0.16, 0.16, 0.18, 1.0]      # тёмная столешница, как на площадке
WALL_RGBA = [0.95, 0.95, 0.95, 1.0]       # белые стенки
PERSON_DELAY = 1.5                        # с, человек берёт коробку не сразу
PERSON_PULL = 0.10                        # м, на сколько тянет коробку к себе
PERSON_K, PERSON_C = 300.0, 25.0          # Н/м, Н·с/м — "рука" человека


class SimClock:
    """Время симуляции. Подменяет time в mission.py и camera.py."""

    def __init__(self):
        self.t = 0.0
        self.alive = True
        self.cv = threading.Condition()

    def monotonic(self):
        return self.t

    def sleep(self, s):
        end = self.t + max(float(s), 0.0)
        with self.cv:
            while self.t < end and self.alive:
                self.cv.wait(0.05)
        if not self.alive:
            raise SystemExit

    def advance(self, t):
        with self.cv:
            self.t = t
            self.cv.notify_all()

    def stop(self):
        with self.cv:
            self.alive = False
            self.cv.notify_all()


class TimeShim:
    """Модуль time, у которого monotonic/sleep — по часам симуляции."""

    def __init__(self, clock):
        self.monotonic = clock.monotonic
        self.sleep = clock.sleep

    def __getattr__(self, name):
        return getattr(_time, name)


class SimG1:
    """Тот же интерфейс, что у robot.Robot (реальный G1), поверх g1_mission.SimRobot.
    Методы вызываются из потока миссии; физика — в главном потоке (под self.lock)."""

    def __init__(self, sim, clock, lock):
        self.sim, self.clock, self.lock = sim, clock, lock
        self.kin = Kinematics()                     # только для потока физики (вес рук)
        self.cmd = np.zeros(3)
        self.zero_t = 0.0
        self.traj = None
        self.arm_on = False
        self.arm_w = 0.0

    # ---------- как robot.Robot ----------
    def wait_ready(self, timeout=10.0):
        return dict(lowstate=True, odom=True, fsm_id="sim")

    def tilt(self):
        with self.lock:
            return self.sim.tilt()

    def fallen(self):
        with self.lock:
            return self.sim.fallen()

    def arm_state(self):
        with self.lock:
            return self.sim.arm_state()

    def waist_state(self):
        with self.lock:
            return self.sim.waist_state()

    def pose(self):
        with self.lock:
            return self.sim.odom()

    def odom_ok(self):
        return True

    def move(self, vx, vy=0.0, wz=0.0):
        v = math.hypot(vx, vy)
        if v < C.MIN_STEP_CMD:
            vx = vy = 0.0
        elif v < C.MIN_VX:
            vx, vy = vx * C.MIN_VX / v, vy * C.MIN_VX / v
        self.cmd[:] = [vx, vy, wz]

    def stop(self):
        self.cmd[:] = 0.0

    def arms_to(self, q, T, waist=None):
        now = self.clock.monotonic()
        w = np.zeros(3) if waist is None else np.asarray(waist, float)
        with self.lock:
            if self.traj is None:
                self.traj = ArmTraj(np.concatenate([self.sim.arm_state(), np.zeros(3)]))
            self.traj.go(now, np.concatenate([q, w]), T)
            self.arm_on = True

    def arms_done(self):
        with self.lock:
            return self.traj is None or self.traj.done(self.clock.monotonic())

    def arms_release(self):
        with self.lock:
            self.arm_on = False

    def shutdown(self):
        self.stop()
        self.arms_release()

    # ---------- поток физики (под lock) ----------
    def control(self, now, dt):
        """Раз в шаг управления (50 Гц): ходьба и руки — как LocoClient и поток arm_sdk."""
        c = self.cmd.copy()
        if np.abs(c).max() > 1e-3:
            self.zero_t = now
            if self.sim.stand_req:
                self.sim.stand_still(False)
            self.sim.move(*c)
        else:
            self.sim.stop()
            if now - self.zero_t > 0.3 and not self.sim.stand_req:
                self.sim.stand_still(True)          # штатный контроллер стоит без переступаний
        self.arm_w += float(np.clip((1.0 if self.arm_on else 0.0) - self.arm_w, -dt / 1.5, dt / 1.0))
        if self.arm_w <= 0.0 and not self.arm_on:
            self.traj = None
            self.sim.set_arms(None)
            self.sim.waist_target[:] = 0.0
            return
        qw = self.traj.at(now) if self.traj is not None else np.concatenate([self.sim.arm_state(), np.zeros(3)])
        q, wst = qw[:14], qw[14:]
        w = self.arm_w
        tau = self.kin.gravity(q, wst) * C.GRAVITY_COMP
        self.sim.set_arms(w * q + (1 - w) * ARMS_HOME, w * tau + (1 - w) * self.kin.gravity(ARMS_HOME))
        self.sim.waist_target[:] = w * wst


class SimGrabber:
    """Как camera.FrameGrabber: latest() — свежий кадр. Кадры кладёт поток физики."""

    def __init__(self, clock, on_frame=None):
        self.clock, self.on_frame = clock, on_frame
        self.lock = threading.Lock()
        self._f = None
        self.running = True

    def put(self, f):
        with self.lock:
            self._f = f
        if self.on_frame is not None:
            try:
                self.on_frame(f)
            except Exception:
                pass

    def latest(self, max_age=1.0):
        with self.lock:
            f = self._f
        return f if f is not None and self.clock.monotonic() - f.t < max_age else None


class World:
    """Площадка: SimRobot + камера в голове + человек в проёме."""

    def __init__(self, scene, seed, log):
        import g1_mission.config as GC
        import g1_mission.sim_robot as SR
        # камера симуляции стоит так, как её видит test-folder (config.CAM_XYZ/CAM_RPY)
        GC.CAM_XYZ, GC.CAM_RPY = tuple(C.CAM_XYZ), tuple(C.CAM_RPY)
        orig = SR.build_scene

        def build_scene(**kw):
            spec = orig(**kw)
            for g in spec.geoms:
                if g.parent.name.startswith("table") and abs(g.rgba[0] - 0.55) < 1e-3:
                    g.rgba = TABLE_RGBA
                elif g.name.startswith("wall_"):
                    g.rgba = WALL_RGBA
            return spec

        SR.build_scene = build_scene
        try:
            self.sim = SR.SimRobot(scene_kwargs=scene, seed=seed)
        finally:
            SR.build_scene = orig
        self.log = log
        m = self.sim.m
        names = [m.body(i).name for i in range(m.nbody)]
        self.person = self.sim.d.xpos[m.body("person").id][:2].copy() if "person" in names else None
        self.box_id = m.body("box").id
        self.box_mass = float(m.body_subtreemass[self.box_id])
        self.cam_id = m.camera("head_cam").id
        f = (CAM_H / 2) / math.tan(math.radians(m.cam_fovy[self.cam_id]) / 2)
        self.K = np.array([f, f, CAM_W / 2, CAM_H / 2])
        self.rc = self.rd = None
        self.grab_t = None                          # человек взял коробку (время)
        self.grab_target = None

    def render(self, t):
        import cv2
        if self.rc is None:                         # контекст OpenGL — в этом (главном) потоке
            self.rc = mujoco.Renderer(self.sim.m, CAM_H, CAM_W)
            self.rd = mujoco.Renderer(self.sim.m, CAM_H, CAM_W)
            self.rd.enable_depth_rendering()
        d = self.sim.d
        self.rc.update_scene(d, camera=self.cam_id)
        rgb = self.rc.render()
        self.rd.update_scene(d, camera=self.cam_id)
        depth = self.rd.render().astype(np.float32)
        depth[(depth > 6.0) | (depth < 0.1)] = 0.0
        ok, jpg = cv2.imencode(".jpg", rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])
        return Frame(jpg.tobytes(), depth, self.K.copy(), t, t)

    def person_step(self, mission):
        """Человек: тянет протянутую коробку к себе, после — держит её."""
        d = self.sim.d
        d.xfrc_applied[self.box_id] = 0.0
        if self.person is None or mission is None:
            return
        want = mission.state == "HANDOVER" and mission.sub >= 2
        if self.grab_target is None:
            if not want:
                self.grab_t = None
                return
            self.grab_t = self.grab_t or d.time
            if d.time - self.grab_t < PERSON_DELAY:
                return
            p = d.xpos[self.box_id].copy()
            u = self.person - p[:2]
            if np.linalg.norm(u) > 0.9:             # человек не дотягивается
                return
            u = u / max(np.linalg.norm(u), 1e-6)
            self.grab_target = p + PERSON_PULL * np.array([u[0], u[1], 0.0])
            self.log("[сим] человек взял коробку и тянет на себя")
        p, v = d.xpos[self.box_id], d.cvel[self.box_id][3:]
        F = PERSON_K * (self.grab_target - p) - PERSON_C * v
        F[2] += self.box_mass * 9.81
        d.xfrc_applied[self.box_id, :3] = np.clip(F, -60, 60)


def mission_thread(robot, grabber, viewer, a, log, state, calibrate, describe):
    """То же, что run.py делает на реальном роботе (время — симуляции)."""
    from mission import Mission
    time = MIS.time
    try:
        kin = Kinematics()
        geo = Geometry(kin, robot.tilt)
        calibrate(geo, grabber, robot.tilt, log)
        m = Mission(robot, grabber, geo, kin, log=log, viewer=viewer)
        state["mission"] = m
        t_end, t_print = time.monotonic() + (1e9 if a.dry_run else a.start_delay), 0.0
        while time.monotonic() < t_end:
            m.tick()
            if time.monotonic() - t_print > 1.0:
                t_print = time.monotonic()
                b = m.last_box
                log(("[dry-run] " if a.dry_run else f"СТАРТ через {t_end - time.monotonic():.0f} с. ")
                    + (describe(b, m.edge_x) if b is not None and m.seen_streak else "коробки в кадре нет"))
            time.sleep(1.0 / C.LOOP_HZ)
        m.start()
        while not m.done:
            t0 = time.monotonic()
            m.tick()
            time.sleep(max(0.0, 1.0 / C.LOOP_HZ - (time.monotonic() - t0)))
        robot.stop()
        log(f"ИТОГ: {'УСПЕХ — коробка передана' if m.success else 'НЕ ЗАВЕРШЕНО'} за {m.elapsed():.0f} с")
        if m.grasp is not None and not m.holding:
            robot.arms_to(ARMS_HOME, 1.5)
            time.sleep(1.6)
            robot.arms_release()
    except SystemExit:
        pass
    except Exception:
        log("ОШИБКА в миссии:\n" + traceback.format_exc())
    finally:
        state["done"] = True


def pick_scene(a):
    from g1_mission import run_sim as RS
    if a.table is not None:
        x, y, yaw = (list(a.table) + [0.0])[:3]
        dx, dy = a.box if a.box is not None else (-0.15, 0.0)
        scn = dict(RS.SCENARIOS[0], table_pos=(x, y), table_yaw=math.radians(yaw),
                   box_offset=(dx, dy), box_yaw=0.0)
        return scn, (f"стол в ({x:.2f}, {y:+.2f}) м, повёрнут на {yaw:+.0f}°, "
                     f"коробка смещена на ({dx:+.2f}, {dy:+.2f}) м от центра стола")
    if a.seed is not None:
        scn = RS.random_scene(a.seed, n_tables=1, anywhere=True)
        return scn, f"случайная расстановка {a.seed}"
    k = a.scenario % len(RS.SCENARIOS)
    return RS.SCENARIOS[k], f"сценарий {k} из {len(RS.SCENARIOS)}"


def run(a, log, calibrate, describe):
    clock = SimClock()
    shim = TimeShim(clock)
    MIS.time = shim                                  # mission.py и camera.py — по времени симуляции
    CAM.time = shim

    scene, what = pick_scene(a)
    log(f"СИМУЛЯЦИЯ: {what}; скорость {'макс.' if a.speed <= 0 else f'x{a.speed:g}'}")
    world = World(scene, a.seed or 0, log)
    sim = world.sim
    lock = threading.RLock()
    robot = SimG1(sim, clock, lock)
    sim.stand_still(True)                            # как на площадке: робот уже стоит спокойно
    while not sim.standing or sim.now() < 1.5:
        sim.tick()
        if sim.now() > 10.0:
            log("[сим] робот не встал ровно за 10 с")
            break
    clock.advance(sim.now())
    robot.zero_t = sim.now()
    bp = sim.box_pos()
    log(f"[сим] правда: коробка в ({bp[0]:.2f}, {bp[1]:+.2f}, {bp[2]:.2f}) м от старта"
        + (f", человек в ({world.person[0]:.2f}, {world.person[1]:+.2f})" if world.person is not None else ""))

    viewer = None if a.no_view else Viewer(log)
    grabber = SimGrabber(clock, on_frame=viewer.live if viewer else None)
    state = {"mission": None, "done": False}
    threading.Thread(target=mission_thread, args=(robot, grabber, viewer, a, log, state, calibrate, describe), daemon=True).start()

    v = None
    if not a.no_view:
        import mujoco.viewer
        sim.m.vis.quality.shadowsize = 0
        v = mujoco.viewer.launch_passive(sim.m, sim.d, show_left_ui=False, show_right_ui=False)
        v.cam.lookat[:] = [0.8, -1.0, 0.5]
        v.cam.distance, v.cam.azimuth, v.cam.elevation = 6.0, -140, -40

    dt = 0.02                                        # шаг SimRobot.tick (50 Гц)
    next_cam, t_sync, t_after = 0.0, 0.0, None
    wall0, sim0 = _time.perf_counter(), sim.now()
    try:
        while True:
            with lock:
                now = sim.now()
                robot.control(now, dt)
                world.person_step(state["mission"])
                sim.tick()
                frame = None
                if sim.now() >= next_cam:
                    next_cam = sim.now() + 1.0 / CAM_FPS
                    frame = world.render(sim.now())
            clock.advance(sim.now())
            if frame is not None:
                grabber.put(frame)
            if v is not None and _time.perf_counter() - t_sync > 1 / 30:
                t_sync = _time.perf_counter()
                if not v.is_running():
                    log("окно MuJoCo закрыто — стоп")
                    break
                with lock:
                    v.sync()
            if state["done"]:
                t_after = t_after if t_after is not None else sim.now()
                if sim.now() - t_after > 4.0 and v is None:
                    break
            if a.speed > 0:
                ahead = (sim.now() - sim0) / a.speed - (_time.perf_counter() - wall0)
                if ahead > 0:
                    _time.sleep(ahead)
                elif ahead < -0.5:                   # не успеваем — не догоняем рывком
                    wall0, sim0 = _time.perf_counter(), sim.now()
    except KeyboardInterrupt:
        log("Ctrl+C — стоп симуляции")
    finally:
        clock.stop()
        tp, bp = sim.true_pose(), sim.box_pos()
        log(f"[сим] правда в конце: робот ({tp[0]:+.2f}, {tp[1]:+.2f}) м, курс {math.degrees(tp[2]):+.0f}°, "
            f"до старта {math.hypot(tp[0], tp[1]):.2f} м; коробка на высоте {bp[2]:.2f} м"
            + (f", до человека {np.linalg.norm(bp[:2] - world.person):.2f} м" if world.person is not None else "")
            + ("; РОБОТ УПАЛ" if sim.fallen() else ""))
        if v is not None:
            v.close()
        if viewer is not None:
            viewer.close()
