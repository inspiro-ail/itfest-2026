"""Миссия: найти коробку камерой (OpenCV) -> подойти -> доводка у стола -> взять двумя
руками -> отойти от стола -> вернуться в стартовые координаты и держать коробку.

Состояния: SEARCH -> APPROACH -> ALIGN -> GRASP -> BACKOFF -> RETURN -> DONE (или FAIL).
Все координаты целей хранятся в системе старта (одометрия), поэтому, когда камера на
мгновение теряет коробку, робот продолжает идти к последней оценке.
"""
import collections
import math
import time

import numpy as np

import config as C
from arms import ARMS_HOME, ARMS_T
from camera import detect_box


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


class Mission:
    def __init__(self, robot, grabber, geo, kin, log=print, viewer=None):
        self.r, self.cam, self.geo, self.kin, self.log, self.viewer = robot, grabber, geo, kin, log, viewer
        self.state = "WAIT"
        self.state_t = time.monotonic()
        self.t_start = None
        self.p0 = None                       # поза старта (одометрия)
        self.box_w = None                    # центр коробки в системе старта (сглаженный)
        self.box_yaw_w = None
        self.box_seen_t = 0.0
        self.box_z = None
        self.seen_streak = 0
        self.last_box = None                 # последнее обнаружение (система базы)
        self.edge_x = float("nan")          # край стола впереди, м (по кадру или запомненный)
        self.edge_w = None                   # точка края в системе старта, когда он был виден
        self.hist = collections.deque(maxlen=60)   # (время, поза) — поза в момент кадра
        self.turned = 0.0
        self.prev_yaw = None
        self.grasp = None
        self.arms_up = False                 # руки подняты вперёд (готовность к захвату)
        self.retries = 0
        self.align_steps = 0
        self.sub = 0
        self.done = False
        self.success = False
        self.holding = False
        self.last_frame_t = 0.0
        self.status_t = 0.0

    # ---------- позы ----------
    def pose(self):
        """Поза в системе старта."""
        p = self.r.pose()
        if self.p0 is None:
            return p
        c, s = math.cos(-self.p0[2]), math.sin(-self.p0[2])
        d = p[:2] - self.p0[:2]
        return np.array([c * d[0] - s * d[1], s * d[0] + c * d[1], wrap(p[2] - self.p0[2])])

    def pose_at(self, t):
        if not self.hist:
            return self.pose()
        return min(self.hist, key=lambda it: abs(it[0] - t))[1]

    @staticmethod
    def to_world(pose, rel):
        c, s = math.cos(pose[2]), math.sin(pose[2])
        return np.array([pose[0] + c * rel[0] - s * rel[1], pose[1] + s * rel[0] + c * rel[1]])

    def to_base(self, pw):
        p = self.pose()
        c, s = math.cos(-p[2]), math.sin(-p[2])
        d = np.asarray(pw[:2]) - p[:2]
        return np.array([c * d[0] - s * d[1], s * d[0] + c * d[1]])

    # ---------- восприятие ----------
    def perceive(self):
        f = self.cam.latest()
        if f is None or f.t == self.last_frame_t:
            return None
        self.last_frame_t = f.t
        box, mask, edge = detect_box(f, self.geo, self.r.tilt())
        pf = self.pose_at(f.t)
        if edge == edge:
            self.edge_w = self.to_world(pf, (edge, 0.0))
        # вблизи край стола уходит под кадр — используем запомненный (расстояние вдоль курса)
        self.edge_x = edge if edge == edge else (
            float(self.to_base(self.edge_w)[0]) if self.edge_w is not None else float("nan"))
        if self.viewer is not None:
            self.viewer.set_overlay(box, self.status_text())
        if box is None:
            self.seen_streak = 0
            return None
        self.seen_streak += 1
        self.last_box = box
        bw = self.to_world(pf, box.xyz)
        yw = wrap(pf[2] + box.yaw) if box.yaw_ok else None
        if self.box_w is None or np.linalg.norm(bw - self.box_w) > 0.4:
            self.box_w = bw                                  # первое или новое место
        else:
            self.box_w = 0.7 * self.box_w + 0.3 * bw
        if yw is not None:
            self.box_yaw_w = yw
        self.box_z = float(box.xyz[2])
        self.box_seen_t = time.monotonic()
        return box

    def status_text(self):
        b = self.to_base(self.box_w) if self.box_w is not None else None
        p = self.pose()
        return (f"{self.state}.{self.sub}  pose ({p[0]:+.2f},{p[1]:+.2f},{math.degrees(p[2]):+.0f})  "
                + (f"box rel ({b[0]:.2f},{b[1]:+.2f})" if b is not None else "box: -")
                + (f"  edge {self.edge_x:.2f}" if self.edge_x == self.edge_x else "")
                + ("  HOLDING" if self.holding else ""))

    # ---------- общее ----------
    def set_state(self, s):
        self.log(f"[{self.elapsed():6.1f}s] {self.state} -> {s}")
        self.state, self.state_t, self.sub = s, time.monotonic(), 0

    def elapsed(self):
        return time.monotonic() - self.t_start if self.t_start else 0.0

    def finish(self, ok, why=""):
        self.r.stop()
        if self.arms_up and not self.holding:
            self.arms_down()
        self.done, self.success = True, ok
        self.log(f"[{self.elapsed():6.1f}s] {'УСПЕХ' if ok else 'НЕУДАЧА'}{': ' + why if why else ''}")
        self.state = "DONE" if ok else "FAIL"

    def start(self):
        self.p0 = self.r.pose().copy()
        self.hist.clear()
        self.t_start = time.monotonic()
        self.box_w = None
        self.log(f"СТАРТ: поза одометрии {np.round(self.p0, 3)} ({'одометрия' if self.r.odom_ok() else 'СЧИСЛЕНИЕ ПУТИ — одометрии нет'})")
        self.set_state("SEARCH")

    def tick(self):
        """Один шаг (LOOP_HZ)."""
        now = time.monotonic()
        self.hist.append((now, self.pose()))
        self.perceive()
        if self.viewer is not None:
            self.viewer.set_overlay(text=self.status_text())
        if self.t_start is None or self.done:
            return
        if self.r.fallen():
            self.finish(False, "робот упал/сильно наклонён")
            return
        if self.elapsed() > C.MISSION_TIMEOUT and self.state != "HANDOVER":
            self.finish(False, "таймаут")
            return
        if now - self.status_t > 1.0:
            self.status_t = now
            self.log("  " + self.status_text())
        getattr(self, "_" + self.state.lower())(now - self.state_t)

    # ---------- состояния ----------
    def _search(self, st):
        """Поворот на месте, пока камера не увидит коробку DETECT_CONFIRM кадров подряд."""
        p = self.pose()
        if self.prev_yaw is not None:
            self.turned += abs(wrap(p[2] - self.prev_yaw))
        self.prev_yaw = p[2]
        if self.seen_streak >= C.DETECT_CONFIRM:
            self.r.stop()
            b = self.to_base(self.box_w)
            self.log(f"  коробка найдена: {b[0]:.2f} м впереди, {b[1]:+.2f} м влево; "
                     f"высота {self.box_z:.2f} м")
            self.set_state("APPROACH")
            return
        if self.seen_streak > 0:
            self.r.stop()                                    # мелькнула — замереть и подтвердить
        elif self.turned > C.SEARCH_MAX_TURN:
            self.finish(False, "коробка не найдена за полный оборот (цвет BOX_HSV? стол дальше 3 м?)")
        else:
            self.r.move(0.0, 0.0, C.SEARCH_TURN_RATE)

    def _approach(self, st):
        """Идти к коробке, пока она не окажется в STAND_X перед тазом или не упрёмся в край стола."""
        if time.monotonic() - self.box_seen_t > 4.0:
            self.r.stop()
            self.log("  коробку потерял — снова поиск")
            self.turned, self.prev_yaw = 0.0, None
            self.set_state("SEARCH")
            return
        b = self.to_base(self.box_w)
        dist = b[0] - (C.STAND_X + C.STAND_LEAD)
        head = math.atan2(b[1], max(b[0], 0.05))
        # край стола дальше коробки — это не ближний край (ошибка оценки): не верим ему
        edge_x = self.edge_x if self.edge_x == self.edge_x and self.edge_x < b[0] else b[0] - C.TABLE_EDGE_GUESS
        edge_room = edge_x - (C.EDGE_MIN + C.STAND_LEAD)
        if self.sub == 0:
            self.prog_x, self.prog_t, self.sub = b[0], time.monotonic(), 1
        if b[0] < self.prog_x - 0.03:
            self.prog_x, self.prog_t = b[0], time.monotonic()
        elif dist < 0.3 and time.monotonic() - self.prog_t > C.APPROACH_STALL:
            self.r.stop()
            self.log(f"  у коробки ({b[0]:.2f}/{b[1]:+.2f} м) не продвигаюсь {C.APPROACH_STALL:.0f} с — к доводке")
            self.align_steps = 0
            self.set_state("ALIGN")
            return
        if dist <= 0.0 or edge_room <= 0.0 or b[0] <= C.ARMS_UP_DIST or (math.hypot(*b) < C.STAND_X + 0.15 and abs(head) < 0.4):
            self.r.stop()
            why = "край стола" if edge_room <= 0.0 and dist > 0 else "у коробки"
            self.log(f"  стоп ({why}): коробка {b[0]:.2f}/{b[1]:+.2f} м, край стола {self.edge_x:.2f} м")
            self.align_steps = 0
            self.set_state("ALIGN")
            return
        if abs(head) > 0.35:                                 # сначала повернуться к коробке
            self.r.move(0.0, 0.0, float(np.clip(1.2 * head, -C.TURN_RATE, C.TURN_RATE)))
            return
        go = min(dist, edge_room)
        v = C.WALK_SPEED if go > C.SLOW_DIST else max(C.MIN_VX, C.WALK_SPEED * go / C.SLOW_DIST)
        self.r.move(v, 0.0, float(np.clip(1.2 * head, -C.TURN_RATE, C.TURN_RATE)))

    def measure(self, secs=0.8):
        """Стоя на месте: средняя оценка коробки по свежим кадрам (система базы)."""
        self.r.stop()
        t_end = time.monotonic() + secs
        boxes = []
        while time.monotonic() < t_end:
            self.hist.append((time.monotonic(), self.pose()))
            b = self.perceive()
            if b is not None:
                boxes.append(b)
            time.sleep(1.0 / C.LOOP_HZ)
        if len(boxes) < 2:
            return None
        xyz = np.median([b.xyz for b in boxes], axis=0)
        yaws = [b.yaw for b in boxes if b.yaw_ok]
        yaw = float(np.median(yaws)) if yaws else None
        return xyz, yaw

    def step(self, vx=0.0, vy=0.0, wz=0.0, secs=C.STEP_TIME):
        self.r.move(vx, vy, wz)
        t_end = time.monotonic() + secs
        while time.monotonic() < t_end:
            self.hist.append((time.monotonic(), self.pose()))
            self.perceive()
            time.sleep(1.0 / C.LOOP_HZ)
        self.r.stop()
        time.sleep(0.6)                                      # штатный контроллер дошагивает

    def reach_err(self, xyz):
        """Насколько руки не достают коробку в xyz (наибольшая ошибка IK захвата), м."""
        g = self.kin.grasp_poses(xyz, self.geo.pelvis_h)
        return max(g[k][1] for k in ("open", "squeeze", "lift"))

    def pulse(self, e, v):
        """Длительность шага на ошибку e при скорости v с учётом проскока (робот дошагивает)."""
        return float(np.clip((abs(e) - C.STEP_OVERSHOOT) / v, C.MIN_PULSE, 1.5))

    def _align(self, st):
        """Доводка у стола короткими шагами. Брать можно, как только грань коробки почти
        параллельна плечам и руки достают коробку там, где она стоит (проверка по IK) —
        гоняться ногами за сантиметрами не нужно: шаг G1 не меньше ~0.1 м."""
        if st < 0.6:
            self.r.stop()
            if not self.arms_up:
                self.arms_ready()
            return
        m = self.measure()
        if m is None:
            self.log("  у стола коробку не видно — отхожу и ищу снова")
            self.arms_down()
            self.step(vx=-C.MIN_VX, secs=1.5)
            self.turned, self.prev_yaw = 0.0, None
            self.set_state("SEARCH")
            return
        xyz, yaw = m
        g, err, wyaw, wpitch = self.plan_grasp(xyz)
        face = None if yaw is None else wrap(yaw - wyaw)   # грань коробки относительно корпуса
        yaw_ok = face is None or abs(face) <= C.STAND_TOL_YAW
        edge_x = self.edge_x
        if edge_x != edge_x or edge_x >= xyz[0]:
            edge_x = xyz[0] - C.TABLE_EDGE_GUESS            # край не виден — осторожная оценка
            self.log(f"  край стола не виден — считаю его в {edge_x:.2f} м")
        edge_room = edge_x - C.EDGE_MIN
        self.log(f"  доводка {self.align_steps}: коробка x={xyz[0]:.2f} y={xyz[1]:+.2f} z={xyz[2]:.2f}, "
                 f"грань {'?' if face is None else f'{math.degrees(face):+.0f}°'}, край стола {self.edge_x:.2f}; "
                 f"корпус: поворот {math.degrees(wyaw):+.0f}°, наклон {math.degrees(wpitch):.0f}°; "
                 f"руки не достают на {err * 100:.1f} см")
        # идеальную позу не ищем: сразу — если руки достают, после пары шагов — если почти достают
        relaxed = self.align_steps >= C.ALIGN_TRY_STEPS
        if err <= (C.IK_ACCEPT_ERR if relaxed else C.IK_MAX_ERR) and (yaw_ok or relaxed):
            self.grasp_box, self.grasp = xyz, g
            self.set_state("GRASP")
            return
        if self.align_steps >= C.ALIGN_MAX_STEPS:
            self.finish(False, f"доводка не сошлась: коробка x={xyz[0]:.2f}, y={xyz[1]:+.2f}, "
                               f"руки не достают на {err * 100:.1f} см")
            return
        self.align_steps += 1
        ang = math.atan2(xyz[1], xyz[0])
        if abs(ang) > C.WAIST_YAW_MAX:
            # корпусом не довернуться — повернуться ногами
            self.log(f"  коробка сбоку ({math.degrees(ang):+.0f}°) — поворот ногами")
            self.step(wz=math.copysign(0.3, ang), secs=float(np.clip(abs(ang) / 0.3, C.MIN_PULSE, 2.0)))
            return
        if not yaw_ok and err <= C.IK_ACCEPT_ERR:
            # руки достают, но грань коробки повёрнута к корпусу — довернуться ногами
            self.log(f"  грань коробки повёрнута на {math.degrees(face):+.0f}° — поворот ногами")
            self.step(wz=math.copysign(0.3, face), secs=float(np.clip(abs(face) / 0.3, C.MIN_PULSE, 2.0)))
            return
        # руки не достают даже с поворотом и наклоном корпуса: шаг к коробке (не дальше края стола)
        r = math.hypot(xyz[0], xyz[1])
        if r < C.STAND_X - 0.06:
            self.log(f"  коробка слишком близко ({r:.2f} м) — шаг назад")
            self.step(vx=-C.MIN_VX, secs=self.pulse(C.STAND_X - r, C.MIN_VX))
            return
        go = min(r - C.STAND_X, max(edge_room, 0.0) + C.STEP_OVERSHOOT)
        if go <= C.STEP_OVERSHOOT:
            self.finish(False, f"коробка вне досягаемости рук: центр в {xyz[0]:.2f} м, ближе к столу не "
                               f"подойти (край {self.edge_x:.2f} м), руки не достают на {err * 100:.1f} см")
            return
        self.log(f"  шаг к коробке: {go:.2f} м")
        self.step(vx=C.MIN_VX * math.cos(ang), vy=C.MIN_VX * math.sin(ang), secs=self.pulse(go, C.MIN_VX))

    def plan_grasp(self, xyz):
        """Захват без шагов: корпус поворачивается к коробке (талия) и, если руки не достают,
        наклоняется вперёд — сначала как можно меньше. Возвращает (позы, ошибка IK, поворот, наклон)."""
        wyaw = float(np.clip(math.atan2(xyz[1], xyz[0]), -C.WAIST_YAW_MAX, C.WAIST_YAW_MAX))
        best = None
        for wp in np.linspace(0.0, C.WAIST_PITCH_MAX, 4) if C.WAIST_PITCH_MAX > 0 else [0.0]:
            g = self.kin.grasp_poses(xyz, self.geo.pelvis_h, wyaw, float(wp))
            e = max(g[k][1] for k in ("open", "squeeze", "lift"))
            if best is None or e < best[1] - 0.005:
                best = (g, e, wyaw, float(wp))
            if e <= C.IK_MAX_ERR:
                break
        return best

    def arms_ready(self):
        """Руки наготове, корпус прямо (камера смотрит как при калибровке). ARMS_STYLE:
        "T"     — руки в стороны: выше столешницы и в стороне, стол не задевают; к коробке
                  опускаются сверху по бокам;
        "front" — руки вперёд над краем стола, шире коробки; к коробке — спереди."""
        if C.ARMS_STYLE == "front":
            z = self.box_z if self.box_z is not None else C.TABLE_H + C.BOX_SIZE[2] / 2
            g = self.kin.grasp_poses(np.array([C.STAND_X, 0.0, z]), self.geo.pelvis_h)
            self.r.arms_to(g["ready"][0], 1.5)
            self.log("  руки вперёд — готов к захвату")
        else:
            self.r.arms_to(ARMS_T, 1.5)
            self.log("  руки в стороны (Т) — готов к захвату")
        self.arms_up = True

    def arms_down(self):
        self.r.arms_to(ARMS_HOME, 1.2)
        time.sleep(1.3)
        self.arms_up = False

    def closure(self):
        """0 — ладони упёрлись в стенки коробки, 1 — сомкнулись до цели (коробки между ними нет)."""
        pl, pr = self.kin.palms(self.r.arm_state(), self.r.waist_state())
        return (C.BOX_SIZE[0] - float(np.linalg.norm(pl - pr))) / (2 * C.SQUEEZE)

    def _grasp(self, st):
        """Руки: над краем стола -> по бокам коробки -> сжать -> проверить хват -> поднять -> к телу."""
        self.r.stop()
        if self.sub == 0:
            # позы уже посчитаны при доводке (self.grasp: с поворотом/наклоном корпуса)
            errs = {k: round(v[1] * 100, 1) for k, v in self.grasp.items()}
            self.log(f"  захват: коробка {np.round(self.grasp_box, 2)}, таз {self.geo.pelvis_h:.2f} м; ошибки IK, см: {errs}")
            if max(self.grasp[k][1] for k in ("open", "squeeze", "lift")) > C.IK_ACCEPT_ERR:
                self.finish(False, "руки не достают коробку (ошибка IK) — проверьте STAND_X/EDGE_MIN")
                return
            self.phase("ready", 1.5)
        elif self.sub == 1 and self.r.arms_done():
            self.phase("open", 1.2)
        elif self.sub == 2 and self.r.arms_done():
            self.phase("squeeze", 1.0)
        elif self.sub == 3 and self.r.arms_done():
            time.sleep(0.4)
            c = self.closure()
            self.log(f"  сжатие {c:.2f} (0 — держит, 1 — пусто)")
            if c > C.MIN_HOLD_RATIO:
                self.retries += 1
                self.log(f"  промах — руки над столом и снова доводка (попытка {self.retries})")
                self.phase("open", 0.8)
                self.sub = 10
                return
            self.phase("lift", 1.0)
        elif self.sub == 4 and self.r.arms_done():
            self.phase("carry", 1.5)
        elif self.sub == 5 and self.r.arms_done():
            c = self.closure()
            self.log(f"  поднял, руки у тела; сжатие {c:.2f}")
            if c > 0.85:
                self.finish(False, "коробка выпала при подъёме")
                return
            self.holding = True
            self.set_state("BACKOFF")
        elif self.sub == 10 and self.r.arms_done():
            self.phase("ready", 0.8)
            self.sub = 11
        elif self.sub == 11 and self.r.arms_done():
            self.arms_ready()                                # корпус прямо: камера снова смотрит как надо
            time.sleep(1.6)
            if self.retries > 2:
                self.finish(False, "не удалось взять коробку за 3 попытки")
                return
            self.align_steps = 0
            self.set_state("ALIGN")

    def phase(self, name, T):
        self.r.arms_to(self.grasp[name][0], T, waist=self.grasp[name][2])
        self.sub += 1
        self.log(f"  руки: {name}")

    def _backoff(self, st):
        """Назад от стола по прямой (не поворачиваться у стола — руки с коробкой заденут его)."""
        if self.sub == 0:
            self.back_from = self.pose()[:2].copy()
            self.sub = 1
        d = np.linalg.norm(self.pose()[:2] - self.back_from)
        if d >= C.BACKOFF or st > C.BACKOFF / C.MIN_VX * 2.5:
            self.r.stop()
            self.log(f"  отошёл на {d:.2f} м")
            self.set_state("RETURN")
            return
        self.r.move(-max(C.MIN_VX, 0.15), 0.0, 0.0)

    def _return(self, st):
        """К стартовой точке: повернуться к ней, идти, в конце повернуться к нужному курсу."""
        p = self.pose()
        d = -p[:2]
        dist = float(np.linalg.norm(d))
        c = self.closure()
        if c > 0.85 and st > 1.0:
            self.finish(False, "коробка выпала по дороге")
            return
        if self.sub == 0:
            if dist < C.HOME_TOL:
                self.sub = 1
                return
            head = wrap(math.atan2(d[1], d[0]) - p[2])
            if abs(head) > 0.25:
                self.r.move(0.0, 0.0, float(np.clip(1.2 * head, -C.CARRY_TURN_RATE, C.CARRY_TURN_RATE)))
                return
            v = C.CARRY_SPEED if dist > 0.4 else max(C.MIN_VX, C.CARRY_SPEED * dist / 0.4)
            self.r.move(v, 0.0, float(np.clip(1.2 * head, -C.CARRY_TURN_RATE, C.CARRY_TURN_RATE)))
        else:
            goal = 0.0 if C.FINAL_HEADING == "start" else math.pi
            e = wrap(goal - p[2])
            if abs(e) < C.HOME_YAW_TOL:
                self.r.stop()
                self.log(f"  на старте: ({p[0]:+.2f}, {p[1]:+.2f}) м, курс {math.degrees(p[2]):+.0f}°, сжатие {c:.2f}")
                self.t_home = self.elapsed()
                self.set_state("HANDOVER")
                return
            self.r.move(0.0, 0.0, float(np.clip(1.2 * e, -C.CARRY_TURN_RATE, C.CARRY_TURN_RATE)))

    def pull(self):
        """Насколько ладони смещены от заданной позы рук (м): человек тянет коробку на себя."""
        q_goal = self.grasp["offer"][0]
        gl, gr = self.kin.palms(q_goal, self.grasp["offer"][2])
        ml, mr = self.kin.palms(self.r.arm_state(), self.r.waist_state())
        return float(max(np.linalg.norm(ml - gl), np.linalg.norm(mr - gr)))

    def _handover(self, st):
        """Протянуть коробку и ждать, пока человек её возьмёт (потянет) — тогда разжать руки.
        Никто не берёт — держать (коробку не роняем)."""
        self.r.stop()
        if self.sub == 0:
            self.phase("offer", 1.5)
            self.log("  протягиваю коробку — возьмите её и потяните на себя")
            self.pull_t = None
        elif self.sub == 1 and self.r.arms_done():
            if st > 2.5:                                     # руки успокоились — запомнить смещение
                self.pull0 = self.pull()
                self.log(f"  жду человека (смещение ладоней сейчас {self.pull0 * 100:.1f} см)")
                self.sub = 2
        elif self.sub == 2:
            d = self.pull() - self.pull0
            if d > C.PULL_DETECT:
                self.pull_t = self.pull_t or time.monotonic()
                if time.monotonic() - self.pull_t >= C.PULL_TIME:
                    self.log(f"  человек тянет коробку (ладони сместились на {d * 100:.1f} см) — отпускаю")
                    self.release()
                    self.finish(True)
            else:
                self.pull_t = None

    def release(self):
        """Отдать коробку: разжать, руки вниз, отдать контроллеру."""
        self.r.arms_to(self.grasp["release"][0], 0.8)
        time.sleep(1.0)
        self.r.arms_to(ARMS_HOME, 1.5)
        time.sleep(1.6)
        self.r.arms_release()
        self.holding = False
