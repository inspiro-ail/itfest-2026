"""Конечный автомат миссии. Не зависит от того, симуляция это или реальный робот:
работает с объектом robot (sim_robot.SimRobot или real_robot.RealRobot).

Этапы (и баллы по правилам):
  WAIT      — ждём сигнала старта, лидар уже ищет стол (время ещё не идёт)
  SEARCH    — стол не виден: поворот на месте / проход вглубь зоны
  GOTO      — идём к точке подготовки перед столом (обход стола)     [+1 ходьба]
  ALIGN     — стоя, уточняем коробку; встаём точно напротив неё       [+1 обнаружение]
  GRASP     — руки: подвод, сжатие с боков, проверка, подъём          [+1 захват]
  BACKOFF   — шаг назад от стола
  RETURN    — идём на старт с коробкой                                 [+1 возврат]
  HANDOVER  — протягиваем коробку, отпускаем, когда человек взял       [=10 баллов]
"""
import heapq
import math
import os
import time

import numpy as np

from . import config as C
from .arm_ik import ARMS_HOME, ArmKinematics
from .perception import (Detection, Rect, ScanBuffer, detect, detect_people, door_y, find_table_candidate, in_zone,
                         fit_zone_walls,
                         from_zone, to_zone, zone_wall_dist)

# зона из config (до уточнения по стенкам); каждый запуск миссии начинает с неё
_ZONE_DEFAULT = (C.ZONE_X, C.ZONE_Y, C.ZONE_YAW)


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def to_local(pose, xy):
    c, s = math.cos(pose[2]), math.sin(pose[2])
    dx, dy = xy[0] - pose[0], xy[1] - pose[1]
    return np.array([c * dx + s * dy, -s * dx + c * dy])


def to_global(pose, uv):
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return np.array([pose[0] + c * uv[0] - s * uv[1], pose[1] + s * uv[0] + c * uv[1]])


# ------------------------------------------------------------------ планирование пути
def _seg_hits_rect(a, b, rect, margin):
    """Пересекает ли отрезок ab прямоугольник rect, раздутый на margin."""
    hw, hh = rect.w / 2 + margin, rect.h / 2 + margin
    pa = np.array(rect.to_local(*a))
    pb = np.array(rect.to_local(*b))
    # отсечение Лянга-Барски
    t0, t1 = 0.0, 1.0
    d = pb - pa
    for p, q in ((-d[0], pa[0] + hw), (d[0], hw - pa[0]), (-d[1], pa[1] + hh), (d[1], hh - pa[1])):
        if abs(p) < 1e-12:
            if q < 0:
                return False
        else:
            t = q / p
            if p < 0:
                t0 = max(t0, t)
            else:
                t1 = min(t1, t)
            if t0 > t1:
                return False
    return True


def wall_dist(p):
    """Расстояние от точки (система старта) до ближайшей стенки (>0 внутри, <0 снаружи)."""
    return float(zone_wall_dist(to_zone(p[:2])))


def in_zone_pt(p, margin=0.0):
    return wall_dist(p) >= -margin


def clamp_zone(p, margin=None):
    """Ближайшая к p точка внутри зоны, отстоящая от стенок не меньше margin."""
    margin = C.ZONE_MARGIN if margin is None else margin
    z = to_zone(p[:2])
    boxes = [(C.ZONE_X[0] + margin, C.ZONE_X[1] - margin, C.ZONE_Y[0] + margin, C.ZONE_Y[1] - margin)]
    g = door_y()
    if g is not None and g[1] - g[0] > 2 * margin:     # коридор через проём
        boxes.append((C.ZONE_X[0] - C.DOOR_DEPTH + margin, C.ZONE_X[1] - margin, g[0] + margin, g[1] - margin))
    cands = [np.array([np.clip(z[0], b[0], max(b[0], b[1])), np.clip(z[1], b[2], max(b[2], b[3]))])
             for b in boxes]
    return from_zone(min(cands, key=lambda q: np.linalg.norm(q - z)))


def rect_dist(rect, p):
    """Расстояние от точки до прямоугольника (0 — внутри)."""
    u, v = rect.to_local(*p)
    return math.hypot(max(abs(u) - rect.w / 2, 0.0), max(abs(v) - rect.h / 2, 0.0))


def _rects_dist_grid(X, Y, rects):
    """Расстояние от узлов сетки до ближайшего прямоугольника."""
    D = np.full(X.shape, np.inf)
    for r in rects:
        c, s = math.cos(r.yaw), math.sin(r.yaw)
        dx, dy = X - r.cx, Y - r.cy
        u, v = c * dx + s * dy, -s * dx + c * dy
        D = np.minimum(D, np.hypot(np.maximum(np.abs(u) - r.w / 2, 0), np.maximum(np.abs(v) - r.h / 2, 0)))
    return D


def _astar(free, cost, s, g):
    H, W = free.shape
    nb = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
          (-1, -1, 1.414), (-1, 1, 1.414), (1, -1, 1.414), (1, 1, 1.414)]
    dist = {s: 0.0}
    prev = {}
    pq = [(0.0, s)]
    while pq:
        _, cur = heapq.heappop(pq)
        if cur == g:
            path = [cur]
            while cur in prev:
                cur = prev[cur]
                path.append(cur)
            return path[::-1]
        dc = dist[cur]
        for di, dj, w in nb:
            i, j = cur[0] + di, cur[1] + dj
            if 0 <= i < H and 0 <= j < W and free[i, j]:
                nd = dc + w * cost[i, j]
                if nd < dist.get((i, j), math.inf):
                    dist[(i, j)] = nd
                    prev[(i, j)] = cur
                    heapq.heappush(pq, (nd + math.hypot(i - g[0], j - g[1]), (i, j)))
    return None


def plan_path(start, goal, rects, clearance=C.TABLE_CLEARANCE, res=0.07):
    """Путь с проходом через проём строго по его оси: выходя из проёма, робот сначала
    идёт прямо до точки DOOR_GATE вглубь зоны и только потом поворачивает (иначе руки
    задевают торец стенки); входя — наоборот."""
    g = door_y()
    if g is None:
        return _plan_path(start, goal, rects, clearance, res)
    start, goal = np.asarray(start, float), np.asarray(goal, float)
    zs, zg = to_zone(start), to_zone(goal)
    gate = from_zone(np.array([C.ZONE_X[0] + C.DOOR_GATE, (g[0] + g[1]) / 2]))
    near = C.ZONE_X[0] + 0.35
    if zs[0] < near and zg[0] > C.ZONE_X[0] + C.DOOR_GATE:
        return [gate] + _plan_path(gate, goal, rects, clearance, res)
    if zg[0] < near and zs[0] > C.ZONE_X[0] + C.DOOR_GATE:
        return _plan_path(start, gate, rects, clearance, res) + [goal]
    return _plan_path(start, goal, rects, clearance, res)


def path_length(start, path):
    """Длина ломаной start -> точки пути."""
    pts = [np.asarray(start, float)[:2]] + [np.asarray(q, float)[:2] for q in path]
    return float(sum(np.linalg.norm(b - a) for a, b in zip(pts[:-1], pts[1:])))


def _plan_path(start, goal, rects, clearance=C.TABLE_CLEARANCE, res=0.07):
    """Путь start->goal в обход всех столов: A* по сетке + спрямление.
    Если коридор узкий — запас до столов постепенно уменьшается.
    Выходить за стенки зоны НЕЛЬЗЯ: путь держится не ближе ZONE_MARGIN к стенкам
    (в крайнем случае 0.22 м). Возвращает список точек."""
    start, goal = np.asarray(start, float), np.asarray(goal, float)
    if isinstance(rects, Rect):
        rects = [rects]
    rects = [r for r in (rects or []) if r is not None]
    if not rects and door_y() is None:
        return [goal]                          # зона выпуклая: прямая между точками внутри — внутри
    # всё планирование — в системе зоны (оси вдоль стенок)
    goal_s = goal
    start, goal = to_zone(start), to_zone(goal)
    rects = [Rect(*to_zone((r.cx, r.cy)), r.w, r.h, r.yaw - C.ZONE_YAW) for r in rects]
    zone_wd = lambda q: float(zone_wall_dist(q))
    x0, x1 = C.ZONE_X[0] - res - (C.DOOR_DEPTH if door_y() is not None else 0.0), C.ZONE_X[1] + res
    y0, y1 = C.ZONE_Y[0] - res, C.ZONE_Y[1] + res
    if not C.WALLS_ENABLED:                 # стенок нет: сетка вокруг старта, цели и столов
        pts = np.array([start, goal] + [(r.cx, r.cy) for r in rects])
        x0, y0 = pts.min(axis=0) - 1.5
        x1, y1 = pts.max(axis=0) + 1.5
    xs = np.arange(x0, x1 + res / 2, res)
    ys = np.arange(y0, y1 + res / 2, res)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    D = _rects_dist_grid(X, Y, rects)
    W = zone_wall_dist(np.stack([X, Y], axis=-1))
    cost = 1.0 + np.clip(0.8 - D, 0, None) * 2.0       # держаться подальше от столов
    cost = cost + np.clip(0.7 - W, 0, None) * 2.0      # ... и от стенок
    ds = min((rect_dist(r, start) for r in rects), default=9.0)
    dg = min((rect_dist(r, goal) for r in rects), default=9.0)
    ws, wg = zone_wd(start), zone_wd(goal)

    def idx(p):
        return (int(np.clip(round((p[0] - x0) / res), 0, len(xs) - 1)),
                int(np.clip(round((p[1] - y0) / res), 0, len(ys) - 1)))

    si, gi = idx(start), idx(goal)
    Rs = np.hypot(X - start[0], Y - start[1])
    Rg = np.hypot(X - goal[0], Y - goal[1])
    tries = [(cl, C.ZONE_MARGIN) for cl in (clearance, clearance - 0.1, clearance - 0.2, 0.2)]
    tries += [(0.2, 0.22)]
    for cl, wm in tries:
        free = (D >= cl) & (W >= wm)
        # старт/цель могут быть ближе к столу/стенке (робот у стола): выпускаем "коридор" от них
        free |= (D >= min(ds, cl) - 0.04) & (W >= min(ws, wm) - 0.03) & (Rs < cl + 0.25)
        free |= (D >= min(dg, cl) - 0.04) & (W >= min(wg, wm) - 0.03) & (Rg < cl + 0.25)
        free[si] = free[gi] = True
        cells = _astar(free, cost, si, gi)
        if cells is None:
            continue
        pts = [np.array([x0 + i * res, y0 + j * res]) for i, j in cells]
        pts[0], pts[-1] = start, goal

        def visible(a, b):
            n = max(2, int(np.linalg.norm(b - a) / (res / 2)))
            for t in np.linspace(0, 1, n):
                if not free[idx(a + (b - a) * t)]:
                    return False
            return True

        out, k = [], 0
        while k < len(pts) - 1:
            j = len(pts) - 1
            while j > k + 1 and not visible(pts[k], pts[j]):
                j -= 1
            out.append(pts[j])
            k = j
        out = [from_zone(q) for q in out][:-1] + [goal_s]
        return out
    return [goal_s]


# ------------------------------------------------------------------ траектории рук
class ArmTraj:
    """Плавное (min-jerk) движение рук в пространстве суставов."""

    def __init__(self, q0):
        self.q0 = np.array(q0, float)
        self.q1 = self.q0.copy()
        self.t0, self.T = 0.0, 1e-6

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


# ------------------------------------------------------------------ миссия
class Mission:
    def __init__(self, robot, log=print, kin=None):
        self.r = robot
        self.log_fn = log
        self.kin = kin or ArmKinematics(wrist_dof=C.WRIST_DOF)
        self.buf = ScanBuffer(C.CAM_SCAN_HORIZON if C.SENSOR == "camera" else C.SCAN_HORIZON)
        self.sensor = None           # источник облака вместо лидара (vision.CameraCloud)
        self.table_cand = None       # стол, найденный по ножкам (камера), (xy, число ячеек)
        self._bad_cands = []         # «столы по ножкам», у которых столешницы не оказалось
        self._cand_t = -9.0
        self.det = None
        self.det_count = 0
        self.vision = None           # VisionLocator (камера + Gemini), если включено
        self._vis_warn_t = -9.0
        self.obstacles = []          # [[Rect, число ячеек], ...] все столы в зоне
        self.corr = np.zeros(3)      # поправка позы по карте старта
        self.unstuck_until = 0.0
        self.person = None
        self.person_target = None
        self.stuck_ref = None
        self.extra_clear = 0.0
        self.person = None
        self.person_target = None
        self.map_tree = None
        self.map_pts = None
        self.last_reloc = -1.0
        self.last_detect_t = -1.0
        self.state = "WAIT"
        self.state_t = robot.now()
        self.t_start = None
        self.origin = np.array(robot.odom(), float)  # система старта = поза до старта
        C.ZONE_X, C.ZONE_Y, C.ZONE_YAW = _ZONE_DEFAULT
        self.arms_on = False
        self.traj = None
        self.path = []
        self.plan = None
        self.retries = 0
        self.stages = {}
        self.done = False
        self.success = False
        self.walk_ref = None
        self.sub = 0
        self.grasp = None
        self.handover_ref = None
        self.last_cmd = (0.0, 0.0, 0.0)
        self._seg_started = None
        self.hold = None
        self.holding = False         # протянул коробку человеку и держит её
        self.hold_i = np.zeros(3)
        self._mv_prev = None
        self._turn_anchor = None
        self._waist_cmd = 0.0
        self.reach_lean = 0.0
        self._cmd_f = np.zeros(3)
        self._v_meas = np.zeros(2)

    # ---------- утилиты ----------
    def log(self, msg):
        t = self.r.now() - self.t_start if self.t_start is not None else 0.0
        self.log_fn(f"[{t:6.2f}s] {self.state:<8} {msg}")

    def raw_pose(self):
        """Поза по одометрии в системе старта (без поправки по карте)."""
        o = np.asarray(self.r.odom(), float)
        dxy = to_local(self.origin, o[:2])
        return np.array([dxy[0], dxy[1], wrap(o[2] - self.origin[2])])

    def pose(self):
        """Поза в системе старта: одометрия + поправка по совмещению скана с картой."""
        p = self.raw_pose()
        c = self.corr
        xy = to_global(c, p[:2])
        return np.array([xy[0], xy[1], wrap(p[2] + c[2])])

    # ---------- стенки зоны ----------
    def fit_zone(self):
        """Найти стенки по облаку на старте и выровнять зону по ним."""
        if not C.ZONE_AUTOFIT:
            return
        z = fit_zone_walls(self.buf.points())
        if z is None:
            self.log(f"стенки зоны НЕ найдены — зона из config: X={C.ZONE_X}, Y={C.ZONE_Y}")
            return
        a, zx, zy, found = z
        C.ZONE_YAW, C.ZONE_X, C.ZONE_Y = a, zx, zy
        g = door_y()
        self.log(f"стенки найдены ({', '.join(found)}): поворот {math.degrees(a):+.1f}°, "
                 f"X=({zx[0]:+.2f},{zx[1]:+.2f}) Y=({zy[0]:+.2f},{zy[1]:+.2f})"
                 + (f", проём Y=({g[0]:+.2f},{g[1]:+.2f})" if g else "")
                 + f" — запас до стенок на старте: {wall_dist(np.zeros(2)):.2f} м")

    # ---------- локализация по карте старта ----------
    def build_map(self):
        """Карта = облако, снятое стоя на старте (система старта без ошибок)."""
        from scipy.spatial import cKDTree
        P = self.buf.points()
        if P is None:
            return
        P = P[(P[:, 2] > 0.10) & (P[:, 2] < 1.8), :2]
        P = np.unique(np.round(P / 0.04), axis=0) * 0.04    # прореживание 4 см
        if len(P) > 200:
            self.map_pts = P
            self.map_tree = cKDTree(P)
            self.log(f"карта старта: {len(P)} точек")

    def relocalize(self, pts_base):
        """2D ICP текущего скана к карте старта; поправляет self.corr."""
        if self.map_tree is None or len(pts_base) < 100:
            return
        Q = pts_base[(pts_base[:, 2] > 0.10) & (pts_base[:, 2] < 1.8)]
        ex = C.SELF_BOX_ARMS
        Q = Q[~((Q[:, 0] > ex[0]) & (Q[:, 0] < ex[1]) & (np.abs(Q[:, 1]) < ex[2])), :2]
        if len(Q) < 100:
            return
        p = self.pose()
        c, s_ = math.cos(p[2]), math.sin(p[2])
        R = np.array([[c, -s_], [s_, c]])
        t = p[:2].copy()
        for it in range(12):
            W = Q @ R.T + t
            dist, idx = self.map_tree.query(W, distance_upper_bound=0.25 if it < 6 else 0.12)
            ok = np.isfinite(dist)
            if ok.sum() < 80:
                return
            A, B = W[ok], self.map_pts[idx[ok]]
            ma, mb = A.mean(0), B.mean(0)
            U, _, Vt = np.linalg.svd((A - ma).T @ (B - mb))
            dR = (U @ Vt).T
            if np.linalg.det(dR) < 0:
                return
            R = dR @ R
            t = dR @ (t - ma) + mb
        frac = ok.mean()
        new = np.array([t[0], t[1], math.atan2(R[1, 0], R[0, 0])])
        dpos = np.linalg.norm(new[:2] - p[:2])
        if frac < 0.6 or dpos > 0.8 or abs(wrap(new[2] - p[2])) > math.radians(20):
            return
        # новая поправка: corr' такая, что corr' ∘ raw = new (сглаживаем)
        raw = self.raw_pose()
        cy = wrap(new[2] - raw[2])
        cc, ss = math.cos(cy), math.sin(cy)
        cxy = new[:2] - np.array([cc * raw[0] - ss * raw[1], ss * raw[0] + cc * raw[1]])
        target = np.array([cxy[0], cxy[1], cy])
        a = 0.5
        self.corr = np.r_[(1 - a) * self.corr[:2] + a * target[:2], wrap(self.corr[2] + a * wrap(cy - self.corr[2]))]

    def set_state(self, s, msg=""):
        if s != "GRASP" and hasattr(self.r, "stand_still"):
            self.r.stand_still(False)
        self.state = s
        self.state_t = self.r.now()
        self.sub = 0
        self._seg_started = None
        self.log(f"-> {s} {msg}")

    def stage(self, name):
        if name not in self.stages and self.t_start is not None:
            self.stages[name] = self.r.now() - self.t_start
            self.log(f"*** ЭТАП: {name} ({self.stages[name]:.1f} с)")

    def update_waist(self):
        """Отклон корпуса назад, пока робот несёт коробку (плавно, 0.3 рад/с).
        При захвате корпус ровный (иначе руки промахиваются мимо коробки), отклон —
        когда робот уже отошёл от стола; при передаче — снова ровно."""
        st_back = self.r.now() - self.state_t
        # у стола — не отклоняемся: отклон корпуса назад выдвигает таз вперёд, в край стола
        carrying = self.state in ("RETURN", "FIND_PERSON", "GO_PERSON") or (
            self.state == "BACKOFF" and self.sub >= 1 and st_back > 0.6) or (
            self.state == "GRASP" and C.GRASP_LEAN) or (
            self.state == "ALIGN" and self.sub >= 2 and C.GRASP_LEAN)
        want = C.WAIST_PITCH_CARRY if (self.arms_on and carrying) else 0.0
        rate = 0.2
        if (self.state == "GRASP" and getattr(self, "_lean_from", 0) <= self.sub <= getattr(self, "_lean_to", 4)
                and self.reach_lean > 0):
            want, rate = self.reach_lean, 0.25        # до подъёма коробки — наклон вперёд, дотянуться
        self._waist_cmd += float(np.clip(want - self._waist_cmd, -rate * C.CONTROL_DT, rate * C.CONTROL_DT))
        if hasattr(self.r, "set_waist_pitch"):
            self.r.set_waist_pitch(self._waist_cmd)

    def move(self, vx, vy, wz):
        """Команда скорости (в осях робота) с предохранителем стенок: если центр
        робота ближе WALL_GUARD к стенке, составляющая скорости к ней обнуляется,
        а за линией — разворачивается внутрь."""
        p = self.pose()
        pz = to_zone(p[:2])                         # в системе зоны оси идут вдоль стенок
        th = p[2] - C.ZONE_YAW
        # фактическая скорость (робот может сноситься сам: руки с коробкой вперёд, поворот)
        now = self.r.now()
        if self._mv_prev is not None and now - self._mv_prev[0] > 1e-3:
            vm = (pz - self._mv_prev[1]) / (now - self._mv_prev[0])
            self._v_meas = 0.8 * self._v_meas + 0.2 * vm
        self._mv_prev = (now, pz.copy())
        c, s = math.cos(th), math.sin(th)
        vw = np.array([c * vx - s * vy, s * vx + c * vy])
        guarded = False
        xlo, (ylo, yhi) = C.ZONE_X[0], C.ZONE_Y
        yguard = xguard = C.WALL_GUARD
        g = door_y()
        if g is not None:
            # в коридоре проёма ближней стенки нет — граница дальше (DOOR_DEPTH)
            if g[0] + C.DOOR_SIDE <= pz[1] <= g[1] - C.DOOR_SIDE:
                xlo = C.ZONE_X[0] - C.DOOR_DEPTH
                xguard = C.DOOR_LINE_GUARD   # за линией стенки нет — граница условная
            # за линией ближней стенки — бока проёма
            if pz[0] < C.ZONE_X[0]:
                ylo, yhi = max(ylo, g[0]), min(yhi, g[1])
                yguard = C.DOOR_SIDE        # бока проёма — торцы стенок, а не стенка вдоль пути
        walls = ((0, xlo, C.ZONE_X[1], xguard, C.WALL_GUARD),
                 (1, ylo, yhi, yguard, yguard)) if C.WALLS_ENABLED else ()
        for axis, lo, hi, g_lo, g_hi in walls:
            for d, sgn, guard in ((pz[axis] - lo, -1.0, g_lo), (hi - pz[axis], 1.0, g_hi)):
                toward = sgn * vw[axis]                 # >0 — движение к этой стенке
                # к стенке — не быстрее, чем успеем остановиться (робот проходит ~0.2 м после стопа)
                vmax = max(0.0, C.WALL_SLOW_K * (d - guard))
                if toward > vmax:
                    vw[axis] = sgn * vmax
                    guarded = guarded or d < guard + 0.1
                # реально едем к стенке быстрее допустимого — тормозим командой в обратную сторону
                over = sgn * self._v_meas[axis] - vmax - 0.05
                if d < guard + 0.5 and over > 0:
                    vw[axis] = sgn * min(sgn * vw[axis], vmax) - sgn * min(0.4, 1.5 * over)
                    guarded = True
                # уже в опасной полосе — мягко отталкиваем внутрь
                if d < guard:
                    vw[axis] = -sgn * min(0.15, 0.10 + 1.0 * (guard - d))
                    guarded = True
        # торцы ближней стенки у проёма — углы, которых нет в проверке по осям
        if g is not None:
            for cy in (g[0],) + ((g[1],) if g[1] < C.ZONE_Y[1] - 0.01 else ()):
                if C.WALLS_ENABLED:
                    guarded |= self._guard_point(pz, vw, np.array([C.ZONE_X[0], cy]), C.CORNER_GUARD)
        # столы — на переходах (у стола при захвате к нему подходят намеренно)
        if C.TABLE_GUARD_ENABLED and self.state in ("GOTO", "RETURN", "GO_PERSON", "SEARCH", "FIND_PERSON", "BACKOFF"):
            for r in self.obstacle_rects():
                u, v = r.to_local(*p[:2])
                cu = float(np.clip(u, -r.w / 2, r.w / 2))
                cv = float(np.clip(v, -r.h / 2, r.h / 2))
                cr, sr = math.cos(r.yaw), math.sin(r.yaw)
                q = np.array([r.cx + cr * cu - sr * cv, r.cy + sr * cu + cr * cv])
                guarded |= self._guard_point(pz, vw, to_zone(q), C.TABLE_GUARD, soft=True)
        if guarded:
            vx, vy = c * vw[0] + s * vw[1], -s * vw[0] + c * vw[1]
            if not getattr(self, "_wall_warned", False):
                self.log(f"предохранитель: стенка рядом ({p[0]:+.2f},{p[1]:+.2f}) — скорость к ней обнулена")
                self._wall_warned = True
        else:
            self._wall_warned = False
        # сглаживание: без рывков команды (каждый рывок раскачивает корпус)
        a = min(1.0, C.CONTROL_DT / C.CMD_SMOOTH_T) if C.CMD_SMOOTH_T > 0 else 1.0
        self._cmd_f += a * (np.array([vx, vy, wz]) - self._cmd_f)
        vx, vy, wz = (float(v) for v in self._cmd_f)
        self.last_cmd = (vx, vy, wz)
        self.r.move(vx, vy, wz)

    def arms(self, q=None, T=1.0):
        """Начать движение рук к q за T секунд (q=None — отдать руки контроллеру)."""
        now = self.r.now()
        if q is None:
            self.arms_on = False
            self.r.set_arms(None)
            return
        if not self.arms_on:
            self.traj = ArmTraj(self.r.arm_state())
            self.arms_on = True
        self.traj.go(now, q, T)

    def arms_done(self):
        return self.traj is None or self.traj.done(self.r.now())

    def palms_measured(self):
        return self.kin.palms(self.r.arm_state())

    # ---------- восприятие ----------
    def drop_own_arms(self, P, r=C.SELF_ARM_R):
        """Камера видит свои руки (когда они подняты — на высоте коробки): точки ближе r к
        отрезкам рук убираем до буфера — иначе старые кадры рук остаются в мире «коробкой»."""
        try:
            segs = self.kin.arm_segments(self.r.arm_state(), self.r.waist_state())
        except Exception:
            return P
        h = self.r.pelvis_height() if hasattr(self.r, "pelvis_height") else C.PELVIS_HEIGHT
        keep = np.ones(len(P), bool)
        for a, b in segs:
            a = a + [0, 0, h]
            b = b + [0, 0, h]
            ab = b - a
            t = np.clip((P - a) @ ab / max(ab @ ab, 1e-9), 0.0, 1.0)
            keep &= np.linalg.norm(P - (a + t[:, None] * ab), axis=1) > r
        return P[keep]

    def perceive(self):
        L = self.sensor() if self.sensor is not None else self.r.lidar()
        if L is None:
            return
        pts, stamp = L
        now = self.r.now()
        if (C.RELOCALIZE and self.t_start is not None and now - self.last_reloc > 0.3
                and self.state not in ("GRASP", "DONE") and self.sensor is None):
            self.last_reloc = now
            self.relocalize(pts)
        if self.sensor is not None and len(pts):
            pts = self.drop_own_arms(pts)
        self.buf.add(stamp, pts, self.pose())
        if now - self.last_detect_t < 0.2:
            return
        self.last_detect_t = now
        excl = C.SELF_BOX_ARMS if self.arms_on else C.SELF_BOX
        obs = []
        pts_d = self.buf.points()
        if (self.sensor is not None and self.det is not None and self.state in ("GOTO", "ALIGN")
                and np.linalg.norm(self.det.box[:2] - self.pose()[:2]) < C.CAM_NEAR_DIST):
            # вблизи — только свежие кадры: одометрия без привязки к стенкам плывёт,
            # и старые кадры сдвигают коробку относительно робота
            pts_d = self.buf.points(C.CAM_NEAR_HORIZON)
        d = detect(pts_d, self.pose(), exclude=excl, obstacles=obs)
        self.remember_obstacles(obs)
        d = self.fuse_vision(d, now)
        if d is None and self.sensor is not None and now - self._cand_t > 0.5 and self.state in (
                "WAIT", "SEARCH"):
            # камера: стол издалека — по ножкам (столешница видна только вблизи)
            self._cand_t = now
            c = find_table_candidate(self.buf.points(), self.pose()[:2])
            if c is not None and any(np.linalg.norm(c[0] - b) < 0.5 for b in self._bad_cands):
                c = None                 # здесь уже смотрели: столешницы нет (человек, стойка)
            if c is not None and (self.table_cand is None or c[1] >= 0.7 * self.table_cand[1]
                                  or np.linalg.norm(c[0] - self.table_cand[0]) < 0.5):
                if self.table_cand is None:
                    self.log(f"[камера] похоже на стол (ножки) в ({c[0][0]:+.2f},{c[0][1]:+.2f})")
                self.table_cand = c
        if d is None:
            return
        # ложные «столы» (стол склеился с соседними предметами) — не верим
        if max(d.table.w, d.table.h) > C.TABLE_MAX_SIZE:
            return
        # после старта держимся за найденную коробку: не перескакиваем на другие предметы
        ref = self.det.box if self.det is not None else getattr(self, "_lock_box", None)
        if (C.LOCK_TARGET and self.t_start is not None and ref is not None
                and np.linalg.norm(d.box[:2] - ref[:2]) > C.LOCK_TARGET_DIST):
            return
        if self.det is not None and np.linalg.norm(d.box[:2] - self.det.box[:2]) < 0.30:
            a = 0.35  # сглаживание
            d.box = (1 - a) * self.det.box + a * d.box
            self.det_count += 1
        else:
            self.det_count = 1
        self.det = d
        if self.t_start is not None:
            self._lock_box = d.box.copy()

    def fuse_vision(self, d, now):
        """Камера+Gemini: лидарное обнаружение принимается, если оно там же, где коробку
        видит камера; лидар не видит — идём на координаты от камеры (пока не подойдём
        настолько, что лидар увидит стол)."""
        if self.vision is None or self.state not in ("WAIT", "SEARCH", "GOTO", "ALIGN"):
            return d
        v = self.vision.latest()
        if v is None or now - v["t"] > C.VISION_MAX_AGE:
            return d
        if d is not None and np.linalg.norm(d.box[:2] - v["xy"]) > C.VISION_MATCH:
            if now - self._vis_warn_t > 3.0:
                self._vis_warn_t = now
                self.log(f"лидар видит коробку в ({d.box[0]:+.2f},{d.box[1]:+.2f}), камера — в "
                         f"({v['xy'][0]:+.2f},{v['xy'][1]:+.2f}): беру по камере")
            d = None
        if d is not None and not getattr(d, "from_vision", False) and v.get("how") == "opencv":
            # вблизи камера с глубиной точна (2-4 см): усредняем с лидаром
            d.box = d.box.copy()
            d.box[:2] = 0.5 * d.box[:2] + 0.5 * v["xy"]
        if d is None and self.state in ("WAIT", "SEARCH", "GOTO", "ALIGN") and (
                self.det is None or getattr(self.det, "from_vision", False)):
            p = self.pose()
            a = math.atan2(v["xy"][1] - p[1], v["xy"][0] - p[0])
            z = v["z"]
            d = Detection(box=np.array([v["xy"][0], v["xy"][1], z]), box_yaw=a, box_size=(0.24, 0.24),
                          box_top=z + C.BOX_SIZE[2] / 2, table_z=z - C.BOX_SIZE[2] / 2,
                          # стол камера не меряет: считаем, что коробка у ближнего края
                          # (иначе стол «с коробкой в центре» не пускает подойти ближе 0.57 м)
                          table=Rect(v["xy"][0] + C.VISION_EDGE_SHIFT * math.cos(a),
                                     v["xy"][1] + C.VISION_EDGE_SHIFT * math.sin(a),
                                     C.TABLE_SIZE[0], C.TABLE_SIZE[1], a),
                          n_table=0, n_box=0)
            d.from_vision = True
        return d

    def remember_obstacles(self, obs):
        """Память столов/препятствий: каждый храним по самому полному виду
        (вблизи часть столешницы закрыта руками и корпусом)."""
        for rect, n in obs:
            if max(rect.w, rect.h) < 0.15:
                continue
            for item in self.obstacles:
                r0 = item[0]
                # тот же объект: центры близко или прямоугольники перекрываются
                if (math.hypot(rect.cx - r0.cx, rect.cy - r0.cy) < 0.5
                        or rect_dist(r0, (rect.cx, rect.cy)) < 0.1 or rect_dist(rect, (r0.cx, r0.cy)) < 0.1):
                    if n >= item[1]:
                        item[0], item[1] = rect, n
                    break
            else:
                self.obstacles.append([rect, n])

    def obstacle_rects(self):
        return [r for r, _ in self.obstacles]

    def target_table(self, det):
        """Стол, на котором стоит коробка (из памяти — самый полный вид)."""
        best = None
        for r, n in self.obstacles:
            if max(r.w, r.h) > C.TABLE_MAX_SIZE:     # стенка/склейка, а не стол
                continue
            dd = rect_dist(r, det.box[:2])
            if dd < 0.05 and (best is None or n > best[1]):
                best = (r, n)
        return best[0] if best is not None else det.table

    # ---------- планирование подхода ----------
    @staticmethod
    def leg_shift(rect, sp, n):
        """Ножки стола (у углов) не должны попасть под колени/стопы робота, стоящего в sp
        лицом против n. Возвращает (боковой сдвиг точки стояния, остаточное перекрытие, м)."""
        tvec = np.array([-n[1], n[0]])
        inset = C.TABLE_LEG_INSET
        if C.STOP_IN_FRONT:
            # "ровно перед коробкой": вбок не сдвигаемся, ножки стола — только в штраф
            legs0 = Rect(rect.cx, rect.cy, max(rect.w - 2 * inset, 0.0), max(rect.h - 2 * inset, 0.0), rect.yaw).corners()
            over = 0.0
            for L in legs0:
                dd = L - sp
                fwd, lat = float(np.dot(dd, -n)), float(np.dot(dd, tvec))
                if -0.15 < fwd < 0.45:
                    over = max(over, 0.12 - abs(lat))
            return 0.0, over
        legs = Rect(rect.cx, rect.cy, max(rect.w - 2 * inset, 0.0), max(rect.h - 2 * inset, 0.0), rect.yaw).corners()
        shift = 0.0
        for _ in range(2):
            worst = 0.0
            for L in legs:
                d = L - (sp + tvec * shift)
                fwd, lat = float(np.dot(d, -n)), float(np.dot(d, tvec))
                if -0.15 < fwd < 0.45 and abs(lat) < C.LEG_CLEAR:
                    need = (lat - math.copysign(C.LEG_CLEAR, lat)) if abs(lat) > 1e-3 else C.LEG_CLEAR
                    if abs(need) > abs(worst):
                        worst = need
            if worst == 0.0:
                break
            shift = float(np.clip(shift + worst, -C.LEG_SHIFT_MAX, C.LEG_SHIFT_MAX))
        over = 0.0
        for L in legs:
            d = L - (sp + tvec * shift)
            fwd, lat = float(np.dot(d, -n)), float(np.dot(d, tvec))
            if -0.15 < fwd < 0.45:
                over = max(over, C.LEG_CLEAR - abs(lat))
        return shift, over

    def plan_approach(self, det, prefer=None, prefer_bonus=0.6):
        """Где встать, чтобы коробка оказалась перед тазом на GRASP_BOX_X.
        Перебираем 4 стороны коробки; выбираем ту, где край стола ближе всего
        (иначе не дотянуться), а при равенстве — ближе к роботу."""
        c = det.box[:2]
        rect = self.target_table(det)
        others = [r for r in self.obstacle_rects()
                  if rect_dist(r, c) > 0.10 and math.hypot(r.cx - rect.cx, r.cy - rect.cy) > 0.3]
        pose = self.pose()
        here = pose[:2]
        rects_all = self.obstacle_rects()
        back = self.turn_spot()
        if back is None:
            back = np.asarray(C.PERSON_HINT if C.PERSON_HINT is not None else (0.0, 0.0), float)
        best = None
        # кандидаты: 4 грани коробки; плюс перпендикуляры к краям стола, если коробка
        # повёрнута относительно стола (иначе подход по диагонали — к углу и ножке)
        cands = [(det.box_yaw + k * math.pi / 2, k, 0.0) for k in range(4)]
        dyaw = wrap(det.box_yaw - rect.yaw)
        dyaw = (dyaw + math.pi / 4) % (math.pi / 2) - math.pi / 4
        if abs(dyaw) > math.radians(8):
            cands += [(rect.yaw + k * math.pi / 2, (k + (1 if dyaw > 0 else 0)) % 4, abs(dyaw))
                      for k in range(4)]
        for a, k, skew in cands:
            n = np.array([math.cos(a), math.sin(a)])
            u, v = rect.to_local(*c)
            ca, sa = math.cos(rect.yaw), math.sin(rect.yaw)
            nu, nv = ca * n[0] + sa * n[1], -sa * n[0] + ca * n[1]
            # расстояние от центра коробки до края стола по направлению n
            t_edge = math.inf
            for p, dpos, lim in ((u, nu, rect.w / 2), (v, nv, rect.h / 2)):
                if abs(dpos) > 1e-6:
                    t = ((lim if dpos > 0 else -lim) - p) / dpos
                    t_edge = min(t_edge, max(t, 0.0))
            stand = max(C.GRASP_BOX_X, t_edge + (C.STOP_EDGE_MIN if C.STOP_IN_FRONT else C.STAND_EDGE_MIN))
            if C.GRASP_EDGE_DIST is not None and not C.STOP_IN_FRONT:
                stand = t_edge + C.GRASP_EDGE_DIST      # встать дальше от стола, дотянуться наклоном
            excess = stand - C.GRASP_BOX_X
            sp = c + n * stand
            cost = excess * 10
            # оптимальный путь: время всей дороги — туда в обход столов (A*), повороты,
            # и обратно с коробкой до точки разворота
            pp0 = c + n * (stand + C.PRE_STANDOFF)
            if C.APPROACH_PATH_COST:
                l_go = path_length(here, plan_path(here, pp0, rects_all, C.TABLE_CLEARANCE)) + C.PRE_STANDOFF
                l_back = path_length(sp, plan_path(sp + n * 0.3, back, rects_all, C.TABLE_CLEARANCE)) + 0.3
                yaw_s = math.atan2(-n[1], -n[0])
                turn = abs(wrap(math.atan2(pp0[1] - here[1], pp0[0] - here[0]) - pose[2])) +                     abs(wrap(yaw_s - math.atan2(pp0[1] - here[1], pp0[0] - here[0])))
                t_est = l_go / C.WALK_SPEED + l_back / C.CARRY_SPEED + turn / C.TURN_RATE
                cost += C.APPROACH_TIME_W * t_est
            else:
                cost += 0.15 * float(np.linalg.norm(sp - here))
            # ножка стола у колен — сдвигаемся вбок; если не помогает — штраф
            lsh, lover = self.leg_shift(rect, sp, n)
            cost += 2.0 * abs(lsh) + 50.0 * lover
            # сторона загорожена соседним столом — туда не встать
            pp = c + n * (stand + C.PRE_STANDOFF)
            if others:
                if min(rect_dist(r, sp) for r in others) < 0.35:      # на месте захвата не встать
                    cost += 100
                # точка подготовки близко к соседу — плавный штраф (без перескоков на пороге)
                cost += 10.0 * max(0.0, 0.35 - min(rect_dist(r, pp) for r in others))
            # стенки зоны: встать у стола можно только внутри, не ближе ZONE_MARGIN
            # (точка подхода pre потом подтягивается внутрь; штраф плавный — без метаний)
            if wall_dist(sp) < C.ZONE_MARGIN - 0.05:
                cost += 200
            cost += 4.0 * max(0.0, C.ZONE_MARGIN - wall_dist(pp))
            # гистерезис: не перескакивать на другую сторону стола на ходу
            if prefer is not None and float(np.dot(n, prefer)) > 0.9:
                cost -= prefer_bonus
            cost += 3.0 * skew                     # хват повёрнутой коробки — чуть хуже
            # без обходов стола: только сторона, обращённая к роботу (на площадке обход
            # уводил робота в стенку — стенки зоны лидар находит неточно)
            if C.NEAR_SIDE_ONLY:
                to_robot = here - c
                nr = float(np.linalg.norm(to_robot))
                if nr > 1e-6 and float(np.dot(n, to_robot / nr)) < C.NEAR_SIDE_COS:
                    cost += 500.0
            if best is None or cost < best[0]:
                width = det.box_size[1] if k % 2 == 0 else det.box_size[0]
                best = (cost, n, stand, excess, width, skew, t_edge)
        _, n, stand, excess, width, skew, t_edge = best
        width = 0.20 if width < 0.215 else C.BOX_SIZE[0]
        if skew > 0:   # ширина коробки поперёк робота, если она повёрнута
            width = width * (math.cos(skew) + math.sin(skew))
        yaw = math.atan2(-n[1], -n[0])
        lsh, _ = self.leg_shift(rect, c + n * stand, n)
        tvec = np.array([-n[1], n[0]])
        sp = c + n * stand + tvec * lsh
        pre = c + n * (stand + C.PRE_STANDOFF) + tvec * lsh
        if wall_dist(pre) < C.ZONE_MARGIN:          # точку подхода — внутрь зоны
            pre = clamp_zone(pre)
        return dict(stand=np.array([sp[0], sp[1], yaw]), pre=np.array([pre[0], pre[1], yaw]),
                    excess=excess, width=width, normal=n, table=rect, box=det.box.copy(), edge=t_edge,
                    table_z=det.table_z)

    # ---------- движение ----------
    @staticmethod
    def _guard_point(pz, vw, q, guard, soft=False):
        """Ограничить скорость vw (система зоны, меняется на месте) в сторону точки q:
        не быстрее WALL_SLOW_K*(d - guard); ближе guard — отталкивание
        (soft — только запрет движения к точке). Возвращает True, если вмешался."""
        r = pz - q
        d = float(np.linalg.norm(r))
        if d < 1e-6 or d > guard + 0.6:
            return False
        n = r / d
        toward = -float(np.dot(vw, n))
        vmax = max(0.0, C.WALL_SLOW_K * (d - guard))
        hit = False
        if toward > vmax:
            vw += n * (toward - vmax)
            hit = d < guard + 0.1
        if d < guard and not soft:
            vw += n * min(0.15, 0.10 + 1.0 * (guard - d))
            hit = True
        return hit

    def turn_in_place(self, wz):
        """Поворот на месте с удержанием точки: с коробкой в руках поворот сам по себе
        сносит робота вбок (до 0.2 м/с) — подруливаем обратно к точке начала поворота."""
        now = self.r.now()
        p = self.pose()
        if self._turn_anchor is None or now - self._turn_anchor[1] > 0.3:
            self._turn_anchor = [p[:2].copy(), now]
        self._turn_anchor[1] = now
        e = to_local(p, self._turn_anchor[0])
        vx = float(np.clip(C.HOLD_KP * e[0], -0.3, 0.3)) if abs(e[0]) > 0.03 else 0.0
        vy = float(np.clip(C.HOLD_KP * e[1], -0.25, 0.25)) if abs(e[1]) > 0.03 else 0.0
        self.move(vx, vy, float(np.clip(wz, -self.turn_rate(), self.turn_rate())))

    def turn_rate(self):
        """С коробкой в руках поворачиваем медленнее: на резком повороте она выскальзывает."""
        return C.CARRY_TURN_RATE if self.state in ("RETURN", "FIND_PERSON", "GO_PERSON") else C.TURN_RATE

    def drive_to(self, goal, speed, tol, last=True):
        p = self.pose()
        d = goal[:2] - p[:2]
        dist = float(np.linalg.norm(d))
        if dist < tol:
            return True
        bearing = wrap(math.atan2(d[1], d[0]) - p[2])
        if last and dist < C.SIDESTEP_DIST:
            # у самой цели не разворачиваемся (с коробкой поворот на месте даёт снос
            # и робот кружит вокруг точки) — подходим приставными шагами
            e = to_local(p, goal[:2])
            vx = float(np.clip(1.5 * e[0], -0.3, 0.4))
            vy = float(np.clip(1.5 * e[1], -0.25, 0.25))
            k = max(1.0, C.MIN_VX * 0.8 / max(math.hypot(vx, vy), 1e-6))
            self.move(vx * k, vy * k, 0.0)
            return False
        wz = float(np.clip(2.0 * bearing, -self.turn_rate(), self.turn_rate()))
        if abs(bearing) > 0.6:
            self.turn_in_place(wz)
            return False
        else:
            v = speed if not last else min(speed, 0.9 * dist + C.MIN_VX)
            vx = max(v, C.MIN_VX) * max(math.cos(bearing), 0.0)
        self.move(vx, 0.0, wz)
        return False

    def follow_path(self, speed, tol):
        now = self.r.now()
        p = self.pose()
        # --- выход из застревания: упёрлись (в стол), команда есть, движения нет ---
        if self.unstuck_until > now:
            self.move(-C.BACK_SPEED, 0.0, 0.0)
            return False
        if self.unstuck_until > 0:      # отступили — перестраиваем путь с бóльшим запасом
            self.unstuck_until = 0.0
            self.extra_clear = min(self.extra_clear + 0.1, 0.25)
            goal = self.path[-1] if self.path else p[:2]
            self.path = plan_path(p[:2], goal, self.obstacle_rects(), C.TABLE_CLEARANCE + self.extra_clear)
            self.log(f"перестроен путь после застревания: {[tuple(np.round(q, 2)) for q in self.path]}")
        if self.last_cmd[0] > 0.2:
            if self.stuck_ref is None:
                self.stuck_ref = (now, p[:2].copy())
            elif now - self.stuck_ref[0] > 2.5:
                if np.linalg.norm(p[:2] - self.stuck_ref[1]) < 0.12:
                    self.log("застрял (нет движения при команде вперёд) — отхожу назад")
                    self.unstuck_until = now + 1.3
                    self.stuck_ref = None
                    self.move(-C.BACK_SPEED, 0.0, 0.0)
                    return False
                self.stuck_ref = (now, p[:2].copy())
        else:
            self.stuck_ref = None
        while len(self.path) > 1 and np.linalg.norm(self.path[0] - p[:2]) < max(tol, 0.25):
            self.path.pop(0)
        if not self.path:
            return True
        last = len(self.path) == 1
        if self.drive_to(self.path[0], speed, tol if last else 0.25, last=last):
            if last:
                self.path = []
                return True
        return False

    def align_to(self, goal, tol_xy=C.ALIGN_TOL_XY, tol_yaw=C.ALIGN_TOL_YAW, kx=1.2, vx_max=0.3):
        p = self.pose()
        e = to_local(p, goal[:2])
        eyaw = wrap(goal[2] - p[2])
        if abs(e[0]) < tol_xy and abs(e[1]) < tol_xy and abs(eyaw) < tol_yaw:
            self.move(0, 0, 0)
            return True

        def sat(v, k, lim, tol, vmin):
            u = float(np.clip(k * v, -lim, lim))
            if abs(v) > tol and abs(u) < vmin:
                u = math.copysign(vmin, v)
            return u if abs(v) > tol * 0.5 else 0.0

        # вперёд-назад медленнее MIN_VX робот не шагает (стоит в 10-15 см от цели)
        vx = sat(e[0], kx, vx_max, tol_xy, C.MIN_VX)
        vy = sat(e[1], 1.2, 0.25, tol_xy, C.MIN_VX * 0.6)
        wz = float(np.clip(2.0 * eyaw, -0.6, 0.6)) if abs(eyaw) > tol_yaw * 0.5 else 0.0
        self.move(vx, vy, wz)
        return False

    # ---------- руки ----------
    def grasp_targets(self, rel_box, width, pelvis_h):
        """Точки ладоней (в системе таза) для фаз захвата."""
        bx, by = rel_box[0], rel_box[1]
        zc = rel_box[2] - pelvis_h
        hw = width / 2
        zt = zc + C.GRASP_Z_UP  # чуть выше центра коробки: запястья не задевают столешницу
        if getattr(self, "_drag", 0.0) > 0:
            zt = zc + C.DRAG_Z_UP   # подтягиваем за середину по высоте — иначе коробка опрокидывается
        carry_x, carry_z = C.CARRY_POS
        offer_x, offer_z = C.OFFER_POS
        y_open = hw + C.OPEN_MARGIN
        y_sq = hw - C.SQUEEZE
        P = {
            "ready": (bx - 0.14, by, y_open + 0.03, zt + 0.04),
            "open": (bx, by, y_open, zt),
            "squeeze": (bx, by, y_sq, zt),
            "lift": (bx - 0.02, by, y_sq, zt + C.LIFT),
            # подтянуть по столу (не отрывая) и отпустить
            "drag": (bx - getattr(self, "_drag", 0.0), by, y_sq, zt + 0.005),
            "release2": (bx - getattr(self, "_drag", 0.0) - 0.02, by, y_open, zt + 0.01),
            "carry": (carry_x, 0.0, y_sq, carry_z),
            "offer": (offer_x, 0.0, y_sq, offer_z),
            "release": (offer_x, 0.0, hw + 0.08, offer_z),
        }
        out = {}
        q = None
        for name in ("ready", "open", "squeeze", "lift", "drag", "release2", "carry", "offer", "release"):
            x, yc, yo, z = P[name]
            tl, tr = [x, yc + yo, z], [x, yc - yo, z]
            q, err = self.kin.ik(tl, tr, q_init=q)
            out[name] = (q.copy(), err, (tl, tr))
        return out

    def arm_goal(self, name):
        """Углы рук для фазы name с учётом текущего наклона корпуса (IMU + талия):
        когда руки вынесены вперёд, корпус наклоняется на ~10°, и без поправки
        ладони опускаются на ~10 см (задевают столешницу)."""
        q0, _, (tl, tr) = self.grasp[name]
        if not C.ARM_TILT_COMP:
            return q0
        roll, pitch = self.r.tilt()
        self.kin.set_base(roll, pitch, self.r.waist_state())
        q, _ = self.kin.ik(tl, tr, q_init=q0)
        self.kin.set_base()
        return q

    def hand_closure(self, width):
        """0 — ладони упёрлись в стенки коробки, 1 — сомкнулись до цели (коробки нет)."""
        pl, pr = self.palms_measured()
        sep = pl[1] - pr[1]
        return (width - sep) / (2 * C.SQUEEZE)

    # ---------- главный шаг ----------
    def start(self):
        self.t_start = self.r.now()
        self._lock_box = self.det.box.copy() if self.det is not None else None
        self.log("СТАРТ")
        self.fit_zone()
        self.build_map()
        self.walk_ref = self.pose()[:2].copy()
        self.set_state("GOTO" if self.det is not None else "SEARCH")
        if self.det is not None:
            self.stage("обнаружение коробки")
            self.plan = self.plan_approach(self.det)
            self.path = plan_path(self.pose()[:2], self.plan["pre"][:2], self.obstacle_rects(), C.TABLE_CLEARANCE + self.extra_clear)

    def tick(self):
        """Вызывается каждые CONTROL_DT секунд."""
        self.perceive()
        self.update_waist()
        now = self.r.now()
        st = now - self.state_t
        if self.walk_ref is not None and "автономная ходьба" not in self.stages:
            if np.linalg.norm(self.pose()[:2] - self.walk_ref) > 0.3:
                self.stage("автономная ходьба")
        if self.t_start is not None and now - self.t_start > C.MISSION_TIMEOUT and not self.done:
            self.log("ТАЙМАУТ миссии")
            self.finish(False)
        getattr(self, "_" + self.state.lower())(st)
        if self.arms_on and self.traj is not None:
            q = self.traj.at(now)
            tau = self.kin.gravity(q) * C.ARM_GRAVITY_COMP
            self.r.set_arms(q, tau)

    def finish(self, ok):
        self.move(0, 0, 0)
        self.done = True
        self.success = ok
        self.state = "DONE"

    # ---------- состояния ----------
    def _wait(self, st):
        self.move(0, 0, 0)

    def _done(self, st):
        if getattr(self, "holding", False):
            if self.hold is None:
                self.start_hold()
            self.hold_position()      # стоим на месте с коробкой в руках
            return
        self.move(0, 0, 0)

    def _search(self, st):
        if self.sensor is not None and not (self.det is not None and self.det_count >= 2):
            self._search_cam(st)
            return
        if self.det is not None and self.det_count >= 2:
            self.stage("обнаружение коробки")
            self.plan = self.plan_approach(self.det)
            self.path = plan_path(self.pose()[:2], self.plan["pre"][:2], self.obstacle_rects(), C.TABLE_CLEARANCE + self.extra_clear)
            self.set_state("GOTO", f"коробка ({self.det.box[0]:+.2f},{self.det.box[1]:+.2f}), стол z={self.det.table_z:.2f}")
            return
        # 1) медленный поворот на месте (корпус/кран могут закрывать часть обзора);
        # 2) затем идём к центру зоны и повторяем
        if st < 7.0:
            self.move(0, 0, 0.6)
        elif st < 14.0:
            cx, cy = from_zone(np.array([(C.ZONE_X[0] + C.ZONE_X[1]) / 2,
                                         (C.ZONE_Y[0] + C.ZONE_Y[1]) / 2]))
            if self.drive_to(np.array([cx, cy]), C.WALK_SPEED * 0.7, 0.3):
                self.move(0, 0, 0.6)
        else:
            self.state_t = self.r.now()

    def _search_cam(self, st):
        """Поиск камерой: 0 — поворот на месте, пока не увидим стол (по ножкам) или не
        обернёмся; 1-2 — к точке в TABLE_VIEW_DIST от стола, лицом к нему; 3 — осмотр
        столешницы поворотами ±35°; не нашли коробку — снова осмотр с текущего места."""
        p = self.pose()
        if self.sub == 0:
            # поворот вправо (зона почти вся справа от старта), считаем пройденный угол
            if st < C.CONTROL_DT * 1.5 or getattr(self, "_scan_prev", None) is None:
                self._scan_prev, self._scan_turned = p[2], 0.0
            self._scan_turned += abs(wrap(p[2] - self._scan_prev))
            self._scan_prev = p[2]
            if self.table_cand is not None and st > 1.0:
                self.sub = 1
                self._scan_prev = None
            elif self._scan_turned < 2 * math.pi + 0.3 and st < 40.0:
                self.turn_in_place(-C.CAM_SCAN_RATE)
                return
            else:
                # стола не видно — к центру зоны и снова осмотр
                c = from_zone(np.array([(C.ZONE_X[0] + C.ZONE_X[1]) / 2, (C.ZONE_Y[0] + C.ZONE_Y[1]) / 2]))
                self._scan_prev = None
                if np.linalg.norm(c - p[:2]) < 0.4:
                    self.state_t = self.r.now()
                    return
                self.log("стол не виден — иду к центру зоны осмотреться")
                self.path = plan_path(p[:2], c, self.obstacle_rects(), C.TABLE_CLEARANCE)
                self.view_target = None
                self.sub = 2
                return
        if self.sub == 1:
            tc = self.table_cand[0]
            d = tc - p[:2]
            dist = float(np.linalg.norm(d))
            # повторный осмотр — с другой стороны стола (обходим его по кругу)
            k = getattr(self, "_view_k", 0)
            base = math.atan2(-d[1], -d[0])
            r = min(C.TABLE_VIEW_DIST, dist)
            v = None
            for da in [0.0, 0.9, -0.9, 1.8, -1.8][k % 5:] + [0.0, 0.9, -0.9, 1.8, -1.8][:k % 5]:
                q = tc + r * np.array([math.cos(base + da), math.sin(base + da)])
                if in_zone(q[None], C.ZONE_MARGIN)[0]:
                    v = q
                    break
            v = clamp_zone(tc - d / max(dist, 1e-6) * r) if v is None else v
            self.view_target = tc
            self.path = plan_path(p[:2], v, self.obstacle_rects(), C.TABLE_CLEARANCE)
            self.log(f"иду к столу: точка осмотра ({v[0]:+.2f},{v[1]:+.2f})")
            self.sub = 2
            self.sub_t = self.r.now()
            return
        if self.sub == 2:
            # по пути уточняем положение стола
            if self.view_target is not None and self.table_cand is not None and \
                    np.linalg.norm(self.table_cand[0] - self.view_target) > C.TABLE_REPLAN and \
                    self.r.now() - self.sub_t > 1.0:
                self.sub = 1
                return
            if not self.follow_path(C.WALK_SPEED * 0.7, 0.15):
                return
            self.move(0, 0, 0)
            self.sub = 3
            self.sub_t = self.r.now()
            return
        if self.sub == 3:
            # при осмотре оценка стола заметно уточнилась — один раз переходим в новую точку
            if (self.view_target is not None and self.table_cand is not None and self.r.now() - self.sub_t > 1.0
                    and np.linalg.norm(self.table_cand[0] - self.view_target) > C.TABLE_REPLAN
                    and not getattr(self, "_view_moved", False)):
                self._view_moved = True
                self.sub = 1
                return
            tgt = self.view_target if self.view_target is not None else p[:2] + np.array([math.cos(p[2]), math.sin(p[2])])
            base = math.atan2(tgt[1] - p[1], tgt[0] - p[0])
            t = self.r.now() - self.sub_t
            # лицом к столу, потом медленно вправо-влево
            a = base + (0.0 if t < 2.0 else math.radians(35) * math.sin((t - 2.0) * 0.8))
            e = wrap(a - p[2])
            self.turn_in_place(float(np.clip(1.5 * e, -C.CAM_SCAN_RATE, C.CAM_SCAN_RATE)))
            if t > 10.0:
                self._view_moved = False
                tc = self.table_cand[0] if self.table_cand is not None else None
                if tc is not None and not any(rect_dist(r, tc) < 0.4 for r in self.obstacle_rects()):
                    # подошли, а столешницы не видно — это не стол (ноги человека и т.п.)
                    self._bad_cands.append(np.array(tc, float))
                    self.log(f"в ({tc[0]:+.2f},{tc[1]:+.2f}) не стол (нет столешницы) — больше туда не иду")
                else:
                    self.log("у стола коробка не найдена — осматриваю стол с другой стороны")
                self._view_k = getattr(self, "_view_k", 0) + 1
                self.table_cand = None
                self.set_state("SEARCH")

    def _goto(self, st):
        # переплан раз в секунду по свежему обнаружению (пока коробка далеко)
        p = self.pose()
        if self.det is not None and st > 0 and int(st / 1.0) != int((st - C.CONTROL_DT) / 1.0):
            rel = to_local(p, self.det.box[:2])
            if rel[0] > 0.8 or np.linalg.norm(rel) > 0.9:
                self.plan = self.plan_approach(self.det, prefer=self.plan["normal"], prefer_bonus=1000.0)
                self.path = plan_path(p[:2], self.plan["pre"][:2], self.obstacle_rects(), C.TABLE_CLEARANCE + self.extra_clear)
        dist_pre = np.linalg.norm(self.plan["pre"][:2] - p[:2])
        # заранее поднимаем руки в "готовность", чтобы не терять время у стола, но не
        # во время разворота (вытянутые руки заметают стенки/стол)
        if (dist_pre < 0.9 and not self.arms_on and not C.STOP_IN_FRONT and not (C.GRASP_ONLY or C.ARMS_AT_TABLE) and self.sensor is None
                and abs(wrap(self.plan["pre"][2] - p[2])) < math.radians(20)):
            self.grasp = None
            pelvis_h = self.r.pelvis_height() or C.PELVIS_HEIGHT
            rel = np.r_[C.GRASP_BOX_X, 0.0, self.plan["box"][2]]
            pre_t = self.grasp_targets(rel, self.plan["width"], pelvis_h)
            self.arms(pre_t["ready"][0], 2.0)
        if self.follow_path(C.WALK_SPEED, C.GOAL_TOL):
            self.move(0, 0, 0)
            self.buf.clear()
            self.set_state("ALIGN")

    def raise_ready(self):
        """Руки в «готовность» перед коробкой."""
        pelvis_h = self.r.pelvis_height() or C.PELVIS_HEIGHT
        rel = np.r_[C.GRASP_BOX_X, 0.0, self.plan["box"][2]]
        self.grasp = None
        self.arms(self.grasp_targets(rel, self.plan["width"], pelvis_h)["ready"][0], 2.0)

    def _align(self, st):
        # фаза 0: довернуться лицом к коробке в точке подготовки
        if self.sub == 0:
            if not self.align_to(self.plan["pre"], 0.08, math.radians(6)) and st < 6.0:
                return
            # камера: руки поднимаем только после замера коробки — поднятые руки
            # закрывают ближний край коробки, и она кажется дальше
            if not self.arms_on and not C.STOP_IN_FRONT and not (C.GRASP_ONLY or C.ARMS_AT_TABLE) and self.sensor is None:
                self.raise_ready()
            self.move(0, 0, 0)
            self.buf.clear()
            self.det = None
            self.sub = 0.5
            self.sub_t = self.r.now()
            return
        # фаза 0.5: стоим, накапливаем облако 0.6 с, уточняем коробку
        if self.sub == 0.5:
            if self.r.now() - self.sub_t < 0.6 or self.buf.span() < 0.45:
                return
            if self.det is None:
                if self.r.now() - self.sub_t > 3.0:
                    self.log("коробка пропала из вида — ищу заново")
                    self.set_state("SEARCH")
                return
            self.stage("обнаружение коробки")
            old_n = self.plan["normal"]
            # сторона подхода не меняется никогда (обход стола на площадке уводил в стенку):
            # уточняем только точку захвата с той же стороны
            self.plan = self.plan_approach(self.det, prefer=old_n, prefer_bonus=1000.0)
            self.log(f"коробка ({self.det.box[0]:+.2f},{self.det.box[1]:+.2f},{self.det.box[2]:.2f}) "
                     f"ширина {self.plan['width']:.2f}, стол z={self.det.table_z:.2f}, "
                     f"недотяг {self.plan['excess']:.2f} м")
            if not self.arms_on and not C.STOP_IN_FRONT and not (C.GRASP_ONLY or C.ARMS_AT_TABLE):
                self.raise_ready()
            self.sub = 1
            self.sub_t = self.r.now()
        # фаза 1: подшагиваем к точке захвата
        if self.sub == 1:
            # сначала довернуться на месте: поворот на ходу у стола заносит ноги в ножки стола
            p = self.pose()
            e = wrap(self.plan["stand"][2] - p[2])
            if abs(e) > math.radians(15) and self.r.now() - self.sub_t < 4.0:
                self.turn_in_place(float(np.clip(1.5 * e, -C.TURN_RATE, C.TURN_RATE)))
                return
            # к столу — медленно: ноги не успевают затормозить, и робот проскакивает
            # точку захвата (колени задевают стол)
            # реальный G1 проскакивает точку на ~0.1 м (шаг не короче MIN_VX) — целимся раньше
            comp = getattr(self.r, "STAND_COMP", 0.0)
            goal = self.plan["stand"].copy()
            nrm = np.asarray(self.plan["normal"], float)
            backstep = C.ARMS_FIRST_BACKSTEP and not C.STOP_IN_FRONT
            if backstep:
                # сначала подходим вплотную (край стола в BACKSTEP_FROM_EDGE от таза)
                goal[:2] = self.plan["box"][:2] + nrm * max(self.plan["edge"] + C.BACKSTEP_FROM_EDGE,
                                                             C.BACKSTEP_BOX_DIST - C.BACKSTEP_DIST)
            elif C.STAND_BOX_DIST is not None and not C.STOP_IN_FRONT:
                # встать так, чтобы центр коробки был в STAND_BOX_DIST от таза (руки опущены;
                # поднимаются уже в стойке без шагов — с поднятыми руками G1 не ходит)
                goal[:2] = self.plan["box"][:2] + nrm * max(C.STAND_BOX_DIST, self.plan["edge"] + C.STAND_EDGE_MIN)
            goal[:2] = goal[:2] + comp * nrm
            ok = self.align_to(goal, kx=0.8, vx_max=0.2)
            if ok or self.r.now() - self.sub_t > (15.0 if C.STOP_IN_FRONT else 8.0):
                self.move(0, 0, 0)
                self.sub = 1.2 if backstep else 2
                self.sub_t = self.r.now()
                if backstep:
                    p = self.pose()
                    rel = to_local(p, self.plan["box"][:2])
                    pelvis_h = self.r.pelvis_height() or C.PELVIS_HEIGHT
                    up = np.r_[C.GRASP_UP_X, rel[1], self.plan["box"][2] + C.GRASP_UP_DZ]
                    self._bs_up = self.grasp_targets(up, self.plan["width"], pelvis_h)["ready"][0]
                    self._bs_ready = self.grasp_targets(np.r_[rel, self.plan["box"][2]], self.plan["width"],
                                                        pelvis_h)["ready"][0]
                    self.log(f"у стола (коробка {rel[0]:.2f} м впереди) — сразу поднимаю руки")
                    self.arms(self._bs_up, 1.0 * C.GRASP_SLOW)
            return
        # фаза 1.2: руки вверх у корпуса (вытянутые вперёд руки сбивают шаги — вперёд и
        # шире их выносим уже после шага назад, в стойке без шагов)
        if self.sub in (1.2, 1.3):
            self.move(0, 0, 0)
            if self.r.now() - self.sub_t < 1.0 * C.GRASP_SLOW + 0.3:
                return
            nrm = np.asarray(self.plan["normal"], float)
            self._bs_goal = self.plan["stand"].copy()
            dist = max(C.BACKSTEP_BOX_DIST, self.plan["edge"] + C.STAND_EDGE_MIN)
            self._bs_goal[:2] = self.plan["box"][:2] + nrm * dist
            rel = to_local(self.pose(), self.plan["box"][:2])
            self.log(f"руки подняты у корпуса — отхожу назад на {dist - rel[0]:+.2f} м "
                     f"(центр коробки в {dist:.2f} м от таза)")
            self.sub = 1.4
            self.sub_t = self.r.now()
            return
        # фаза 1.4: шаг назад с поднятыми руками
        if self.sub == 1.4:
            ok = self.align_to(self._bs_goal, kx=0.8, vx_max=0.2)
            if ok or self.r.now() - self.sub_t > 8.0:
                self.move(0, 0, 0)
                rel = to_local(self.pose(), self.plan["box"][:2])
                self.log(f"отошёл: коробка {rel[0]:.2f} м впереди таза" + ("" if ok else " (по таймауту)"))
                self.sub = 2
                self.sub_t = self.r.now()
            return
        if self.sub == 2 and self.r.now() - self.sub_t > 0.4:
            # с отклоном корпуса: дождаться, пока талия отклонится (до захвата, а не во время)
            if C.GRASP_LEAN and abs(self._waist_cmd - C.WAIST_PITCH_CARRY) > 0.01 and self.r.now() - self.sub_t < 3.0:
                return
            # перед захватом — свежее положение коробки (одометрия за подход уплывает)
            if self.det is not None and np.linalg.norm(self.det.box[:2] - self.plan["box"][:2]) < 0.25:
                dd = self.det.box[:2] - self.plan["box"][:2]
                if np.linalg.norm(dd) > 0.03:
                    self.log(f"уточнил коробку перед захватом: сдвиг ({dd[0]:+.2f},{dd[1]:+.2f}) м")
                self.plan["box"] = self.det.box.copy()
            p = self.pose()
            rel = to_local(p, self.plan["box"][:2])
            # коробка после уточнения дальше, чем надо, — подшагнуть (руки ещё опущены)
            if (C.STAND_BOX_DIST is not None and not C.STOP_IN_FRONT and not self.arms_on
                    and rel[0] > C.STAND_BOX_DIST + 0.06
                    and rel[0] > self.plan["edge"] + C.STAND_EDGE_MIN + 0.06
                    and getattr(self, "_refine_n", 0) < 2):
                self._refine_n = getattr(self, "_refine_n", 0) + 1
                self.log(f"коробка {rel[0]:.2f} м — подшагиваю ближе (до {C.STAND_BOX_DIST:.2f})")
                self.sub = 1
                self.sub_t = self.r.now()
                return
            self._refine_n = 0
            pelvis_h = self.r.pelvis_height() or C.PELVIS_HEIGHT
            rel3 = np.r_[rel, self.plan["box"][2]]
            if not (0.15 < rel[0] < C.GRASP_BOX_X + self.plan["excess"] + 0.20 and abs(rel[1]) < 0.18):
                # не встали перед коробкой — хватать нельзя, заходим заново
                self.log(f"коробка не перед роботом (x={rel[0]:+.2f}, y={rel[1]:+.2f}) — заново к точке подготовки")
                self.path = plan_path(p[:2], self.plan["pre"][:2], self.obstacle_rects(),
                                      C.TABLE_CLEARANCE + self.extra_clear)
                if self.arms_on:
                    self.arms(None)          # с поднятыми руками G1 не ходит — опускаем
                self.set_state("GOTO")
                return
            if C.STOP_IN_FRONT:
                self.stage("остановка перед коробкой")
                self.log(f"СТОЮ ПЕРЕД КОРОБКОЙ: центр коробки {rel[0]:.2f} м впереди таза, "
                         f"смещение вбок {rel[1]:+.2f} м")
                self.r.say("box in front")
                self.finish(True)
                return
            self.grasp = self.grasp_targets(rel3, self.plan["width"], pelvis_h)
            if C.GRASP_ONLY or C.ARMS_AT_TABLE:
                # руки поднимаются уже у стола: сначала вверх у корпуса, выше столешницы,
                # и только потом вперёд — иначе запястья цепляют край стола (в симуляции — падение)
                up = np.r_[C.GRASP_UP_X, 0.0, rel3[2] + C.GRASP_UP_DZ]   # по центру: руки симметрично, без выкручивания
                self.grasp["up"] = self.grasp_targets(up, self.plan["width"], pelvis_h)["ready"]
            self.reach_lean = 0.0
            if C.GRASP_STAND and hasattr(self.r, "stand_still"):
                self.reach_lean = float(np.clip((rel[0] - C.GRASP_BOX_X - 0.02) * C.REACH_LEAN_K,
                                                0.0, C.REACH_LEAN_MAX))
                if self.reach_lean > 0:
                    self.log(f"коробка далеко — наклон корпуса вперёд {math.degrees(self.reach_lean):.0f}°")
            errs = {k: round(v[1] * 100, 1) for k, v in self.grasp.items()}
            self.log(f"коробка относительно таза: x={rel[0]:.2f} y={rel[1]:+.2f} z={rel3[2] - pelvis_h:+.2f}; "
                     f"ошибка IK, см: {errs}")
            self.set_state("GRASP")

    def _grasp(self, st):
        g = self.grasp
        w = self.plan["width"]
        k = C.GRASP_SLOW         # медленнее руки — меньше раскачки корпуса и подшагивания к столу
        seq = [("ready", 0.5 * k), ("open", 0.8 * k), ("squeeze", 0.7 * k), ("check", 0.3),
               ("lift", 0.6 * k), ("carry", 0.9 * k), ("check2", 0.2)]
        if self.sub == 0 and self._seg_started is None and st < C.CONTROL_DT * 1.5:
            # коробка далеко от края стола — руки до центра не достают, ладони ловят
            # только ближние углы, и при переноске она выскальзывает. Тогда сначала
            # подтягиваем её по столу к себе, отпускаем и берём заново за середину.
            rel0 = to_local(self.pose(), self.plan["box"][:2])
            over = float(rel0[0]) - C.GRASP_BOX_X
            self._drag = float(min(over, C.DRAG_MAX)) if (C.DRAG_REGRIP and over > C.DRAG_MIN) else 0.0
            self._drag_seq = self._drag > 0
            if self._drag > 0:
                self.log(f"коробка далеко ({rel0[0]:.2f} м) — подтяну по столу на {self._drag:.2f} м и перехвачу")
        if C.ARMS_FIRST_BACKSTEP:
            # руки уже подняты и разведены (ALIGN): наклон -> раскрыть у коробки -> сжать
            if C.GRASP_ONLY:
                seq = seq[:5] + [("lift", C.GRASP_ONLY_HOLD), ("squeeze", 0.8 * k), ("open", 0.8 * k),
                                 ("up", 0.8 * k)]
        elif C.GRASP_ONLY:
            # взять, приподнять, подержать, поставить обратно и отпустить — без переноски
            seq = ([("up", 1.0 * k)] + seq[:5]
                   + [("lift", C.GRASP_ONLY_HOLD), ("squeeze", 0.8 * k), ("open", 0.8 * k), ("up", 0.8 * k)])
        elif C.ARMS_AT_TABLE:
            seq = [("up", 1.0 * k)] + seq        # руки были опущены — сначала вверх у корпуса
        if getattr(self, "_drag_seq", False):
            seq = seq[:4] + [("drag", 1.6 * k), ("release2", 0.6 * k), ("open", 0.8 * k),
                             ("squeeze", 0.7 * k), ("check", 0.3)] + seq[4:]
        names = [n for n, _ in seq]
        self._lean_from = names.index("open") if (C.LEAN_AFTER_READY and "open" in names) else 0
        self._lean_to = names.index("check") if "check" in names else 4
        if self.sub >= len(seq):
            self.stage("захват коробки")
            if C.GRASP_ONLY:
                self.log("КОРОБКУ ВЗЯЛ, ПОДНЯЛ И ПОСТАВИЛ ОБРАТНО — режим --grasp-only, конец")
                self.r.stand_still(False) if hasattr(self.r, "stand_still") else None
                self.finish(True)
                return
            self.set_state("BACKOFF")
            return
        name, T = seq[self.sub]
        if self.sub == 0 and self._seg_started is None:
            self.start_hold()
            self._hold_reset_sub = None
        if self.sub == 0 and self._seg_started is None:
            self._stand_mode = C.GRASP_STAND and hasattr(self.r, "stand_still")
        if self._stand_mode and not self.r.is_standing():
            # стоим без шагов: иначе с вытянутыми руками ноги подшагивают к столу
            self.r.stand_still(True)
            self.move(0, 0, 0)
            if st < 3.0:
                return               # ждём, пока встанет (обе стопы рядом на полу)
            self.log("стойка не включилась — держу позицию шагами")
            self.r.stand_still(False)
            self._stand_mode = False
        if self._stand_mode:
            self.move(0, 0, 0)
            if self._seg_started != self.sub and self.sub == self._lean_from and self.reach_lean > 0:
                # руки уже вверху и разведены — наклоняемся, потом раскрываем у коробки и сжимаем
                if getattr(self, "_lean_t0", None) is None:
                    self._lean_t0 = self.r.now()
                    self.log(f"наклон корпуса вперёд {math.degrees(self.reach_lean):.0f}°")
                if abs(self._waist_cmd - self.reach_lean) > 0.02 and self.r.now() - self._lean_t0 < 4.0:
                    return
                self._lean_t0 = None
        else:
            self._grasp_hold(name)
        if self._seg_started != self.sub:
            self._seg_started = self.sub
            self._seg_t = self.r.now()
            if name in g:
                self.arms(self.arm_goal(name), T)
        # наклон корпуса растёт, пока руки выносятся вперёд — подправляем цель рук на ходу
        pose_name = {"check": "squeeze", "check2": "carry"}.get(name, name)
        if name in ("drag", "release2") and name not in g:
            pose_name = name
        now = self.r.now()
        if now - getattr(self, "_retarget_t", -1.0) > 0.2 and self.traj is not None:
            self._retarget_t = now
            if name in ("ready", "open", "squeeze"):
                # пока коробка не зажата — цели рук от текущего положения коробки
                # относительно таза (ноги подшагивают, когда руки выносятся вперёд)
                rel = to_local(self.pose(), self.plan["box"][:2])
                pelvis_h = self.r.pelvis_height() or C.PELVIS_HEIGHT
                up = self.grasp.get("up")
                self.grasp = self.grasp_targets(np.r_[rel, self.plan["box"][2]], w, pelvis_h)
                if up is not None:
                    self.grasp["up"] = up
            self.traj.q1 = self.traj.q1 + 0.15 * (self.arm_goal(pose_name) - self.traj.q1)   # мягко, без рывков
        if now - self._seg_t < T:
            return
        if name == "drag":
            self._drag_moved = float(self._palm_x0 - np.mean([q[0] for q in self.palms_measured()]))
        if name == "release2":
            # коробка ближе на столько, на сколько реально сдвинулись ладони
            p = self.pose()
            moved = float(np.clip(getattr(self, "_drag_moved", 0.0), 0.0, self._drag))
            self.log(f"подтянул коробку на {moved:.2f} м")
            self.plan["box"][:2] -= moved * np.array([math.cos(p[2]), math.sin(p[2])])
            self._drag = 0.0
            rel = to_local(p, self.plan["box"][:2])
            pelvis_h = self.r.pelvis_height() or C.PELVIS_HEIGHT
            self.grasp = self.grasp_targets(np.r_[rel, self.plan["box"][2]], w, pelvis_h)
            self.sub += 1
            return
        if name == "check" and getattr(self, "_drag_seq", False) and self.sub == 3:
            self._palm_x0 = float(np.mean([q[0] for q in self.palms_measured()]))
            self.sub += 1            # первая проверка перед подтягиванием — без повтора
            return
        if name in ("check", "check2"):
            cl = self.hand_closure(w)
            self.log(f"проверка хвата: сжатие {cl:.2f} (0 — упор в коробку, 1 — пусто)")
            if cl > C.GRASP_MIN_SEP_RATIO:
                self.retries += 1
                if self.retries > C.GRASP_RETRIES:
                    self.log("коробку взять не удалось, сдаюсь")
                    self.arms(self.arm_goal("open"), 0.6)
                    self.finish(False)
                    return
                self.log(f"хват не удался, повтор #{self.retries}")
                self.arms(self.arm_goal("open"), 0.5)
                self.set_state("RETRY")
                return
        self.sub += 1

    def _grasp_hold(self, name):
        """Захват без режима стойки: удерживаем позицию шагами. Руки вынесены вперёд —
        ноги сами подшагивают к столу (~0.07 м/с): пока коробка не зажата, даём
        небольшую скорость назад (с зажатой коробкой на столе отступать нельзя —
        руки натягиваются и корпус дёргает вперёд, на стол)."""
        ff = -C.GRASP_FF_VX if name in ("ready", "open") else 0.0
        if name == "squeeze" and getattr(self, "_hold_reset_sub", None) != self.sub:
            self._hold_reset_sub = self.sub
            self.start_hold()            # с этого момента — стоять где стоим
        self.hold_position(max_fwd=0.0, ff_vx=ff)

    def _retry(self, st):
        # руки раскрыты у коробки -> поднять их над столом и отвести назад ->
        # только потом отходить (иначе запястья цепляют край столешницы)
        if st < 0.6:
            self.move(0, 0, 0)
            return
        if st < 1.3:
            if self.sub == 0:
                self.sub = 1
                tl, tr = self.grasp["open"][2]
                up = lambda t: [t[0] - 0.08, t[1], t[2] + 0.10]
                q, _ = self.kin.ik(up(tl), up(tr), q_init=self.grasp["open"][0])
                self.arms(q, 0.6)
            self.move(0, 0, 0)
            return
        if st < 2.5:
            self.move(-C.BACK_SPEED, 0, 0)
            return
        if C.GRASP_ONLY or C.ARMS_AT_TABLE:
            self.arms(None)          # с поднятыми руками G1 к столу не идёт (пятится) — опускаем
            if hasattr(self.r, "stand_still"):
                self.r.stand_still(False)
        else:
            self.arms(self.arm_goal("ready"), 0.6)
        self.state = "ALIGN"
        self.state_t = self.r.now()
        self.sub = 0
        self.log("-> ALIGN (повтор)")

    def _backoff(self, st):
        if self.sub == 0:
            self.backoff_from = self.pose().copy()
            self.sub = 1
        p = self.pose()
        if np.linalg.norm(p[:2] - self.backoff_from[:2]) < 0.30 and st < 4.0:
            # строго назад по линии подхода: при сносе вбок колени задевают ножки стола
            b = self.backoff_from
            lat = to_local(b, p[:2])[1]
            vy = float(np.clip(-2.0 * lat, -0.15, 0.15))
            wz = float(np.clip(2.0 * wrap(b[2] - p[2]), -0.4, 0.4))
            self.move(-C.BACK_SPEED, vy, wz)
            return
        self.move(0, 0, 0)
        home = self.turn_spot() if self.turn_spot() is not None else np.zeros(2)
        self.path = plan_path(self.pose()[:2], home, self.obstacle_rects(), C.TABLE_CLEARANCE + self.extra_clear)
        self.set_state("RETURN", f"путь: {[tuple(np.round(p, 2)) for p in self.path]}")

    def _return(self, st):
        if self.hand_closure(self.plan["width"]) > 0.75 and st > 1.0:
            self.log("коробка выпала при переноске!")
            self.arms(ARMS_HOME, 1.0)
            self.finish(False)
            return
        if self.sub == 0:
            if self.follow_path(C.CARRY_SPEED, C.HOME_TOL):
                self.move(0, 0, 0)
                self.sub = 1
            return
        if self.sub == 1 and self.turn_spot() is not None:
            # в зоне, где есть место, разворачиваемся лицом к человеку, и только потом
            # входим в проём (разворот с коробкой в проёме задевает стенки)
            p = self.pose()
            d = np.array(C.PERSON_HINT, float) - p[:2]
            e = wrap(math.atan2(d[1], d[0]) - p[2])
            if abs(e) > math.radians(12) and st < 25.0:
                self.turn_in_place(float(np.clip(1.5 * e, -C.TURN_RATE, C.TURN_RATE)))
                return
            self.move(0, 0, 0)
            self.sub = 2
        if self.sub in (1, 2):
            self.stage("возврат в исходную позицию с коробкой")
            if C.PERSON_SEARCH:
                self.set_state("FIND_PERSON")
                return
            if C.HANDOVER_HEADING is not None:
                p = self.pose()
                e = wrap(C.HANDOVER_HEADING - p[2])
                if abs(e) > math.radians(10):
                    self.turn_in_place(float(np.clip(2 * e, -C.TURN_RATE, C.TURN_RATE)))
                    return
            self.move(0, 0, 0)
            self.set_state("HANDOVER")

    # ---------- человек ----------
    def find_person(self):
        """Ближайший к старту человек (центр тела, а не видимой поверхности)."""
        p = self.pose()
        if C.PERSON_HINT is not None:
            ps = detect_people(self.buf.points(), np.array(C.PERSON_HINT, float), C.PERSON_HINT_R, robot_pose=p)
        else:
            ps = detect_people(self.buf.points(), np.zeros(2), C.PERSON_RADIUS, robot_pose=p)
        if not ps:
            return None
        xy = ps[0].xy.copy()
        d = xy - p[:2]
        if np.linalg.norm(d) > 1e-3:
            xy += 0.12 * d / np.linalg.norm(d)       # лидар видит переднюю поверхность тела
        return xy

    def turn_spot(self):
        """Точка разворота с коробкой: на оси проёма, TURN_DIST вглубь зоны (система старта)."""
        g = door_y()
        if g is None or C.TURN_DIST is None or C.PERSON_HINT is None:
            return None
        return from_zone(np.array([C.ZONE_X[0] + C.TURN_DIST, (g[0] + g[1]) / 2 + C.TURN_SHIFT]))

    def door_handover_goal(self, person):
        """Человек за проёмом: встаём на оси проёма как можно ближе к нему
        (DOOR_DEPTH/HANDOVER_WALL_MARGIN), лицом к человеку."""
        g = door_y()
        x = max(C.ZONE_X[0] - C.DOOR_DEPTH + C.HANDOVER_WALL_MARGIN, to_zone(person)[0] + C.HANDOVER_DIST)
        q = from_zone(np.array([x, (g[0] + g[1]) / 2]))
        d = person - q
        return np.array([q[0], q[1], math.atan2(d[1], d[0])])

    def person_goal(self, person):
        """Где встать для передачи: лицом к человеку, примерно на HANDOVER_DIST от него,
        внутри стенок (человек за стенкой — встаём у стенки) и не вплотную к столам.
        Из подходящих точек — ближайшая к человеку, при равенстве — к роботу."""
        p = self.pose()
        if C.HANDOVER_AT_START:
            # встаём туда, откуда стартовали, лицом к человеку
            return np.array([0.0, 0.0, math.atan2(person[1], person[0])])
        if door_y() is not None and C.PERSON_HINT is not None and to_zone(person)[0] < C.ZONE_X[0] + 0.3:
            return self.door_handover_goal(person)
        rects = self.obstacle_rects()
        d0 = p[:2] - person
        a0 = math.atan2(d0[1], d0[0]) if np.linalg.norm(d0) > 0.2 else math.atan2(-person[1], -person[0])
        best = None
        for da in np.radians(np.arange(-90, 91, 15)):
            a = a0 + da
            g = clamp_zone(person + C.HANDOVER_DIST * np.array([math.cos(a), math.sin(a)]),
                           C.HANDOVER_WALL_MARGIN)
            clear = min((rect_dist(r, g) for r in rects), default=9.0)
            if clear < 0.40:
                continue
            reach = np.linalg.norm(g - person)
            if reach > C.HANDOVER_DIST + 0.45:       # оттуда не дотянуться — бессмысленно
                continue
            cost = max(0.0, reach - C.HANDOVER_DIST) * 4 + 0.3 * np.linalg.norm(g - p[:2]) + 0.2 * abs(da)
            if best is None or cost < best[0]:
                best = (cost, g)
        if best is None:
            # к человеку не подойти (за столом у стенки) — отдаём отсюда, лицом к нему;
            # член команды подойдёт сам
            g = p[:2].copy()
        else:
            g = best[1]
        d = person - g
        if np.linalg.norm(d) < 1e-3:
            d = -g
        return np.array([g[0], g[1], math.atan2(d[1], d[0])])

    def _find_person(self, st):
        # стоим, смотрим лидаром вокруг (360°)
        if self.sub == 0:
            self.start_hold()
            self.sub = 1
        self.hold_position()
        if st < 0.4:
            return
        person = self.find_person()
        if person is not None:
            self.person = person
            self.person_target = self.person_goal(person)
            self.log(f"человек в ({person[0]:+.2f},{person[1]:+.2f}) — подхожу, "
                     f"встану в ({self.person_target[0]:+.2f},{self.person_target[1]:+.2f})")
            self.set_state("GO_PERSON")
            return
        if st > C.PERSON_WAIT:
            if C.PERSON_HINT is not None:
                # человек всегда на одном месте: идём туда, даже если лидар его не видит
                self.person = np.array(C.PERSON_HINT, float)
                self.person_target = self.person_goal(self.person)
                self.log(f"человека лидаром не видно — протягиваю туда, где он должен стоять "
                         f"({self.person[0]:+.2f},{self.person[1]:+.2f})")
                self.set_state("GO_PERSON")
                return
            self.log("человека рядом не видно — отдаю коробку здесь")
            self.set_state("HANDOVER")

    def _go_person(self, st):
        # уточняем положение человека (он может переступить)
        if int(st / 0.5) != int((st - C.CONTROL_DT) / 0.5):
            person = self.find_person()
            if person is not None and np.linalg.norm(person - self.person) < 0.6:
                self.person = 0.6 * self.person + 0.4 * person
                tgt = self.person_goal(self.person)
                if np.linalg.norm(tgt[:2] - self.person_target[:2]) > 0.15:
                    self.person_target = tgt
                    self.sub = 0
                else:
                    self.person_target[2] = tgt[2]
        p = self.pose()
        if self.sub == 0:
            # далеко или за столом — идём по пути в обход столов
            self.path = plan_path(p[:2], self.person_target[:2], self.obstacle_rects(), C.TABLE_CLEARANCE)
            self.sub = 1
        if self.sub == 1:
            if np.linalg.norm(self.person_target[:2] - p[:2]) > 0.35 and st < 15.0:
                if not self.follow_path(C.CARRY_SPEED, 0.3):
                    return
            self.sub = 2
        to_p = self.person - p[:2]
        e = wrap(math.atan2(to_p[1], to_p[0]) - p[2])
        if self.sub == 2:
            # разворот на месте лицом к человеку (поворот на ходу уводит в сторону)
            if abs(e) > math.radians(35) and st < 20.0:
                self.turn_in_place(float(np.clip(1.5 * e, -C.TURN_RATE, C.TURN_RATE)))
                return
            self.sub = 3
            self.go_t0 = st
        if self.align_to(self.person_target, 0.06, math.radians(8)) or st - self.go_t0 > 8.0:
            self.move(0, 0, 0)
            self.set_state("HANDOVER", "перед человеком")

    def start_hold(self):
        self.hold = self.pose().copy()
        self.hold_i = np.zeros(3)

    def hold_position(self, max_fwd=0.4, ff_vx=0.0):
        """Стоять на месте (ПИ-регулятор по одометрии): компенсирует снос, когда
        вынесенные вперёд руки с коробкой смещают центр масс."""
        p = self.pose()
        e = np.r_[to_local(p, self.hold[:2]), wrap(self.hold[2] - p[2])]
        self.hold_i = np.clip(self.hold_i + e * C.CONTROL_DT, -0.25, 0.25)
        if (np.linalg.norm(e[:2]) < C.HOLD_DEADBAND and abs(e[2]) < 0.05 and not self.hold_i.any()
                and ff_vx == 0.0):
            self.move(0, 0, 0)
            return
        if max_fwd < 0.4:
            # не тянуть вперёд (к столу): интеграл вперёд не копим
            self.hold_i[0] = min(self.hold_i[0], 0.0)
        v = C.HOLD_KP * e + C.HOLD_KI * self.hold_i
        v[0] += ff_vx
        self.move(float(np.clip(v[0], -0.4, max_fwd)), float(np.clip(v[1], -0.3, 0.3)),
                  float(np.clip(v[2], -0.5, 0.5)))

    def offer_pose(self):
        """Протянуть коробку вперёд, к человеку, но не упереться в него: передняя грань
        коробки не ближе HANDOVER_GAP к корпусу человека."""
        if self.person is None:
            return "offer"
        q0, _, (tl, tr) = self.grasp["offer"]
        dist = float(np.linalg.norm(self.person - self.pose()[:2]))
        half = self.plan["width"] / 2 if self.plan else C.BOX_SIZE[0] / 2
        x = float(np.clip(dist - C.PERSON_TORSO - half - C.HANDOVER_GAP, C.CARRY_POS[0], C.OFFER_POS[0]))
        tl, tr = [x, tl[1], tl[2]], [x, tr[1], tr[2]]
        q, err = self.kin.ik(tl, tr, q_init=q0)
        self.grasp["offer_near"] = (q, err, (tl, tr))
        self.log(f"протягиваю коробку: центр {x:.2f} м перед тазом, до человека {dist:.2f} м")
        return "offer_near"

    def _handover(self, st):
        g = self.grasp
        if self.sub == 0:
            self.start_hold()
        if self.sub < 3:
            self.hold_position()
        if self.sub == 0:
            self.arms(self.arm_goal(self.offer_pose()), 0.9)
            self.r.say("Please take the box")
            self.sub = 1
            return
        if self.sub == 1 and not C.HANDOVER_RELEASE:
            # протягиваем и держим: руки не разжимаем никогда
            if st < 0.9 + C.HANDOVER_MIN:
                return
            self.holding = True
            self.log("протянул коробку человеку — стою на месте и держу её")
            self.stage("передача коробки")
            self.finish(True)
            self.log("МИССИЯ ВЫПОЛНЕНА")
            return
        if self.sub == 1:
            if st < 0.7 + C.HANDOVER_MIN:
                if st > 0.7 and self.handover_ref is None:
                    self.handover_ref = np.r_[self.palms_measured()]
                return
            if self.handover_ref is None:
                self.handover_ref = np.r_[self.palms_measured()]
            disp = np.abs(np.r_[self.palms_measured()] - self.handover_ref).max()
            taken = disp > C.HANDOVER_PULL or getattr(self.r, "handover_taken", lambda: False)()
            if taken or st > 0.7 + C.HANDOVER_WAIT:
                self.log("человек взял коробку" if taken else "таймаут ожидания — отпускаю")
                self.arms(self.arm_goal("release"), 0.4)
                self.sub = 2
                self.sub_t = self.r.now()
            return
        if self.sub == 2 and self.r.now() - self.sub_t > 0.45:
            self.stage("передача коробки")
            self.arms(ARMS_HOME, 1.0)
            self.sub = 3
            self.sub_t = self.r.now()
            return
        if self.sub == 3 and self.r.now() - self.sub_t > 1.0:
            self.arms(None)
            self.finish(True)
            self.log("МИССИЯ ВЫПОЛНЕНА")
