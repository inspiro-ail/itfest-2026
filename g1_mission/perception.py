"""Поиск стола и коробки на нём по облаку точек (лидар Livox MID-360 на голове G1).

Вход: точки в системе старта (x вперёд от стартовой позиции, y влево, z вверх от пола).
Идея: строим сетку высот (максимальная z в ячейке 3x3 см). Стол — связная область,
у которой много ячеек на одной высоте (столешница), а над ней компактный "холм"
высотой 14..30 см и размером 12..45 см — коробка. Люди, стены, стойки крана
отсекаются: у них нет плоской горизонтальной поверхности с коробкой сверху,
и они почти целиком выше стола.
"""
import math
import time
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from . import config as C


@dataclass
class Rect:
    cx: float
    cy: float
    w: float      # вдоль оси yaw
    h: float      # поперёк
    yaw: float

    def corners(self):
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        out = []
        for a, b in ((1, 1), (-1, 1), (-1, -1), (1, -1)):
            u, v = a * self.w / 2, b * self.h / 2
            out.append((self.cx + c * u - s * v, self.cy + s * u + c * v))
        return np.array(out)

    def to_local(self, x, y):
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        dx, dy = x - self.cx, y - self.cy
        return c * dx + s * dy, -s * dx + c * dy


@dataclass
class Detection:
    box: np.ndarray          # центр коробки (x, y, z_центра) в системе старта
    box_yaw: float           # ориентация коробки (по модулю 90°)
    box_size: tuple          # размеры верхней грани (вдоль yaw, поперёк)
    box_top: float
    table_z: float
    table: Rect
    n_table: int
    n_box: int
    stamp: float = field(default_factory=time.time)


def min_area_rect(xy):
    """Прямоугольник минимальной площади (перебор углов 0..90°, шаг 1°)."""
    if len(xy) < 3:
        c = xy.mean(0) if len(xy) else np.zeros(2)
        return Rect(c[0], c[1], 0.0, 0.0, 0.0)
    best = None
    for deg in range(0, 90):
        a = math.radians(deg)
        c, s = math.cos(a), math.sin(a)
        u = xy[:, 0] * c + xy[:, 1] * s
        v = -xy[:, 0] * s + xy[:, 1] * c
        # 2..98 перцентили — устойчивость к выбросам
        u0, u1 = np.percentile(u, [2, 98])
        v0, v1 = np.percentile(v, [2, 98])
        area = (u1 - u0) * (v1 - v0)
        if best is None or area < best[0]:
            best = (area, a, u0, u1, v0, v1)
    _, a, u0, u1, v0, v1 = best
    uc, vc = (u0 + u1) / 2, (v0 + v1) / 2
    c, s = math.cos(a), math.sin(a)
    return Rect(uc * c - vc * s, uc * s + vc * c, u1 - u0, v1 - v0, a)


def to_zone(xy):
    """Система старта -> система зоны (повёрнута на C.ZONE_YAW). xy: (2,) или Nx2."""
    xy = np.asarray(xy, float)
    c, s = math.cos(C.ZONE_YAW), math.sin(C.ZONE_YAW)
    x, y = xy[..., 0], xy[..., 1]
    return np.stack([c * x + s * y, -s * x + c * y], axis=-1)


def from_zone(xy):
    """Система зоны -> система старта."""
    xy = np.asarray(xy, float)
    c, s = math.cos(C.ZONE_YAW), math.sin(C.ZONE_YAW)
    x, y = xy[..., 0], xy[..., 1]
    return np.stack([c * x - s * y, s * x + c * y], axis=-1)


def door_y():
    """Проём в ближней стенке (x = ZONE_X[0]) в системе зоны: (y0, y1) или None."""
    if not getattr(C, "DOOR_W", None):
        return None
    return (C.ZONE_Y[1] - C.DOOR_W, C.ZONE_Y[1])


def zone_wall_dist(z):
    """Расстояние до ближайшей стенки для точек в СИСТЕМЕ ЗОНЫ (..., 2): >0 внутри.
    Зона = прямоугольник ZONE_X x ZONE_Y плюс коридор через проём (до DOOR_DEPTH за
    линией ближней стенки). Около углов проёма слегка занижено (с запасом)."""
    z = np.asarray(z, float)
    if not C.WALLS_ENABLED:
        return np.full(z.shape[:-1], 10.0) if z.ndim > 1 else 10.0   # стенок нет
    x, y = z[..., 0], z[..., 1]
    d = np.minimum.reduce([x - C.ZONE_X[0], C.ZONE_X[1] - x, y - C.ZONE_Y[0], C.ZONE_Y[1] - y])
    g = door_y()
    if g is not None:
        dp = np.minimum.reduce([x - (C.ZONE_X[0] - C.DOOR_DEPTH), C.ZONE_X[1] - x, y - g[0], g[1] - y])
        d = np.maximum(d, dp)
    return d


def zone_polygon():
    """Контур зоны (внутренние грани стенок и линия проёма) в системе зоны — для рисунков."""
    x0, x1 = C.ZONE_X
    y0, y1 = C.ZONE_Y
    g = door_y()
    if g is None:
        return np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)])
    return np.array([(x0, g[0]), (x0, y0), (x1, y0), (x1, y1), (x0, y1)])


def in_zone(xy, margin=None):
    """Точки строго внутри стенок прямоугольника (margin — отступ внутрь от стенки).
    Проём сюда не входит: за линией ближней стенки столов нет."""
    if not C.WALLS_ENABLED:
        # стенок нет: столы/людей ищем в круге DETECT_RADIUS от старта
        xy = np.asarray(xy, float)
        return np.hypot(xy[:, 0], xy[:, 1]) <= C.DETECT_RADIUS
    margin = C.ZONE_DETECT_MARGIN if margin is None else margin
    z = to_zone(xy)
    return ((z[:, 0] >= C.ZONE_X[0] + margin) & (z[:, 0] <= C.ZONE_X[1] - margin)
            & (z[:, 1] >= C.ZONE_Y[0] + margin) & (z[:, 1] <= C.ZONE_Y[1] - margin))


def fit_zone_walls(points, debug=False):
    """Уточнить положение стенок по облаку на старте (система старта).
    Стенки ищутся рядом с положением из config (±WALL_SEARCH), поворот зоны —
    в пределах ±WALL_YAW_SEARCH: для каждого поворота строим гистограммы координат
    точек у каждой стенки (на её протяжении) — стенка даёт острый пик.
    Ближняя стенка ищется только вне проёма. Стенка, которую не видно,
    восстанавливается по противоположной и размеру из config (или берётся из config).
    Возвращает (yaw, (x0, x1), (y0, y1), найденные стороны) или None."""
    if points is None:
        return None
    P = points[(points[:, 2] > C.WALL_Z[0]) & (points[:, 2] < C.WALL_Z[1]), :2]
    r = np.hypot(P[:, 0], P[:, 1])
    P = P[(r > 0.35) & (r < 7.0)]
    if len(P) < 60:
        return None
    P = np.unique(np.round(P / 0.02), axis=0) * 0.02     # равный вес по площади
    X0, X1 = C.ZONE_X
    Y0, Y1 = C.ZONE_Y
    g = door_y()
    W = C.WALL_SEARCH
    # (имя, ось: 0 — u, 1 — v; знак: q = знак*координата растёт наружу; номинал q; протяжённость)
    sides = [("дальняя", 0, 1.0, X1, (1, Y0 + 0.2, Y1 - 0.2)),
             ("ближняя", 0, -1.0, -X0, (1, Y0 + 0.2, (g[0] - 0.15) if g else Y1 - 0.2)),
             ("левая", 1, 1.0, Y1, (0, X0 + 0.2, X1 - 0.2)),
             ("правая", 1, -1.0, -Y0, (0, X0 + 0.2, X1 - 0.2))]

    def project(a):
        c, s = math.cos(a), math.sin(a)
        return np.c_[c * P[:, 0] + s * P[:, 1], -s * P[:, 0] + c * P[:, 1]]

    def side_pts(UV, sd):
        _, ax, sg, nom, (sax, lo, hi) = sd
        q = sg * UV[:, ax]
        m = (UV[:, sax] > lo - W) & (UV[:, sax] < hi + W) & (q > nom - W) & (q < nom + W)
        return q[m]

    best = None
    for deg in np.arange(-C.WALL_YAW_SEARCH, C.WALL_YAW_SEARCH + 0.01, 0.5):
        a = math.radians(deg)
        UV = project(a)
        score, peaks = 0, []
        for sd in sides:
            q = side_pts(UV, sd)
            bins = np.arange(sd[3] - W, sd[3] + W + 0.031, 0.03)
            h, _ = np.histogram(q, bins)
            k = int(np.argmax(h))
            score += h[k]
            peaks.append((int(h[k]), bins[k]))
        if best is None or score > best[0]:
            best = (score, a, peaks)
    _, a, peaks = best
    UV = project(a)
    q_in = []
    for sd, (cnt, b0) in zip(sides, peaks):
        q = side_pts(UV, sd)
        sel = (q > b0 - 0.03) & (q < b0 + 0.06)
        # внутренняя грань стенки — ближний к роботу край пика
        q_in.append(float(np.percentile(q[sel], 15)) if cnt >= 12 and sel.sum() >= 12 else None)
    far, near, left, right = q_in
    found = [sd[0] for sd, q in zip(sides, q_in) if q is not None]
    nx, ny = X1 - X0, Y1 - Y0
    x1 = far if far is not None else (-near + nx if near is not None else X1)
    x0 = -near if near is not None else x1 - nx
    y1 = left if left is not None else (-right + ny if right is not None else Y1)
    y0 = -right if right is not None else y1 - ny
    if abs((x1 - x0) - nx) > 0.5 or abs((y1 - y0) - ny) > 0.5 or not found:
        if debug:
            print("стенки: размер не сходится", x0, x1, y0, y1)
        return None
    if debug:
        print("стенки: точек на сторонах", [p[0] for p in peaks], "поворот", math.degrees(a))
    return a, (x0, x1), (y0, y1), found


def detect(points, robot_pose, exclude=C.SELF_BOX, debug=False, obstacles=None):
    """points: Nx3 в системе старта; robot_pose = (x, y, yaw).
    exclude = (x_min, x_max, |y|_max) — прямоугольник в системе робота, точки в нём
    считаются самим роботом (корпус, руки, коробка в руках).
    obstacles — если передан список, в него добавляются (Rect, число ячеек) всех
    объектов в зоне (все столы, с коробкой и без) — для обхода при ходьбе.
    Возвращает Detection (ближайший стол с коробкой) или None."""
    if points is None or len(points) < 50:
        return None
    robot_xy = robot_pose[:2]
    P = points[(points[:, 2] > 0.30) & (points[:, 2] < 1.8)]
    P = P[in_zone(P[:, :2])]
    c, s = math.cos(robot_pose[2]), math.sin(robot_pose[2])
    dx, dy = P[:, 0] - robot_xy[0], P[:, 1] - robot_xy[1]
    u, v = c * dx + s * dy, -s * dx + c * dy
    P = P[~((u > exclude[0]) & (u < exclude[1]) & (np.abs(v) < exclude[2]))]
    if len(P) < 30:
        return None

    res = C.GRID_RES
    x0, y0 = P[:, 0].min(), P[:, 1].min()
    ix = ((P[:, 0] - x0) / res).astype(int)
    iy = ((P[:, 1] - y0) / res).astype(int)
    H = np.full((ix.max() + 1, iy.max() + 1), -1.0)
    np.maximum.at(H, (ix, iy), P[:, 2])
    occ = H > 0
    lab, n = ndimage.label(ndimage.binary_dilation(occ, iterations=2))
    lab[~occ] = 0

    cands = []
    for k in range(1, n + 1):
        cells = np.argwhere(lab == k)
        if len(cells) < C.MIN_TABLE_CELLS:
            continue
        hs = H[cells[:, 0], cells[:, 1]]
        if obstacles is not None:
            cxy_all = np.c_[x0 + (cells[:, 0] + 0.5) * res, y0 + (cells[:, 1] + 0.5) * res]
            obstacles.append((min_area_rect(cxy_all), len(cells)))
        # высота столешницы: самая частая высота в диапазоне стола
        tz_mask = (hs > C.TABLE_Z_RANGE[0]) & (hs < C.TABLE_Z_RANGE[1])
        if tz_mask.sum() < C.MIN_TABLE_CELLS:
            continue
        hist, edges = np.histogram(hs[tz_mask], bins=np.arange(C.TABLE_Z_RANGE[0], C.TABLE_Z_RANGE[1] + 0.02, 0.02))
        j = int(np.argmax(hist))
        near = tz_mask & (np.abs(hs - (edges[j] + 0.01)) < 0.03)
        table_z = float(np.median(hs[near]))
        table_cells = cells[np.abs(hs - table_z) < 0.03]
        if len(table_cells) < C.MIN_TABLE_CELLS:
            continue
        # всё, что сильно выше стола, — не наш случай (человек, стена, стойка)
        tall = (hs > table_z + C.BOX_H_RANGE[1] + 0.08).sum()
        if tall > 0.25 * len(cells):
            if debug:
                print(f"  comp {k}: отброшен (высокий объект {tall}/{len(cells)})")
            continue
        bm = (hs > table_z + C.BOX_H_RANGE[0]) & (hs < table_z + C.BOX_H_RANGE[1])
        box_cells = cells[bm]
        if len(box_cells) < C.MIN_BOX_CELLS:
            if debug:
                print(f"  comp {k}: стол z={table_z:.2f}, коробки нет")
            continue
        # самый крупный кластер ячеек коробки
        B = np.zeros_like(occ)
        B[box_cells[:, 0], box_cells[:, 1]] = True
        bl, bn = ndimage.label(ndimage.binary_dilation(B, iterations=1))
        bl[~B] = 0
        sizes = ndimage.sum(B, bl, range(1, bn + 1))
        kb = int(np.argmax(sizes)) + 1
        box_cells = np.argwhere(bl == kb)
        bxy = np.c_[x0 + (box_cells[:, 0] + 0.5) * res, y0 + (box_cells[:, 1] + 0.5) * res]
        bh = H[box_cells[:, 0], box_cells[:, 1]]
        top = float(np.percentile(bh, 80))
        # точки верхней грани -> центр и ориентация
        sel = (np.abs(P[:, 2] - top) < 0.035)
        cxy = bxy.mean(0)
        sel &= ((P[:, 0] - cxy[0]) ** 2 + (P[:, 1] - cxy[1]) ** 2) < 0.30 ** 2
        topP = P[sel, :2]
        if len(topP) < 8:
            topP = bxy
        r = min_area_rect(topP)
        ext = max(r.w, r.h)
        if not (0.08 < ext < 0.50):
            if debug:
                print(f"  comp {k}: объект на столе неподходящего размера {r.w:.2f}x{r.h:.2f}")
            continue
        # центр: если видна только часть грани, достраиваем до известного размера
        center = np.array([r.cx, r.cy])
        if C.SENSOR == "camera":
            # камера смотрит вниз: дальнюю часть верхней грани срезает край кадра —
            # достраиваем от видимого ближнего края на половину коробки вглубь
            dv = center - np.asarray(robot_xy, float)
            dv /= max(np.linalg.norm(dv), 1e-6)
            along = (topP - np.asarray(robot_xy, float)) @ dv
            nv = np.array([-dv[1], dv[0]])
            lat = (topP - np.asarray(robot_xy, float)) @ nv
            near = float(np.percentile(along, 3))
            if float(np.percentile(along, 97)) - near < C.BOX_SIZE[0] - 0.03:
                center = (np.asarray(robot_xy, float) + (near + C.BOX_SIZE[0] / 2) * dv
                          + float((np.percentile(lat, 5) + np.percentile(lat, 95)) / 2) * nv)
        txy = np.c_[x0 + (table_cells[:, 0] + 0.5) * res, y0 + (table_cells[:, 1] + 0.5) * res]
        table = min_area_rect(np.vstack([txy, bxy]))
        box_h = top - table_z
        cands.append(Detection(
            box=np.array([center[0], center[1], table_z + box_h / 2]),
            box_yaw=r.yaw, box_size=(r.w, r.h), box_top=top, table_z=table_z, table=table,
            n_table=len(table_cells), n_box=len(box_cells)))
        if debug:
            print(f"  comp {k}: СТОЛ z={table_z:.2f} ({len(table_cells)} яч.), коробка "
                  f"({center[0]:+.2f},{center[1]:+.2f}) h={box_h:.2f} {r.w:.2f}x{r.h:.2f}")
    if not cands:
        return None
    # ближайший к роботу кандидат
    return min(cands, key=lambda c: (c.box[0] - robot_xy[0]) ** 2 + (c.box[1] - robot_xy[1]) ** 2)


class ScanBuffer:
    """Накопление облаков за последние T секунд в системе старта
    (MID-360 сканирует неповторяющимся узором: за 0.5-1 с покрытие плотнее)."""

    def __init__(self, horizon=C.SCAN_HORIZON):
        self.horizon = horizon
        self.items = []

    def clear(self):
        self.items = []

    def add(self, stamp, pts_base, pose):
        x, y, yaw = pose
        c, s = math.cos(yaw), math.sin(yaw)
        P = np.empty_like(pts_base)
        P[:, 0] = x + c * pts_base[:, 0] - s * pts_base[:, 1]
        P[:, 1] = y + s * pts_base[:, 0] + c * pts_base[:, 1]
        P[:, 2] = pts_base[:, 2]
        self.items.append((stamp, P))
        self.items = [it for it in self.items if stamp - it[0] <= self.horizon]

    def points(self, horizon=None):
        """Все точки буфера; horizon — только за последние horizon секунд."""
        if not self.items:
            return None
        if horizon is None:
            return np.vstack([p for _, p in self.items])
        t1 = self.items[-1][0]
        return np.vstack([p for t, p in self.items if t1 - t <= horizon])

    def span(self):
        return self.items[-1][0] - self.items[0][0] if self.items else 0.0


def find_table_candidate(points, robot_xy=None):
    """Стол издалека — по ножкам: камера видит пол до ~2.5 м, но столешницу только с ~1 м.
    Точки внутри зоны ниже столешницы (0.08..TABLE_Z_RANGE[0]) кластеризуются с радиусом
    ~0.35 м (ножки одного стола сливаются). Возвращает (центр xy, число ячеек) самого
    крупного кластера размером со стол, или None."""
    if points is None or len(points) < 20:
        return None
    high = points[(points[:, 2] > 1.05) & (points[:, 2] < 2.0), :2]
    P = points[(points[:, 2] > 0.08) & (points[:, 2] < C.TABLE_Z_RANGE[0] - 0.02)]
    P = P[in_zone(P[:, :2], 0.15)]
    if len(P) < 15:
        return None
    res = 0.05
    x0, y0 = P[:, 0].min(), P[:, 1].min()
    ix = ((P[:, 0] - x0) / res).astype(int)
    iy = ((P[:, 1] - y0) / res).astype(int)
    cnt = np.zeros((ix.max() + 1, iy.max() + 1), int)
    np.add.at(cnt, (ix, iy), 1)
    occ = cnt >= 2
    lab, n = ndimage.label(ndimage.binary_dilation(occ, iterations=7))
    lab[~occ] = 0
    best = None
    for k in range(1, n + 1):
        cells = np.argwhere(lab == k)
        if len(cells) < 3:
            continue
        xy = np.c_[x0 + (cells[:, 0] + 0.5) * res, y0 + (cells[:, 1] + 0.5) * res]
        ext = xy.max(0) - xy.min(0)
        if ext.max() > 1.15:                      # не стол 70x70 (остатки стенки, кейс и т.п.)
            continue
        c = (xy.max(0) + xy.min(0)) / 2
        # человек: ноги похожи на ножки стола, но над ними есть корпус выше 1.05 м
        # (над столом выше коробки ~0.95 м ничего нет)
        lo_, hi_ = xy.min(0) - 0.10, xy.max(0) + 0.10
        if np.count_nonzero(np.all((high >= lo_) & (high <= hi_), axis=1)) >= 10:
            continue
        if best is None or len(cells) > best[1]:
            best = (c, len(cells))
    return best


@dataclass
class Person:
    xy: np.ndarray       # центр (x, y) в системе старта
    top: float           # верхняя видимая точка, м
    width: float         # размер пятна, м
    n: int               # число точек


def detect_people(points, center, radius, robot_pose=None, exclude=C.SELF_BOX_ARMS, debug=False):
    """Люди рядом с точкой center (в радиусе radius), без учёта границ зоны —
    член команды обычно стоит за линией старта.
    Человек = компактный объект выше 1 м (торс/плечи/голова, верх > PERSON_MIN_TOP,
    размер 0.15..0.8 м) с ногами под ним (точки ниже 0.6 м в радиусе 0.4 м).
    Столы ниже 1 м, стойка крана — слишком тонкая.
    Возвращает список Person, ближайшие к center первыми."""
    if points is None or len(points) < 30:
        return []
    P = points[(points[:, 2] > 0.30) & (points[:, 2] < 2.2)]
    d = np.hypot(P[:, 0] - center[0], P[:, 1] - center[1])
    P = P[d < radius]
    if robot_pose is not None and len(P):
        c, s = math.cos(robot_pose[2]), math.sin(robot_pose[2])
        dx, dy = P[:, 0] - robot_pose[0], P[:, 1] - robot_pose[1]
        u, v = c * dx + s * dy, -s * dx + c * dy
        P = P[~((u > exclude[0]) & (u < exclude[1]) & (np.abs(v) < exclude[2]))]
    if len(P) < 30:
        return []
    # Кластеризуем только верх тела (z > 1.0): столы (с коробкой/ноутбуком) туда не
    # достают, и человек рядом со столом не "склеивается" с ним. Потом проверяем ноги.
    U = P[P[:, 2] > 1.0]
    if len(U) < 10:
        return []
    res = 0.05
    x0, y0 = U[:, 0].min(), U[:, 1].min()
    ix = ((U[:, 0] - x0) / res).astype(int)
    iy = ((U[:, 1] - y0) / res).astype(int)
    occ = np.zeros((ix.max() + 1, iy.max() + 1), bool)
    occ[ix, iy] = True
    lab, n = ndimage.label(ndimage.binary_dilation(occ, iterations=1))
    pl = lab[ix, iy]
    low_pts = P[P[:, 2] < 0.6, :2]
    out = []
    for k in range(1, n + 1):
        Q = U[pl == k]
        if len(Q) < 10:
            continue
        top = float(Q[:, 2].max())
        r = min_area_rect(Q[:, :2])
        ext, thin = max(r.w, r.h), min(r.w, r.h)
        legs = int((np.hypot(low_pts[:, 0] - r.cx, low_pts[:, 1] - r.cy) < 0.4).sum()) if len(low_pts) else 0
        ok = (C.PERSON_MIN_TOP < top < 2.15 and 0.15 < ext < 0.8 and thin > 0.06 and legs >= 5)
        if debug:
            print(f"  объект ({r.cx:+.2f},{r.cy:+.2f}) верх {top:.2f} {r.w:.2f}x{r.h:.2f} "
                  f"точек ног {legs} -> {'ЧЕЛОВЕК' if ok else 'нет'}")
        if ok:
            out.append(Person(np.array([r.cx, r.cy]), top, ext, len(Q)))
    out.sort(key=lambda p: np.hypot(p.xy[0] - center[0], p.xy[1] - center[1]))
    return out
