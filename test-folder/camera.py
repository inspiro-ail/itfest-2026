"""Камера робота: кадры с cam_server.py, перевод глубины в точки системы базы,
поиск коробки через OpenCV (цвет + высота над столом), край стола, калибровка по полу,
живое окно (в отдельном процессе — его падение не трогает управление роботом)."""
import io
import math
import os
import sys
import threading
import time
import urllib.request
from dataclasses import dataclass

import numpy as np

import config as C
from arms import rot_rpy


@dataclass
class Frame:
    jpg: bytes
    depth: np.ndarray        # м, 0 — нет данных; выровнена по цвету
    K: np.ndarray            # fx, fy, cx, cy
    t: float                 # time.monotonic() получения
    stamp: float = 0.0       # время кадра на роботе (одинаковое — тот же кадр)

    @property
    def h(self):
        return self.depth.shape[0]

    @property
    def w(self):
        return self.depth.shape[1]


def fetch_frame(url=None, timeout=None):
    data = urllib.request.urlopen(url or C.CAM_URL, timeout=timeout or C.CAM_TIMEOUT).read()
    z = np.load(io.BytesIO(data))
    depth = z["depth"].astype(np.float32) * float(z["depth_scale"])
    return Frame(z["color_jpg"].tobytes(), depth, np.asarray(z["K"], float), time.monotonic(), float(z["stamp"]))


class Geometry:
    """Камера -> система базы. Положение камеры на торсе — из модели G1 + CAM_XYZ/CAM_RPY;
    наклон таза — по IMU; поправки наклона камеры и высоты таза — по полу на старте."""

    def __init__(self, kin, tilt_fn=lambda: (0.0, 0.0)):
        self.tilt_fn = tilt_fn
        self.R_cp, self.t_cp = kin.camera_in_pelvis()
        self.dpitch = 0.0                      # поправка наклона камеры (по полу)
        self.pelvis_h = C.PELVIS_HEIGHT
        self.table_z = C.TABLE_H               # последняя высота столешницы по кадру
        self.calibrated = False

    def transform(self, tilt=None):
        r, p = self.tilt_fn() if tilt is None else tilt
        Rl = rot_rpy(r, p, 0.0)
        R = Rl @ self.R_cp @ rot_rpy(0.0, self.dpitch, 0.0)
        t = Rl @ self.t_cp + np.array([0.0, 0.0, self.pelvis_h])
        return R, t

    @staticmethod
    def cam_points(f, step):
        """Точки в системе камеры (x вперёд, y влево, z вверх): (H', W', 3) и маска."""
        fx, fy, cx, cy = f.K
        D = f.depth[::step, ::step]
        vv, uu = np.mgrid[0:f.h:step, 0:f.w:step]
        Pc = np.stack([D, -(uu - cx) / fx * D, -(vv - cy) / fy * D], axis=-1)
        return Pc, (D > 0.15) & (D < 4.0)

    def base_points(self, f, step=2, tilt=None):
        Pc, valid = self.cam_points(f, step)
        R, t = self.transform(tilt)
        return Pc @ R.T + t, valid

    def calibrate(self, frames, tilt, log=print):
        """Пол перед роботом: подбираем поправку наклона камеры (пол горизонтален) и высоту
        таза (пол на z=0). Робот стоит неподвижно, перед ним хотя бы 1–2 м свободного пола."""
        Ps = [self.cam_points(f, 4) for f in frames]
        Pc = np.concatenate([P[v] for P, v in Ps])
        if len(Pc) < 500:
            log("[камера] калибровка: мало точек глубины — оставляю значения из config")
            return False
        best = None
        for dp in np.arange(-0.15, 0.1501, 0.005):
            self.dpitch = dp
            R, t = self.transform(tilt)
            P = Pc @ R.T + t
            F = P[(P[:, 0] > 0.7) & (P[:, 0] < 3.5) & (np.abs(P[:, 1]) < 1.0)]
            if len(F) < 300:
                continue
            z = F[:, 2]
            lo = np.percentile(z, 30)                  # пол — нижняя плотная часть
            Fz = F[np.abs(z - lo) < 0.06]
            if len(Fz) < 200:
                continue
            a = np.polyfit(Fz[:, 0], Fz[:, 2], 1)[0]   # наклон пола вдоль x
            score = abs(a)
            if best is None or score < best[0]:
                best = (score, dp, float(np.median(Fz[:, 2])), len(Fz))
        if best is None:
            self.dpitch = 0.0
            log("[камера] калибровка: пол не найден (перед роботом стол/люди?) — значения из config")
            return False
        _, dp, z_floor, n = best
        self.dpitch = float(dp)
        self.pelvis_h = float(self.pelvis_h - z_floor)
        self.calibrated = True
        log(f"[камера] калибровка по полу: наклон камеры {C.CAM_RPY[1] + dp:.3f} рад "
            f"(config {C.CAM_RPY[1]:.3f}), высота таза {self.pelvis_h:.3f} м, точек пола {n}")
        if abs(dp) > 0.12 or not 0.6 < self.pelvis_h < 0.9:
            log("[камера] ВНИМАНИЕ: поправка большая — проверьте CAM_RPY и что перед роботом пол")
        return True


@dataclass
class Box:
    xyz: np.ndarray          # центр коробки, система базы (z от пола)
    yaw: float               # поворот грани коробки относительно оси x робота, рад (-pi/4..pi/4)
    yaw_ok: bool             # верх коробки виден целиком — yaw надёжный
    n: int                   # точек
    bbox: tuple              # (x, y, w, h) в пикселях кадра
    edge_x: float            # край стола перед роботом (x), м; nan — не виден


def detect_box(f, geo, tilt=None, step=2):
    """Коробка = пиксели цвета BOX_HSV, которые по глубине на высоте коробки над столом.
    Возвращает (Box или None, маска цвета в разрешении step) — маска для окна."""
    import cv2
    img = cv2.imdecode(np.frombuffer(f.jpg, np.uint8), cv2.IMREAD_COLOR)
    if img.shape[:2] != f.depth.shape:
        img = cv2.resize(img, (f.w, f.h))
    hsv = cv2.cvtColor(img[::step, ::step], cv2.COLOR_BGR2HSV)
    color = cv2.inRange(hsv, np.array(C.BOX_HSV_LO, np.uint8), np.array(C.BOX_HSV_HI, np.uint8)) > 0
    P, valid = geo.base_points(f, step, tilt)
    table_z = table_height(P, valid, color)
    h = P[..., 2] - table_z
    # только выше столешницы: сама столешница (а деревянный стол тоже коричневый!) и
    # края коробки, «растёкшиеся» в JPEG на стол позади, в пятно не попадают
    mask = (color & valid & (h > C.BOX_Z_BAND[0]) & (h < C.BOX_Z_BAND[1])).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    best = None
    for k in range(1, n):
        if stats[k, cv2.CC_STAT_AREA] * step * step < C.BOX_MIN_PIXELS:
            continue
        Q = P[lab == k]
        ext = np.percentile(Q[:, :2], 97, axis=0) - np.percentile(Q[:, :2], 3, axis=0)
        if not (C.BOX_EXTENT[0] < ext.max() < C.BOX_EXTENT[1]):
            continue
        if best is None or len(Q) > len(best[0]):
            best = (Q, stats[k, :4] * step)
    edge = table_edge(P, valid, h, color)
    if edge == edge and edge < view_limit(f, geo, table_z, tilt) + 0.04:
        edge = float("nan")          # край ниже кадра: видна только граница обзора, не край стола
    geo.table_z = table_z
    if best is None:
        return None, color, edge
    Q, bb = best
    if edge != edge:
        # тёмная столешница может не давать глубины: край — по цвету (тёмный стол под коробкой,
        # дальше светлый пол), луч через эту строку кадра до высоты столешницы
        edge = table_edge_color(img, bb, f, geo, table_z, tilt)
    xyz, yaw, yaw_ok = box_pose(Q)
    return Box(xyz, yaw, yaw_ok, len(Q), tuple(int(v) for v in bb), edge), color, edge


def table_edge_color(img, bb, f, geo, z, tilt=None):
    """Край стола по яркости: под коробкой столешница тёмная (TABLE_DARK_V), ниже края — пол.
    nan — край ниже кадра или стол не тёмный."""
    import cv2
    x, y, w, h = bb
    u0, u1 = x + w // 4, x + 3 * w // 4
    r0 = min(y + h + 4, f.h - 1)
    if u1 <= u0 or r0 >= f.h - 5:
        return float("nan")
    hsv = cv2.cvtColor(img[r0:, u0:u1], cv2.COLOR_BGR2HSV)
    dark = (hsv[..., 2] < C.TABLE_DARK_V).mean(axis=1)          # доля тёмных пикселей по строкам
    if len(dark) < 6 or dark[:5].mean() < 0.6:                 # прямо под коробкой не тёмный стол
        return float("nan")
    light = np.nonzero(dark < 0.3)[0]
    if len(light) == 0 or light[0] >= len(dark) - 3:
        return float("nan")                                    # стол до низа кадра: край не виден
    r = r0 + int(light[0])
    fx, fy, cx, cy = f.K
    R, t = geo.transform(tilt)
    d = R @ np.array([1.0, -((u0 + u1) / 2 - cx) / fx, -(r - cy) / fy])
    if d[2] >= -1e-6:
        return float("nan")
    return float(t[0] + (z - t[2]) / d[2] * d[0])


def view_limit(f, geo, z, tilt=None):
    """Ближайшая видимая камерой точка на высоте z (нижний край кадра по центру), x в базе."""
    fx, fy, cx, cy = f.K
    R, t = geo.transform(tilt)
    d = R @ np.array([1.0, 0.0, -(f.h - 1 - cy) / fy])
    if d[2] >= -1e-6:
        return 0.0
    return float(t[0] + (z - t[2]) / d[2] * d[0])


def table_height(P, valid, color):
    """Высота столешницы по кадру: самый плотный горизонтальный слой точек на высоте
    0.6..0.95 м (не цвета коробки). Не найден — TABLE_H из config."""
    z = P[..., 2][valid & ~color]
    z = z[(z > 0.6) & (z < 0.95)]
    if len(z) < 300:
        return C.TABLE_H
    hist, edges = np.histogram(z, bins=np.arange(0.6, 0.951, 0.01))
    k = int(np.argmax(hist))
    if hist[k] < 200:
        return C.TABLE_H
    sel = z[(z >= edges[k] - 0.01) & (z < edges[k + 1] + 0.01)]
    return float(np.median(sel))


def box_pose(Q):
    """Центр и поворот коробки по её точкам. Камера смотрит сверху-спереди: верх коробки
    виден — центр и поворот берутся по верхней грани; если её мало — ближняя грань + полкоробки."""
    import cv2
    hw = C.BOX_SIZE[0] / 2
    z_top = float(np.percentile(Q[:, 2], 95))
    top = Q[Q[:, 2] > z_top - 0.03]
    zc = z_top - C.BOX_SIZE[2] / 2
    if len(top) >= 30:
        (cx, cy), (w, l), ang = cv2.minAreaRect(top[:, :2].astype(np.float32))
        yaw = math.radians(ang)
        yaw = (yaw + math.pi / 4) % (math.pi / 2) - math.pi / 4
        if min(w, l) > 0.7 * C.BOX_SIZE[0]:                 # верх виден почти целиком
            return np.array([cx, cy, zc]), yaw, True
    # ближняя грань (передний край по x) + половина коробки вглубь
    x_near = float(np.percentile(Q[:, 0], 3))
    y_mid = float((np.percentile(Q[:, 1], 5) + np.percentile(Q[:, 1], 95)) / 2)
    return np.array([x_near + hw, y_mid, zc]), 0.0, False


def table_edge(P, valid, h, color):
    """x ближнего края столешницы прямо перед роботом (|y| < 0.35 м), nan — не виден."""
    T = P[valid & (np.abs(h) < 0.03) & ~color]
    T = T[(np.abs(T[:, 1]) < 0.35) & (T[:, 0] > 0.05) & (T[:, 0] < 3.0)]
    if len(T) < 40:
        return float("nan")
    return float(np.percentile(T[:, 0], 3))


# ---------------------------------------------------------------- живое окно
class Viewer:
    """Окно в отдельном процессе: кадр, маска цвета (зелёный), рамка коробки (жёлтая), текст.
    Без экрана (Linux без DISPLAY) не открывается. q/Esc — закрыть окно, робот продолжает."""

    def __init__(self, log=print):
        import multiprocessing as mp
        self.proc = None
        self._box, self._box_t, self._text = None, 0.0, ""
        if sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
            log("[окно] нет экрана (DISPLAY) — без окна")
            return
        ctx = mp.get_context("spawn")
        self.q = ctx.Queue(maxsize=2)
        self.q.cancel_join_thread()
        self.proc = ctx.Process(target=_viewer_main, args=(self.q,), daemon=True)
        self.proc.start()

    def set_overlay(self, box=None, text=None):
        """Последний результат поиска коробки (рамка) и строка состояния — рисуются поверх видео."""
        if box is not None:
            self._box, self._box_t = box, time.monotonic()
        if text is not None:
            self._text = text

    def live(self, f):
        """Каждый новый кадр камеры (вызывается из потока FrameGrabber): видео в реальном времени."""
        if self.proc is None or not self.proc.is_alive():
            return
        box = self._box if time.monotonic() - self._box_t < 0.7 else None
        d = np.clip(np.nan_to_num(f.depth[::2, ::2]) * 1000, 0, 65535).astype(np.uint16)
        pk = dict(jpg=f.jpg, depth=d, bbox=None if box is None else box.bbox,
                  label=None if box is None else
                  f"box fwd {box.xyz[0]:.2f} left {box.xyz[1]:+.2f} yaw {math.degrees(box.yaw):+.0f}",
                  text=self._text, age=time.monotonic() - f.t)
        try:
            self.q.put_nowait(pk)
        except Exception:
            pass                                 # окно не успевает — кадр пропускаем

    def close(self):
        if self.proc is not None:
            try:
                self.q.put_nowait(None)
            except Exception:
                pass
            self.proc.join(timeout=2.0)
            if self.proc.is_alive():
                self.proc.terminate()


def _viewer_main(q):
    import queue
    import multiprocessing as mp
    try:
        import cv2
        cv2.namedWindow("G1 camera", cv2.WINDOW_NORMAL)
    except BaseException as e:
        print(f"[окно] не открылось: {e}", flush=True)
        return
    parent = mp.parent_process()
    fps, t_prev = 0.0, time.monotonic()
    try:
        while parent is None or parent.is_alive():
            try:
                pk = q.get(timeout=0.05)
            except queue.Empty:
                pk = False
            if pk is None:
                break
            if pk:
                img = cv2.imdecode(np.frombuffer(pk["jpg"], np.uint8), cv2.IMREAD_COLOR)
                # цвет коробки — на каждом кадре здесь же (не отстаёт от видео)
                m = cv2.inRange(cv2.cvtColor(img, cv2.COLOR_BGR2HSV), np.array(C.BOX_HSV_LO, np.uint8),
                                np.array(C.BOX_HSV_HI, np.uint8))
                m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
                fps = 0.9 * fps + 0.1 / max(time.monotonic() - t_prev, 1e-3)
                t_prev = time.monotonic()
                img[m] = (0.5 * img[m] + 0.5 * np.array([0, 255, 0])).astype(np.uint8)
                if pk["bbox"] is not None:
                    x, y, w, h = pk["bbox"]
                    cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 255), 2)
                    cv2.putText(img, pk["label"], (x, max(15, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
                d = pk["depth"].astype(np.float32) / 1000.0
                dv = cv2.applyColorMap(np.clip(d / 3.0 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
                dv[d <= 0] = 0
                dv = cv2.resize(dv, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
                view = np.hstack([img, dv])
                band = np.zeros((44, view.shape[1], 3), np.uint8)
                cv2.putText(band, f"{time.strftime('%H:%M:%S')}  {fps:4.1f} fps  frame age {pk['age'] * 1000:.0f} ms  "
                            f"green = box colour, yellow = box", (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
                cv2.putText(band, pk["text"][:110], (8, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                cv2.imshow("G1 camera", np.vstack([band, view]))
            if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                break
            try:
                if cv2.getWindowProperty("G1 camera", cv2.WND_PROP_VISIBLE) < 1:
                    break
            except Exception:
                pass
    except KeyboardInterrupt:
        pass
    finally:
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass


class FrameGrabber:
    """Кадры в фоне (запрос по сети не тормозит цикл миссии); latest() — свежий кадр."""

    def __init__(self, url=None, log=print, on_frame=None):
        self.url, self.log, self.on_frame = url or C.CAM_URL, log, on_frame
        self.lock = threading.Lock()
        self._f = None
        self._err_t = 0.0
        self.running = True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while self.running:
            try:
                f = fetch_frame(self.url)
                with self.lock:
                    same = self._f is not None and f.stamp == self._f.stamp
                    if not same:
                        self._f = f
                if same:                            # cam_server отдал тот же кадр — подождать новый
                    time.sleep(0.01)
                    continue
                if self.on_frame is not None:
                    try:
                        self.on_frame(f)
                    except Exception:
                        pass
            except Exception as e:
                if time.monotonic() - self._err_t > 5.0:
                    self._err_t = time.monotonic()
                    self.log(f"[камера] нет кадра с {self.url}: {e}")
                time.sleep(0.3)

    def latest(self, max_age=1.0):
        with self.lock:
            f = self._f
        return f if f is not None and time.monotonic() - f.t < max_age else None
