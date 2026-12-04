"""Поиск коробки по фото: кадр с камеры робота -> Gemini (рамка коробки) -> глубина
под рамкой -> координаты коробки в системе робота и в системе старта.

Камера: RealSense D435i в голове G1, кадры отдаёт cam_server.py на роботе (CAM_URL).
Ключ Gemini: переменная окружения GEMINI_API_KEY или файл g1_mission/.gemini_key.
"""
import base64
import io
import json
import math
import os
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

import numpy as np

from . import config as C

HERE = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.path.join(HERE, "logs")


def rot_rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    return Rz @ Ry @ Rx


def gemini_key():
    k = os.environ.get("GEMINI_API_KEY", "").strip()
    if k:
        return k
    path = os.path.join(HERE, C.GEMINI_KEY_FILE)
    if os.path.exists(path):
        return open(path, encoding="utf-8").read().strip()
    return None


# ---------------------------------------------------------------- кадр
@dataclass
class Frame:
    jpg: bytes                 # JPEG для Gemini
    w: int
    h: int
    depth: np.ndarray          # глубина, м (0 — нет данных), выровнена по цвету; может быть None
    K: np.ndarray              # fx, fy, cx, cy
    stamp: float


def fetch_frame(url=None, timeout=3.0):
    """Кадр с cam_server.py на роботе."""
    data = urllib.request.urlopen(url or C.CAM_URL, timeout=timeout).read()
    z = np.load(io.BytesIO(data))
    jpg = z["color_jpg"].tobytes()
    depth = z["depth"].astype(np.float32) * float(z["depth_scale"])
    h, w = depth.shape
    return Frame(jpg, w, h, depth, np.asarray(z["K"], float), float(z["stamp"]))


# ---------------------------------------------------------------- Gemini
_MODEL_OK = None     # модель, которая ответила (после перебора запасных)


def gemini_boxes(jpg, key=None, model=None, prompt=None, timeout=None):
    """Рамки коробок от Gemini: список (label, (ymin, xmin, ymax, xmax) в 0..1000)."""
    global _MODEL_OK
    if model is None and _MODEL_OK is None:
        for mname in (C.GEMINI_MODEL,) + tuple(C.GEMINI_FALLBACK):
            try:
                out = gemini_boxes(jpg, key, mname, prompt, timeout)
                _MODEL_OK = mname
                return out
            except RuntimeError as e:
                if "HTTP 404" not in str(e):
                    raise
        raise RuntimeError("ни одна модель Gemini из config недоступна")
    model = model or _MODEL_OK
    key = key or gemini_key()
    if not key:
        raise RuntimeError("нет ключа Gemini (GEMINI_API_KEY или g1_mission/.gemini_key)")
    body = {
        "contents": [{"parts": [
            {"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(jpg).decode()}},
            {"text": prompt or C.VISION_PROMPT},
        ]}],
        "generationConfig": {"temperature": 0.0, "responseMimeType": "application/json"},
    }
    req = urllib.request.Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        data=json.dumps(body).encode(), method="POST",
        headers={"Content-Type": "application/json", "x-goog-api-key": key})
    try:
        resp = json.load(urllib.request.urlopen(req, timeout=timeout or C.GEMINI_TIMEOUT))
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"Gemini HTTP {e.code}: {e.read()[:300].decode(errors='replace')}")
    text = "".join(p.get("text", "") for c in resp.get("candidates", [])[:1]
                   for p in c.get("content", {}).get("parts", []))
    text = text.strip().strip("`")
    if text.startswith("json"):
        text = text[4:]
    try:
        items = json.loads(text) if text else []
    except json.JSONDecodeError:
        return []
    if isinstance(items, dict):
        items = [items]
    out = []
    for it in items:
        b = it.get("box_2d") if isinstance(it, dict) else None
        if b and len(b) == 4:
            out.append((str(it.get("label", "box")), tuple(float(v) for v in b)))
    return out


# ---------------------------------------------------------------- геометрия
def box_in_camera(frame, b):
    """Центр коробки в системе камеры (x вперёд, y влево, z вверх) по рамке b (0..1000)
    и глубине под ней. None — глубины нет. Второе значение — (u, v) центра рамки."""
    ymin, xmin, ymax, xmax = b
    u0, u1 = xmin / 1000 * frame.w, xmax / 1000 * frame.w
    v0, v1 = ymin / 1000 * frame.h, ymax / 1000 * frame.h
    u, v = (u0 + u1) / 2, (v0 + v1) / 2
    if frame.depth is None:
        return None, (u, v)
    # центральная половина рамки: края — фон и стол
    du, dv = (u1 - u0) / 4, (v1 - v0) / 4
    D = frame.depth[int(max(v - dv, 0)):int(min(v + dv, frame.h - 1)) + 1,
                    int(max(u - du, 0)):int(min(u + du, frame.w - 1)) + 1]
    D = D[(D > 0.2) & (D < 6.0)]
    if len(D) < 10:
        return None, (u, v)
    d = float(np.percentile(D, 40)) + C.BOX_SIZE[0] / 2 * 0.8     # передняя грань -> центр
    fx, fy, cx, cy = frame.K
    xo, yo = (u - cx) / fx * d, (v - cy) / fy * d                # оптическая система
    return np.array([d, -xo, -yo]), (u, v)


def ray_in_camera(frame, uv):
    """Направление луча через пиксель (система камеры)."""
    fx, fy, cx, cy = frame.K
    r = np.array([1.0, -(uv[0] - cx) / fx, -(uv[1] - cy) / fy])
    return r / np.linalg.norm(r)


class CamToBase:
    """Камера -> система робота на полу (x вперёд, y влево, z вверх от пола), та же цепочка,
    что у лидара в real_robot.to_base: камера -> torso_link -> таз -> горизонт по IMU."""

    def __init__(self, kin, waist_fn=lambda: np.zeros(3), tilt_fn=lambda: (0.0, 0.0),
                 height_fn=lambda: C.PELVIS_HEIGHT, rpy=None):
        self.kin = kin             # отдельный экземпляр ArmKinematics (не из главного потока)
        self.waist_fn, self.tilt_fn, self.height_fn = waist_fn, tilt_fn, height_fn
        self.R_cam = rot_rpy(*(rpy or C.CAM_RPY))
        self.t_cam = np.array(C.CAM_XYZ, float)

    def transform(self):
        tp, tR = self.kin.body_pose("torso_link", self.waist_fn())
        r, p = self.tilt_fn()
        Rl = rot_rpy(r, p, 0.0)
        R = Rl @ tR @ self.R_cam
        t = Rl @ (tR @ self.t_cam + tp) + np.array([0, 0, self.height_fn() or C.PELVIS_HEIGHT])
        return R, t

    def point(self, pc):
        R, t = self.transform()
        return R @ pc + t

    def ray_to_height(self, rc, z):
        """Точка луча (направление rc в системе камеры) на высоте z над полом."""
        R, t = self.transform()
        d = R @ rc
        if d[2] > -1e-3:
            return None
        k = (z - t[2]) / d[2]
        return t + k * d if k > 0 else None


def locate(frame, boxes, cam2base):
    """Самая крупная рамка -> (точка в системе робота, рамка, способ) или None."""
    if not boxes:
        return None
    label, b = max(boxes, key=lambda it: (it[1][2] - it[1][0]) * (it[1][3] - it[1][1]))
    pc, uv = box_in_camera(frame, b)
    if pc is not None:
        return cam2base.point(pc), b, "глубина"
    p = cam2base.ray_to_height(ray_in_camera(frame, uv), C.TABLE_H + C.BOX_SIZE[2] / 2)
    return (p, b, "луч до высоты стола") if p is not None else None


def save_annotated(frame, b, text, path):
    try:
        import cv2
        img = cv2.imdecode(np.frombuffer(frame.jpg, np.uint8), cv2.IMREAD_COLOR)
        if b is not None:
            ymin, xmin, ymax, xmax = b
            p0 = (int(xmin / 1000 * frame.w), int(ymin / 1000 * frame.h))
            p1 = (int(xmax / 1000 * frame.w), int(ymax / 1000 * frame.h))
            cv2.rectangle(img, p0, p1, (0, 255, 0), 2)
        cv2.putText(img, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.imwrite(path, img)
    except Exception:
        pass


# ---------------------------------------------------------------- OpenCV
def depth_to_base(frame, cam2base, step=2):
    """Облако точек из глубины (через пиксель step) в системе робота: (H', W', 3) и маска."""
    fx, fy, cx, cy = frame.K
    D = frame.depth[::step, ::step]
    vv, uu = np.mgrid[0:frame.h:step, 0:frame.w:step]
    xo, yo = (uu - cx) / fx * D, (vv - cy) / fy * D
    Pc = np.stack([D, -xo, -yo], axis=-1)                  # система камеры: x вперёд, y влево, z вверх
    R, t = cam2base.transform()
    return Pc @ R.T + t, (D > 0.15) & (D < 4.0)


def opencv_box(frame, cam2base, step=2):
    """Коробка = коричневые пиксели (BOX_HSV), которые по глубине лежат на высоте коробки
    над столешницей (BOX_Z_BAND над TABLE_H): столешница, пол и стены отсекаются по высоте,
    другие предметы на столе — по цвету и размеру.
    Возвращает (центр коробки в системе робота, рамка 0..1000, "opencv") или None."""
    import cv2
    if frame.depth is None:
        return None
    img = cv2.imdecode(np.frombuffer(frame.jpg, np.uint8), cv2.IMREAD_COLOR)
    hsv = cv2.cvtColor(img[::step, ::step], cv2.COLOR_BGR2HSV)
    color = cv2.inRange(hsv, np.array(C.BOX_HSV_LO, np.uint8), np.array(C.BOX_HSV_HI, np.uint8)) > 0
    P, valid = depth_to_base(frame, cam2base, step)
    h = P[..., 2] - C.TABLE_H
    mask = (color & valid & (h > C.BOX_Z_BAND[0]) & (h < C.BOX_Z_BAND[1])).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    best = None
    for k in range(1, n):
        if stats[k, cv2.CC_STAT_AREA] < 40:
            continue
        Q = P[lab == k]
        ext = Q[:, :2].max(0) - Q[:, :2].min(0)
        if not (0.08 < ext.max() < 0.50):                  # 24x24 см (видно частично — меньше)
            continue
        if best is None or len(Q) > best[0]:
            x, y, w_, h_ = stats[k, :4]
            b = (y * step / frame.h * 1000, x * step / frame.w * 1000,
                 (y + h_) * step / frame.h * 1000, (x + w_) * step / frame.w * 1000)
            # дальнюю часть коробки кадр часто срезает (камера смотрит вниз): центр =
            # ближний край вдоль направления взгляда + половина коробки
            cam = cam2base.transform()[1][:2]
            dv = Q[:, :2].mean(0) - cam
            dv /= max(np.linalg.norm(dv), 1e-6)
            nv = np.array([-dv[1], dv[0]])
            along, lat = (Q[:, :2] - cam) @ dv, (Q[:, :2] - cam) @ nv
            a0 = float(np.percentile(along, 3)) + C.BOX_SIZE[0] / 2
            l0 = float((np.percentile(lat, 5) + np.percentile(lat, 95)) / 2)
            z = C.TABLE_H + C.BOX_SIZE[2] / 2
            c = np.r_[cam + a0 * dv + l0 * nv, z]
            best = (len(Q), c, b)
    return (best[1], best[2], "opencv") if best is not None else None


# ---------------------------------------------------------------- фоновый поиск
class VisionLocator:
    """Периодически: кадр -> Gemini -> координаты коробки в системе старта.
    grab() — функция, возвращающая Frame; pose_fn() — поза робота (x, y, yaw) в системе
    старта в момент снимка. threaded=False — шаг вызывается вручную (симуляция)."""

    def __init__(self, grab, cam2base, pose_fn, log=print, threaded=True, save_dir=LOG_DIR):
        self.grab, self.c2b, self.pose_fn, self.log = grab, cam2base, pose_fn, log
        self.lock = threading.Lock()
        self._latest = None
        self.n_req = self.n_found = 0
        self.save_dir = save_dir
        self.enabled = True
        self._err_t = 0.0
        self._gem_t = -1e9           # время последнего запроса в Gemini
        self._gem_pause = 0.0        # до какого времени не спрашивать (лимит 429)
        os.makedirs(save_dir, exist_ok=True)
        if threaded:
            threading.Thread(target=self._loop, daemon=True).start()

    def latest(self):
        with self.lock:
            return self._latest

    def _loop(self):
        while True:
            t0 = time.monotonic()
            if self.enabled:
                self.step(time.monotonic)
            time.sleep(max(0.05, C.VISION_PERIOD - (time.monotonic() - t0)))

    def step(self, clock):
        """Снимок -> OpenCV (каждый раз) и Gemini (не чаще GEMINI_PERIOD) -> оценка коробки.
        clock() — время робота (отметка времени оценки)."""
        try:
            frame = self.grab()
        except Exception as e:
            self._error(f"нет кадра с камеры: {e}")
            return None
        pose = np.asarray(self.pose_fn(), float).copy()
        t = clock()
        now = time.monotonic()
        self.n_req += 1
        res = None
        if C.VISION_OPENCV:
            try:
                res = opencv_box(frame, self.c2b)
            except Exception as e:
                self._error(f"OpenCV: {e}")
        gres = None
        if now - self._gem_t >= C.GEMINI_PERIOD and now >= self._gem_pause and gemini_key():
            self._gem_t = now
            try:
                gres = locate(frame, gemini_boxes(frame.jpg), self.c2b)
            except Exception as e:
                msg = str(e)
                if "429" in msg:
                    self._gem_pause = now + C.GEMINI_BACKOFF
                    self.log(f"[камера] Gemini: превышен лимит запросов — пауза {C.GEMINI_BACKOFF:.0f} с")
                else:
                    self._error(f"Gemini: {msg.splitlines()[0][:150]}")
            if gres is not None and res is not None and np.linalg.norm(gres[0][:2] - res[0][:2]) > 0.3:
                self.log(f"[камера] OpenCV и Gemini расходятся: ({res[0][0]:.2f},{res[0][1]:+.2f}) и "
                         f"({gres[0][0]:.2f},{gres[0][1]:+.2f}) м — беру OpenCV")
        if res is None:
            res = gres
        name = os.path.join(self.save_dir, f"vision_{self.n_req % 30:02d}.jpg")
        if res is None:
            if self.n_req % 10 == 1:
                save_annotated(frame, None, "no box", name)
                self.log("[камера] коробки в кадре нет")
            return None
        pb, b, how = res
        c, s = math.cos(pose[2]), math.sin(pose[2])
        xy = np.array([pose[0] + c * pb[0] - s * pb[1], pose[1] + s * pb[0] + c * pb[1]])
        self.n_found += 1
        est = dict(xy=xy, z=float(pb[2]), base=pb, t=t, how=how, n=self.n_found)
        with self.lock:
            self._latest = est
        if self.n_found % 4 == 1 or gres is not None:
            save_annotated(frame, b, f"box: fwd {pb[0]:.2f} left {pb[1]:+.2f} z {pb[2]:.2f} ({how})", name)
            self.log(f"[камера] коробка: впереди {pb[0]:.2f} м, влево {pb[1]:+.2f} м, высота {pb[2]:.2f} м "
                     f"({how}); в системе старта ({xy[0]:+.2f},{xy[1]:+.2f})")
        return est

    def _error(self, msg):
        if time.monotonic() - self._err_t > 5.0:
            self._err_t = time.monotonic()
            self.log(f"[камера] ошибка: {msg}")


# ---------------------------------------------------------------- облако с камеры (вместо лидара)
def frame_cloud(frame, cam2base, step=None, voxel=0.03):
    """Облако точек из глубины в системе робота (как у лидара): z 0.03..2.2 м, прорежено
    по вокселям voxel."""
    P, valid = depth_to_base(frame, cam2base, step or C.CAM_CLOUD_STEP)
    P = P[valid]
    P = P[(P[:, 2] > -0.10) & (P[:, 2] < 2.2)]
    if len(P) == 0:
        return P
    _, idx = np.unique(np.floor(P / voxel).astype(np.int32), axis=0, return_index=True)
    return P[idx]


class CameraCloud:
    """Источник облака для миссии вместо лидара: вызов () -> (точки в системе робота,
    отметка времени) для нового кадра, иначе None. Поправка высоты по полу на старте.
    threaded=True — кадры забираются в фоне (реальный робот), иначе — при вызове
    не чаще CAM_CLOUD_PERIOD (симуляция)."""

    def __init__(self, grab, cam2base, clock, threaded=True, log=print):
        self.grab, self.c2b, self.clock, self.log = grab, cam2base, clock, log
        self.lock = threading.Lock()
        self._frame = None           # (frame, stamp)
        self._used = None
        self._next = 0.0
        self.dz = 0.0                # поправка высоты (по полу)
        self._floor = []
        self.calibrated = False
        self._err_t = 0.0
        self.threaded = threaded
        if threaded:
            threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while True:
            t0 = time.monotonic()
            self._grab_now()
            time.sleep(max(0.02, C.CAM_CLOUD_PERIOD - (time.monotonic() - t0)))

    def _grab_now(self):
        try:
            f = self.grab()
        except Exception as e:
            if time.monotonic() - self._err_t > 5.0:
                self._err_t = time.monotonic()
                self.log(f"[камера] нет кадра: {e}")
            return
        with self.lock:
            self._frame = (f, self.clock())

    def latest_frame(self):
        with self.lock:
            if self._frame is None:
                raise RuntimeError("кадров с камеры ещё нет")
            return self._frame[0]

    def __call__(self):
        if not self.threaded and self.clock() >= self._next:
            self._next = self.clock() + C.CAM_CLOUD_PERIOD
            self._grab_now()
        with self.lock:
            item = self._frame
        if item is None or item is self._used:
            return None
        self._used = item
        frame, stamp = item
        P = frame_cloud(frame, self.c2b)
        if not self.calibrated:
            # пол перед роботом: точки около z=0 -> поправка высоты камеры
            F = P[(np.abs(P[:, 2]) < 0.12) & (P[:, 0] > 0.3) & (P[:, 0] < 2.0)]
            if len(F) > 50:
                self._floor.append(float(np.median(F[:, 2])))
            if len(self._floor) >= 5:
                dz = -float(np.median(self._floor))
                self.dz = dz if abs(dz) < 0.10 else 0.0
                self.calibrated = True
                self.log(f"[камера] калибровка по полу: поправка высоты {self.dz * 100:+.1f} см"
                         + ("" if abs(dz) < 0.10 else f" (измерено {dz * 100:+.0f} см — слишком много, "
                                                       f"проверьте CAM_RPY/CAM_XYZ; не применяю)"))
        P = P.copy()
        P[:, 2] += self.dz
        P = P[(P[:, 2] > 0.06) & (P[:, 2] < 2.2)]
        return P, stamp
