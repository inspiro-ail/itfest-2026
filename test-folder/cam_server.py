"""Сервер камеры: запускается НА РОБОТЕ (бортовой компьютер PC2, 192.168.123.164),
к которому подключена RealSense D435i в голове G1. Самостоятельный файл:
скопируйте на робот и запустите:

    scp test-folder/cam_server.py unitree@192.168.123.164:~/      (пароль обычно 123)
    ssh unitree@192.168.123.164
    python3 cam_server.py                 # порт 8090

Нужны pyrealsense2 и numpy (на G1 обычно уже стоят); для JPEG — opencv или Pillow.
Проверка с ноутбука в браузере: http://192.168.123.164:8090/color.jpg

    GET /frame      -> .npz: color_jpg (байты JPEG), depth (uint16, выровнена по цвету),
                       K = (fx, fy, cx, cy), depth_scale (м на единицу), stamp
    GET /color.jpg  -> только картинка

Каждый кадр кодируется один раз (кэш): миссия, поиск коробки и живое окно на ноутбуке
забирают его без повторной работы. Глубина по умолчанию НЕ сжимается: сжатие стоило
~40 мс на ноутбуке и ~100+ мс на процессоре робота на КАЖДЫЙ запрос, и при 7+ запросах/с
кадры шли с опозданием. По кабелю 0.65 МБ на кадр — не проблема; по Wi-Fi: --compress.
"""
import argparse
import io
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None


def encode_jpeg(rgb, quality=85):
    if cv2 is not None:
        ok, buf = cv2.imencode(".jpg", rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])
        return buf.tobytes()
    from PIL import Image
    out = io.BytesIO()
    Image.fromarray(rgb).save(out, format="JPEG", quality=quality)
    return out.getvalue()


class Camera:
    def __init__(self, w, h, fps):
        import pyrealsense2 as rs
        self.rs = rs
        self.pipe = rs.pipeline()
        cfg = rs.config()
        cfg.enable_stream(rs.stream.color, w, h, rs.format.rgb8, fps)
        cfg.enable_stream(rs.stream.depth, w, h, rs.format.z16, fps)
        prof = self.pipe.start(cfg)
        self.depth_scale = prof.get_device().first_depth_sensor().get_depth_scale()
        self.align = rs.align(rs.stream.color)
        intr = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.K = np.array([intr.fx, intr.fy, intr.ppx, intr.ppy], float)
        self.lock = threading.Lock()
        self.latest = None
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while True:
            try:
                fr = self.align.process(self.pipe.wait_for_frames(2000))
                c, d = fr.get_color_frame(), fr.get_depth_frame()
                if not c or not d:
                    continue
                item = (np.asanyarray(c.get_data()).copy(), np.asanyarray(d.get_data()).copy(), time.time())
                with self.lock:
                    self.latest = item
            except Exception as e:          # камера переподключилась и т.п.
                print("камера:", e)
                time.sleep(0.5)

    def get(self):
        with self.lock:
            return self.latest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--compress", action="store_true", help="сжимать глубину (медленно; только для Wi-Fi)")
    a = ap.parse_args()
    cam = Camera(a.width, a.height, a.fps)
    cache = {"stamp": None, "jpg": None, "npz": None}
    cache_lock = threading.Lock()

    def encoded(item, want_npz):
        """(jpg, npz) для кадра; каждый кадр кодируется один раз."""
        rgb, depth, stamp = item
        with cache_lock:
            if cache["stamp"] != stamp:
                cache.update(stamp=stamp, jpg=encode_jpeg(rgb), npz=None)
            if want_npz and cache["npz"] is None:
                out = io.BytesIO()
                (np.savez_compressed if a.compress else np.savez)(
                    out, color_jpg=np.frombuffer(cache["jpg"], np.uint8), depth=depth,
                    K=cam.K, depth_scale=np.float64(cam.depth_scale), stamp=np.float64(stamp))
                cache["npz"] = out.getvalue()
            return cache["jpg"], cache["npz"]

    class H(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            item = cam.get()
            if item is None:
                self.send_error(503, "no frame yet")
                return
            if self.path.startswith("/color.jpg"):
                body, ctype = encoded(item, False)[0], "image/jpeg"
            elif self.path.startswith("/frame"):
                body, ctype = encoded(item, True)[1], "application/octet-stream"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    print(f"камера готова: fx={cam.K[0]:.1f}, порт {a.port} (/frame, /color.jpg)"
          f"{', глубина сжимается' if a.compress else ''}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", a.port), H).serve_forever()


if __name__ == "__main__":
    main()
