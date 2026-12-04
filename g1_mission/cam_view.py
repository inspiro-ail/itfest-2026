"""Живое окно с камеры G1 (cam_server.py на роботе): цвет + глубина, пиксели цвета
коробки (BOX_HSV_LO/HI из config) подсвечены зелёным.

    python3 -m g1_mission.cam_view            # q или Esc — выход

Роботу ничего не отправляется.
"""
import sys
import time

import numpy as np

from . import config as C
from .vision import fetch_frame


def main():
    import cv2
    url = sys.argv[1] if len(sys.argv) > 1 else C.CAM_URL
    lo, hi = np.array(C.BOX_HSV_LO, np.uint8), np.array(C.BOX_HSV_HI, np.uint8)
    cv2.namedWindow("G1 camera", cv2.WINDOW_NORMAL)
    t_prev, fps = time.time(), 0.0
    while True:
        try:
            f = fetch_frame(url)
        except Exception as e:  # noqa: BLE001
            print(f"нет кадра: {e}")
            time.sleep(0.5)
            continue
        img = cv2.imdecode(np.frombuffer(f.jpg, np.uint8), cv2.IMREAD_COLOR)
        mask = cv2.inRange(cv2.cvtColor(img, cv2.COLOR_BGR2HSV), lo, hi)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        over = img.copy()
        over[mask > 0] = (0.5 * over[mask > 0] + 0.5 * np.array([0, 255, 0])).astype(np.uint8)
        n, lab, stats, cent = cv2.connectedComponentsWithStats(mask, 8)
        if n > 1:
            k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            x, y, w, h, area = stats[k]
            if area > 200:
                d = f.depth[y:y + h, x:x + w].astype(float)
                d = d[d > 0.1]
                dist = f"{np.median(d):.2f} m" if len(d) else "?"
                cv2.rectangle(over, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(over, f"box? {dist}", (x, max(15, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        depth = f.depth.astype(float)
        dvis = cv2.applyColorMap(np.clip(depth / 3.0 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
        dvis[depth <= 0] = 0
        if dvis.shape[:2] != over.shape[:2]:
            dvis = cv2.resize(dvis, (over.shape[1], over.shape[0]))
        now = time.time()
        fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-3)
        t_prev = now
        view = np.hstack([over, dvis])
        cv2.putText(view, f"{time.strftime('%H:%M:%S')}  {fps:.0f} fps   left: color (green = box colour)  right: depth 0-3 m",
                    (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.imshow("G1 camera", view)
        if cv2.waitKey(1) & 0xFF in (27, ord("q")):
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
