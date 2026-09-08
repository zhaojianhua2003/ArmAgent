#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""两路相机 + YOLO 画框：浏览器 MJPEG，有 DISPLAY 时再开 OpenCV 窗口。"""
from __future__ import print_function

import json
import os
import threading
import time

import cv2
import numpy as np


PANE_W = 640
PANE_H = 360
STALE_S = 1.2

HTML = """<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8"/>
  <title>Arm cameras + YOLO</title>
  <style>
    body { margin: 0; background: #111; color: #eee; font-family: sans-serif; }
    h1 { font-size: 18px; font-weight: 600; margin: 12px 16px 8px; }
    p { margin: 0 16px 12px; color: #aaa; font-size: 13px; }
    img { width: 100%; height: auto; display: block; background: #000; }
  </style>
</head>
<body>
  <h1>腕部 / 第三人称 画面 + YOLO</h1>
  <p>左上腕部原图 · 右上第三人称原图 · 左下腕部瓶子YOLO · 右下第三人称人手YOLO</p>
  <img src="/stream.mjpg" alt="camera mosaic"/>
</body>
</html>
"""


def _placeholder(text):
    img = np.zeros((PANE_H, PANE_W, 3), dtype=np.uint8)
    cv2.putText(img, text, (16, PANE_H // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (80, 80, 80), 2)
    return img


def _resize(img):
    if img is None:
        return _placeholder("no image")
    return cv2.resize(img, (PANE_W, PANE_H))


def _label_bar(img, text, ok=True):
    out = img.copy()
    color = (40, 160, 40) if ok else (40, 40, 180)
    cv2.rectangle(out, (0, 0), (PANE_W, 28), color, -1)
    cv2.putText(out, text, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def _draw_boxes(img, items, color):
    out = img.copy()
    n = 0
    for obj in items or []:
        bb = obj.get("bounding_box") or {}
        if "x1" not in bb:
            continue
        x1, y1, x2, y2 = int(bb["x1"]), int(bb["y1"]), int(bb["x2"]), int(bb["y2"])
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        name = str(obj.get("class_name", "?"))
        conf = float(obj.get("confidence", 0.0))
        cv2.putText(
            out, "{} {:.2f}".format(name, conf),
            (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA,
        )
        n += 1
    return out, n


def _scale_boxes(items, src_wh, dst_wh):
    if not items or not src_wh or src_wh[0] <= 0:
        return items
    sx = dst_wh[0] / float(src_wh[0])
    sy = dst_wh[1] / float(src_wh[1])
    out = []
    for obj in items:
        cloned = dict(obj)
        bb = dict(obj.get("bounding_box") or {})
        if "x1" in bb:
            bb["x1"] = int(bb["x1"] * sx)
            bb["x2"] = int(bb["x2"] * sx)
            bb["y1"] = int(bb["y1"] * sy)
            bb["y2"] = int(bb["y2"] * sy)
            cloned["bounding_box"] = bb
        out.append(cloned)
    return out


class CameraView:
    def __init__(self):
        self._lock = threading.Lock()
        self._wrist = None
        self._cam3 = None
        self._wrist_wh = None
        self._cam3_wh = None
        self._wrist_age = None
        self._cam3_age = None
        self._bottles = []
        self._bottles_wall = 0.0
        self._hands = []
        self._hands_wall = 0.0
        self._hands3 = []
        self._hands3_wall = 0.0
        self._vis_wrist = None
        self._vis_cam3 = None
        self._vis_wrist_wall = 0.0
        self._vis_cam3_wall = 0.0
        self._jpeg = None
        self._bridge = None

    def start_ros(self):
        from .ros_node import ensure_ros_network

        ensure_ros_network()
        import rospy
        from cv_bridge import CvBridge
        from sensor_msgs.msg import Image
        from std_msgs.msg import String

        self._bridge = CvBridge()
        rospy.init_node("arm_camera_view", anonymous=True)
        rospy.Subscriber("/camera/color/image_raw", Image, self._on_wrist, queue_size=1)
        rospy.Subscriber("/camera_3/color/image_raw", Image, self._on_cam3, queue_size=1)
        rospy.Subscriber("/all_detected_objects", String, self._on_bottles, queue_size=1)
        rospy.Subscriber("/hands_positions", String, self._on_hands, queue_size=1)
        rospy.Subscriber("/hands_positions_3", String, self._on_hands3, queue_size=1)
        rospy.Subscriber("/detection_visualization", Image, self._on_vis_wrist, queue_size=1)
        rospy.Subscriber("/hands_visualization_3", Image, self._on_vis_cam3, queue_size=1)

    def _bgr(self, msg):
        try:
            return self._bridge.imgmsg_to_cv2(msg, "bgr8")
        except Exception:
            return None

    def _on_wrist(self, msg):
        img = self._bgr(msg)
        if img is None:
            return
        with self._lock:
            self._wrist = img
            self._wrist_wh = (img.shape[1], img.shape[0])
            self._wrist_age = time.time()

    def _on_cam3(self, msg):
        img = self._bgr(msg)
        if img is None:
            return
        with self._lock:
            self._cam3 = img
            self._cam3_wh = (img.shape[1], img.shape[0])
            self._cam3_age = time.time()

    def _on_vis_wrist(self, msg):
        img = self._bgr(msg)
        if img is None:
            return
        with self._lock:
            self._vis_wrist = img
            self._vis_wrist_wall = time.time()

    def _on_vis_cam3(self, msg):
        img = self._bgr(msg)
        if img is None:
            return
        with self._lock:
            self._vis_cam3 = img
            self._vis_cam3_wall = time.time()

    def _parse_list(self, msg, key):
        try:
            data = json.loads(msg.data)
        except Exception:
            return []
        items = data.get(key) or data.get("bottles") or data.get("hands") or []
        if isinstance(items, dict):
            items = [items]
        return items if isinstance(items, list) else []

    def _on_bottles(self, msg):
        items = self._parse_list(msg, "bottles")
        with self._lock:
            self._bottles = items
            self._bottles_wall = time.time()

    def _on_hands(self, msg):
        items = self._parse_list(msg, "hands")
        with self._lock:
            self._hands = items
            self._hands_wall = time.time()

    def _on_hands3(self, msg):
        items = self._parse_list(msg, "hands")
        with self._lock:
            self._hands3 = items
            self._hands3_wall = time.time()

    def mosaic(self):
        now = time.time()
        with self._lock:
            wrist = self._wrist
            cam3 = self._cam3
            wrist_wh = self._wrist_wh
            cam3_wh = self._cam3_wh
            vis_w = self._vis_wrist if (now - self._vis_wrist_wall) < STALE_S else None
            vis_c = self._vis_cam3 if (now - self._vis_cam3_wall) < STALE_S else None
            bottles = list(self._bottles) if (now - self._bottles_wall) < STALE_S else []
            hands = list(self._hands) if (now - self._hands_wall) < STALE_S else []
            hands3 = list(self._hands3) if (now - self._hands3_wall) < STALE_S else []
            w_ok = self._wrist_age is not None and (now - self._wrist_age) < 2.0
            c_ok = self._cam3_age is not None and (now - self._cam3_age) < 2.0

        top_l = _label_bar(_resize(wrist), "wrist /camera/color", ok=w_ok)
        top_r = _label_bar(_resize(cam3), "third-person /camera_3/color", ok=c_ok)

        if vis_w is not None:
            bot_l = _label_bar(_resize(vis_w), "wrist YOLO bottles", ok=True)
        else:
            pane = _resize(wrist)
            pane, n = _draw_boxes(pane, _scale_boxes(bottles, wrist_wh, (PANE_W, PANE_H)), (0, 220, 0))
            pane, n2 = _draw_boxes(pane, _scale_boxes(hands, wrist_wh, (PANE_W, PANE_H)), (0, 180, 255))
            bot_l = _label_bar(pane, "wrist YOLO overlay bottles={} hands={}".format(n, n2), ok=bool(n or n2))

        if vis_c is not None:
            bot_r = _label_bar(_resize(vis_c), "cam3 YOLO hands", ok=True)
        else:
            pane = _resize(cam3)
            pane, n = _draw_boxes(pane, _scale_boxes(hands3, cam3_wh, (PANE_W, PANE_H)), (0, 180, 255))
            bot_r = _label_bar(pane, "cam3 YOLO overlay hands={}".format(n), ok=bool(n))

        return np.vstack([np.hstack([top_l, top_r]), np.hstack([bot_l, bot_r])])

    def jpeg(self):
        frame = self.mosaic()
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
        if not ok:
            return None
        return buf.tobytes()


def _public_host(bind_host):
    if bind_host not in ("0.0.0.0", "", "::"):
        return bind_host
    return os.environ.get("ROS_IP") or "127.0.0.1"


def _bind_http(view, host, port):
    try:
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    except ImportError:
        from BaseHTTPServer import BaseHTTPRequestHandler, HTTPServer as ThreadingHTTPServer

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                body = HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path.startswith("/stream"):
                self.send_response(200)
                self.send_header("Age", "0")
                self.send_header("Cache-Control", "no-cache, private")
                self.send_header("Pragma", "no-cache")
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    while True:
                        jpg = view.jpeg()
                        if jpg:
                            self.wfile.write(b"--frame\r\n")
                            self.wfile.write(b"Content-Type: image/jpeg\r\n")
                            self.wfile.write("Content-Length: {}\r\n\r\n".format(len(jpg)).encode("ascii"))
                            self.wfile.write(jpg)
                            self.wfile.write(b"\r\n")
                        time.sleep(0.07)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return
            self.send_response(404)
            self.end_headers()

    class ReuseHTTPServer(ThreadingHTTPServer):
        allow_reuse_address = True

    last_err = None
    for candidate in range(int(port), int(port) + 10):
        try:
            httpd = ReuseHTTPServer((host, candidate), Handler)
            return httpd, candidate
        except OSError as e:
            last_err = e
            print("port {} in use, trying {}".format(candidate, candidate + 1))
    raise last_err


def _serve_http(httpd):
    httpd.serve_forever()


def run(host="0.0.0.0", port=8765, window=None):
    from .ros_node import ensure_ros_network

    ensure_ros_network()
    import rospy

    view = CameraView()
    view.start_ros()
    httpd, bound_port = _bind_http(view, host, port)
    t = threading.Thread(target=_serve_http, args=(httpd,), daemon=True)
    t.start()
    print("Open http://{}:{}/  for wrist + camera_3 + YOLO".format(
        _public_host(host), bound_port
    ))

    use_window = window
    if use_window is None:
        use_window = bool(os.environ.get("DISPLAY"))
    if use_window:
        print("OpenCV window on; q or Ctrl-C to quit.")
    else:
        print("No DISPLAY; browser only.")

    rate = rospy.Rate(15)
    while not rospy.is_shutdown():
        if use_window:
            frame = view.mosaic()
            cv2.imshow("arm cameras + YOLO", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
        rate.sleep()
    if use_window:
        cv2.destroyAllWindows()
