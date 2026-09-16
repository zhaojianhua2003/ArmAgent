#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""腕部 RGB-D 快照：颜色、深度、内参、TF，供 VLM 检测后反投影到 robot_base_link。"""
from __future__ import print_function

import base64
import threading
import time
from typing import Optional

import numpy as np

from .cancel import raise_if_cancelled
from .ros_node import init_ros


class CameraSnap:
    def __init__(self, cfg):
        self.cfg = cfg
        ros = cfg.ros or {}
        self.color_topic = ros.get("color_topic", "/camera/color/image_raw")
        self.depth_topic = ros.get("depth_topic", "/camera/depth/image_raw")
        self.info_topic = ros.get("camera_info_topic", "/camera/color/camera_info")
        self.base_frame = ros.get("base_frame", "robot_base_link")
        self._lock = threading.Lock()
        self._color_msg = None
        self._depth_msg = None
        self._info = None
        self._bridge = None
        self._tf_buffer = None
        self._tf_listener = None  # 必须持有引用，否则会被 GC，TF 树看起来断开
        init_ros(ros.get("node_name", "arm_agent"))
        self._subscribe()

    def _subscribe(self):
        import rospy
        from sensor_msgs.msg import Image, CameraInfo
        import tf2_ros

        try:
            from cv_bridge import CvBridge

            self._bridge = CvBridge()
        except Exception as e:
            raise RuntimeError("cv_bridge unavailable: {}".format(e))

        self._tf_buffer = tf2_ros.Buffer(cache_time=rospy.Duration(30.0))
        # 关键引用：TransformListener 只挂在局部变量上会被 Python GC 掉，
        # 随后 lookup 报 “two or more unconnected trees”
        self._tf_listener = tf2_ros.TransformListener(self._tf_buffer)

        def on_color(msg):
            with self._lock:
                self._color_msg = msg

        def on_depth(msg):
            with self._lock:
                self._depth_msg = msg

        def on_info(msg):
            with self._lock:
                self._info = msg

        rospy.Subscriber(self.color_topic, Image, on_color, queue_size=1)
        rospy.Subscriber(self.depth_topic, Image, on_depth, queue_size=1)
        rospy.Subscriber(self.info_topic, CameraInfo, on_info, queue_size=1)

    def _topic_has_publisher(self, topic):
        import rospy

        try:
            return any(name == topic for name, _typ in rospy.get_published_topics())
        except Exception:
            return False

    def wait_snapshot(self, timeout=5.0, sync_tol=0.5):
        """等到一帧颜色 + 深度 + camera_info。

        RealSense 彩色/深度 stamp 经常差 >150ms；严格同步会空等超时。
        优先用 stamp 接近的一对；超时则退回最新一帧（仍可反投影）。
        """
        missing = []
        for topic in (self.color_topic, self.depth_topic, self.info_topic):
            if not self._topic_has_publisher(topic):
                missing.append(topic)
        if missing:
            return {
                "ok": False,
                "error": "no publisher on {}".format(", ".join(missing)),
            }

        best = None  # (dt, color, depth, info)
        deadline = time.time() + float(timeout)
        while time.time() < deadline:
            raise_if_cancelled()
            with self._lock:
                color = self._color_msg
                depth = self._depth_msg
                info = self._info
            if color is not None and depth is not None and info is not None:
                try:
                    cstamp = color.header.stamp
                    dstamp = depth.header.stamp
                    if cstamp.to_sec() <= 0 or dstamp.to_sec() <= 0:
                        dt = 0.0
                    else:
                        dt = abs((cstamp - dstamp).to_sec())
                except Exception:
                    dt = 0.0
                if best is None or dt < best[0]:
                    best = (dt, color, depth, info)
                if dt <= float(sync_tol):
                    snap = self._build_snapshot(color, depth, info)
                    if snap.get("ok"):
                        snap["sync_dt_s"] = round(dt, 4)
                    return snap
            time.sleep(0.05)

        # 超时：三路都有则用 stamp 最接近的一对，不要直接失败
        if best is not None:
            dt, color, depth, info = best
            snap = self._build_snapshot(color, depth, info)
            if snap.get("ok"):
                snap["sync_dt_s"] = round(dt, 4)
                snap["sync_relaxed"] = True
                print(
                    "[camera_snap] using unsynced pair dt={:.3f}s "
                    "(tol={:.3f}s)".format(dt, float(sync_tol))
                )
                return snap
            return snap

        with self._lock:
            have_c = self._color_msg is not None
            have_d = self._depth_msg is not None
            have_i = self._info is not None
        return {
            "ok": False,
            "error": (
                "camera snapshot timeout {}s "
                "(color={}, depth={}, info={})"
            ).format(timeout, have_c, have_d, have_i),
        }

    def _build_snapshot(self, color_msg, depth_msg, info):
        import cv2

        try:
            bgr = self._bridge.imgmsg_to_cv2(color_msg, "bgr8")
        except Exception:
            bgr = self._bridge.imgmsg_to_cv2(color_msg, "passthrough")
            if bgr.ndim == 2:
                bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
            elif bgr.shape[2] == 4:
                bgr = cv2.cvtColor(bgr, cv2.COLOR_BGRA2BGR)

        try:
            depth = self._bridge.imgmsg_to_cv2(depth_msg, "passthrough")
        except Exception as e:
            return {"ok": False, "error": "depth decode failed: {}".format(e)}

        depth = np.asarray(depth)
        # RealSense 常见 uint16 毫米；也支持 32FC1 米
        if depth.dtype == np.float32 or depth.dtype == np.float64:
            depth_m = depth.astype(np.float32)
        else:
            depth_m = depth.astype(np.float32) * 0.001

        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            return {"ok": False, "error": "jpeg encode failed"}
        jpeg_b64 = base64.b64encode(buf.tobytes()).decode("ascii")

        fx, fy, cx, cy = info.K[0], info.K[4], info.K[2], info.K[5]
        frame_id = color_msg.header.frame_id or "camera_color_optical_frame"
        h, w = bgr.shape[:2]
        return {
            "ok": True,
            "bgr": bgr,
            "depth_m": depth_m,
            "jpeg_b64": jpeg_b64,
            "width": int(w),
            "height": int(h),
            "fx": float(fx),
            "fy": float(fy),
            "cx": float(cx),
            "cy": float(cy),
            "frame_id": frame_id,
            "stamp": color_msg.header.stamp,
            "header": color_msg.header,
        }

    def unproject_bbox(
        self,
        snap,
        bbox_xyxy,
        min_depth=0.05,
        max_depth=10.0,
        sample_size=10,
    ):
        """bbox 内深度中值 → camera 点 → robot_base_link。

        对齐 color/depth 分辨率；在框内多处采样，避免罐面反光中心无深度。
        """
        import cv2
        import rospy
        import tf2_geometry_msgs
        from geometry_msgs.msg import PointStamped

        if not snap or not snap.get("ok"):
            return None
        depth = np.asarray(snap["depth_m"], dtype=np.float32)
        # 深度与彩色分辨率不一致时对齐到彩色（VLM bbox 基于彩色）
        ch = int(snap.get("height") or depth.shape[0])
        cw = int(snap.get("width") or depth.shape[1])
        if depth.shape[0] != ch or depth.shape[1] != cw:
            depth = cv2.resize(depth, (cw, ch), interpolation=cv2.INTER_NEAREST)

        h, w = depth.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in bbox_xyxy[:4]]
        x1 = max(0, min(w - 1, x1))
        x2 = max(0, min(w - 1, x2))
        y1 = max(0, min(h - 1, y1))
        y2 = max(0, min(h - 1, y2))
        if x2 <= x1 or y2 <= y1:
            return None

        clipped_top = y1 <= 1
        clipped_bottom = y2 >= h - 2
        clipped_left = x1 <= 1
        clipped_right = x2 >= w - 2
        # 贴顶裁切时几何中心常偏到瓶口/背景，改采框内偏下（可抓主体）
        if clipped_top:
            center_x = (x1 + x2) // 2
            center_y = y1 + int((y2 - y1) * 0.65)
        else:
            center_x = (x1 + x2) // 2
            center_y = y1 + (y2 - y1) // 2
        center_y = max(0, min(h - 1, center_y))
        center_x = max(0, min(w - 1, center_x))

        def _valid_median(region):
            if region is None or region.size == 0:
                return None
            valid = region[(region > float(min_depth)) & (region < float(max_depth)) & np.isfinite(region)]
            if valid.size == 0:
                return None
            return float(np.median(valid)), int(valid.size)

        z = None
        n_samples = 0
        # 1) 框中心小窗
        half = max(2, int(sample_size) // 2)
        ys = max(0, center_y - half)
        ye = min(h, center_y + half + 1)
        xs = max(0, center_x - half)
        xe = min(w, center_x + half + 1)
        got = _valid_median(depth[ys:ye, xs:xe])
        if got:
            z, n_samples = got
        # 2) 框内缩 20% 区域（避开边缘桌面/背景）
        if z is None:
            mw = max(1, int((x2 - x1) * 0.2))
            mh = max(1, int((y2 - y1) * 0.2))
            got = _valid_median(depth[y1 + mh : max(y1 + mh + 1, y2 - mh), x1 + mw : max(x1 + mw + 1, x2 - mw)])
            if got:
                z, n_samples = got
        # 3) 整框
        if z is None:
            got = _valid_median(depth[y1:y2 + 1, x1:x2 + 1])
            if got:
                z, n_samples = got
        # 4) 框内网格若干点（反光空洞时找任一有效点）
        if z is None:
            vals = []
            for fy in (0.25, 0.4, 0.5, 0.6, 0.75):
                for fx in (0.25, 0.5, 0.75):
                    px = int(x1 + fx * (x2 - x1))
                    py = int(y1 + fy * (y2 - y1))
                    px = max(0, min(w - 1, px))
                    py = max(0, min(h - 1, py))
                    d = float(depth[py, px])
                    if float(min_depth) < d < float(max_depth) and np.isfinite(d):
                        vals.append(d)
            if vals:
                z = float(np.median(vals))
                n_samples = len(vals)
        if z is None:
            return None

        x = (center_x - snap["cx"]) * z / snap["fx"]
        y = (center_y - snap["cy"]) * z / snap["fy"]

        point_camera = PointStamped()
        point_camera.header = snap["header"]
        point_camera.point.x = x
        point_camera.point.y = y
        point_camera.point.z = z

        frame_id = (snap.get("frame_id") or point_camera.header.frame_id or "").strip()
        if frame_id.startswith("/"):
            frame_id = frame_id[1:]
        point_camera.header.frame_id = frame_id

        # 等 TF 填满（手眼 static + robot_state_publisher）；失败时换常见别名再试
        candidates = []
        for fid in (
            frame_id,
            "camera_color_optical_frame",
            "camera_link",
            "camera_link_base",
        ):
            if fid and fid not in candidates:
                candidates.append(fid)

        last_err = None
        point_base = None
        used_frame = frame_id
        for fid in candidates:
            point_camera.header.frame_id = fid
            deadline = time.time() + 2.0
            while time.time() < deadline:
                try:
                    transform = self._tf_buffer.lookup_transform(
                        self.base_frame,
                        fid,
                        rospy.Time(0),
                        rospy.Duration(0.2),
                    )
                    point_base = tf2_geometry_msgs.do_transform_point(point_camera, transform)
                    used_frame = fid
                    last_err = None
                    break
                except Exception as e:
                    last_err = e
                    time.sleep(0.05)
            if point_base is not None:
                break

        if point_base is None:
            return {
                "error": (
                    "TF failed: {} "
                    "(need handeye link6→camera + robot_state_publisher; "
                    "tried frames {})"
                ).format(last_err, candidates)
            }

        return {
            "x": float(point_base.point.x),
            "y": float(point_base.point.y),
            "z": float(point_base.point.z),
            "camera_xyz": [float(x), float(y), float(z)],
            "bbox_xyxy": [x1, y1, x2, y2],
            "center_uv": [int(center_x), int(center_y)],
            "median_depth": z,
            "depth_samples": int(n_samples),
            "tf_frame": used_frame,
            "clipped_top": bool(clipped_top),
            "clipped_bottom": bool(clipped_bottom),
            "clipped_left": bool(clipped_left),
            "clipped_right": bool(clipped_right),
            "clipped": bool(clipped_top or clipped_bottom or clipped_left or clipped_right),
        }


def draw_boxes_b64(bgr, objects, jpeg_quality=85):
    """在图上画框，返回 jpeg base64。"""
    import cv2
    import base64 as b64

    out = bgr.copy()
    for obj in objects or []:
        bb = obj.get("bbox_xyxy") or obj.get("bbox") or []
        if len(bb) < 4:
            continue
        x1, y1, x2, y2 = [int(v) for v in bb[:4]]
        cv2.rectangle(out, (x1, y1), (x2, y2), (40, 180, 40), 2)
        label = str(obj.get("label") or obj.get("class_name") or "?")
        oid = obj.get("id")
        text = "{}#{}".format(label, oid) if oid is not None else label
        cv2.putText(
            out, text, (x1, max(18, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 180, 40), 1, cv2.LINE_AA,
        )
    ok, buf = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
    if not ok:
        return None
    return b64.b64encode(buf.tobytes()).decode("ascii")
