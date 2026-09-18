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


def _clip_xyxy(x1, y1, x2, y2, w, h):
    x1 = max(0, min(w - 1, int(x1)))
    x2 = max(0, min(w - 1, int(x2)))
    y1 = max(0, min(h - 1, int(y1)))
    y2 = max(0, min(h - 1, int(y2)))
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return x1, y1, x2, y2


def _roi_step(x1, y1, x2, y2, max_side=96):
    side = max(x2 - x1 + 1, y2 - y1 + 1)
    return max(1, int(np.ceil(float(side) / float(max_side))))


def _inner_roi(x1, y1, x2, y2, clipped_top=False):
    """框内缩，避开边缘桌面/背景；贴顶裁切时改采偏下主体。"""
    bw = x2 - x1
    bh = y2 - y1
    mx = max(1, int(bw * 0.2))
    my = max(1, int(bh * 0.2))
    xa, xb = x1 + mx, x2 - mx
    if clipped_top:
        ya = y1 + int(bh * 0.35)
        yb = y2 - max(1, int(bh * 0.10))
    else:
        ya, yb = y1 + my, y2 - my
    if xb <= xa:
        xa, xb = x1, x2
    if yb <= ya:
        ya, yb = y1, y2
    return xa, ya, xb, yb


def _collect_uvz(depth, x1, y1, x2, y2, min_depth, max_depth, step=1):
    patch = depth[y1 : y2 + 1 : step, x1 : x2 + 1 : step]
    if patch.size == 0:
        return None
    yy, xx = np.mgrid[y1 : y2 + 1 : step, x1 : x2 + 1 : step]
    if yy.shape != patch.shape:
        yy = yy[: patch.shape[0], : patch.shape[1]]
        xx = xx[: patch.shape[0], : patch.shape[1]]
    z = np.asarray(patch, dtype=np.float32).reshape(-1)
    u = xx.reshape(-1).astype(np.float32)
    v = yy.reshape(-1).astype(np.float32)
    m = (z > float(min_depth)) & (z < float(max_depth)) & np.isfinite(z)
    if not np.any(m):
        return None
    return u[m], v[m], z[m]


def _robust_camera_xyz(u, v, z, fx, fy, cx, cy, z_prior=None):
    """有效像素各自反投影，用 Z 带滤掉桌面/背景，再取相机系 3D 中值。

    不要先对深度取平均再沿框中心射线伸出去：相机斜视时那会把 ΔZ 漏到 base xy。
    z_prior 有值时（例如框中心小窗的深度）按该表面收点，避免大框里桌面占多数。
    """
    z = np.asarray(z, dtype=np.float32)
    u = np.asarray(u, dtype=np.float32)
    v = np.asarray(v, dtype=np.float32)
    z_ref = float(z_prior) if z_prior is not None else float(np.median(z))
    mad = float(np.median(np.abs(z - z_ref)))
    # 约 2.5σ；MAD≈0 时给 4cm 带宽，容纳斜视下同一物体的 Z 跨度
    thr = 0.04 if mad < 1e-6 else max(0.04, 2.5 * 1.4826 * mad)
    inn = np.abs(z - z_ref) <= thr
    if int(np.count_nonzero(inn)) < 5:
        if z_prior is not None:
            return None
        inn = np.ones(z.shape[0], dtype=bool)
    u, v, z = u[inn], v[inn], z[inn]
    fx = float(fx) or 1.0
    fy = float(fy) or 1.0
    x = (u - float(cx)) * z / fx
    y = (v - float(cy)) * z / fy
    xyz = np.stack([x, y, z], axis=1)
    xyz_m = np.median(xyz, axis=0)
    uv_m = np.array([float(np.median(u)), float(np.median(v))], dtype=np.float32)
    return xyz_m, uv_m, xyz


def _quat_to_R(q):
    x, y, z, w = float(q.x), float(q.y), float(q.z), float(q.w)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _transform_xyz(xyz, transform):
    t = transform.transform.translation
    R = _quat_to_R(transform.transform.rotation)
    origin = np.array([t.x, t.y, t.z], dtype=np.float64)
    return np.asarray(xyz, dtype=np.float64).dot(R.T) + origin


def _long_axis_xy_from_points(xyz_cam, transform):
    if xyz_cam is None or len(xyz_cam) < 8 or transform is None:
        return None
    try:
        xy = _transform_xyz(xyz_cam, transform)[:, :2]
        xy = xy - xy.mean(axis=0)
        if float(np.max(np.abs(xy))) < 1e-4:
            return None
        _, _, vh = np.linalg.svd(xy, full_matrices=False)
        axis = vh[0]
        n = float(np.linalg.norm(axis))
        if n < 1e-6:
            return None
        axis = axis / n
        return [round(float(axis[0]), 4), round(float(axis[1]), 4)]
    except Exception:
        return None


class CameraSnap:
    def __init__(self, cfg):
        self.cfg = cfg
        ros = cfg.ros or {}
        self.color_topic = ros.get("color_topic", "/camera/color/image_raw")
        self.depth_topic = ros.get("depth_topic", "/camera/depth/image_raw")
        self.aligned_depth_topic = ros.get(
            "aligned_depth_topic", "/camera/aligned_depth_to_color/image_raw"
        )
        self.info_topic = ros.get("camera_info_topic", "/camera/color/camera_info")
        self.base_frame = ros.get("base_frame", "robot_base_link")
        self._lock = threading.Lock()
        self._color_msg = None
        self._depth_msg = None
        self._aligned_depth_msg = None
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

        def on_aligned_depth(msg):
            with self._lock:
                self._aligned_depth_msg = msg

        def on_info(msg):
            with self._lock:
                self._info = msg

        rospy.Subscriber(self.color_topic, Image, on_color, queue_size=1)
        rospy.Subscriber(self.depth_topic, Image, on_depth, queue_size=1)
        if self.aligned_depth_topic and self.aligned_depth_topic != self.depth_topic:
            rospy.Subscriber(self.aligned_depth_topic, Image, on_aligned_depth, queue_size=1)
        rospy.Subscriber(self.info_topic, CameraInfo, on_info, queue_size=1)

    def _topic_has_publisher(self, topic):
        import rospy

        try:
            return any(name == topic for name, _typ in rospy.get_published_topics())
        except Exception:
            return False

    def wait_snapshot(self, timeout=5.0, sync_tol=0.5, min_stamp_sec=None):
        """等到一帧颜色 + 深度 + camera_info。

        RealSense 彩色/深度 stamp 经常差 >150ms；严格同步会空等超时。
        优先用 stamp 接近的一对；超时则退回最新一帧（仍可反投影）。
        min_stamp_sec：只要比这个 stamp 更新的彩色帧（refresh 时避免把缓冲里的旧图再送一遍）。
        """
        missing = []
        depth_ok = self._topic_has_publisher(self.depth_topic) or (
            self.aligned_depth_topic
            and self._topic_has_publisher(self.aligned_depth_topic)
        )
        for topic, ok in (
            (self.color_topic, self._topic_has_publisher(self.color_topic)),
            (self.depth_topic, depth_ok),
            (self.info_topic, self._topic_has_publisher(self.info_topic)),
        ):
            if not ok:
                missing.append(topic)
        if missing:
            return {
                "ok": False,
                "error": "no publisher on {}".format(", ".join(missing)),
            }

        def _color_stamp_sec(color):
            try:
                return float(color.header.stamp.to_sec())
            except Exception:
                return 0.0

        best = None  # (dt, color, depth, info)
        deadline = time.time() + float(timeout)
        while time.time() < deadline:
            raise_if_cancelled()
            with self._lock:
                color = self._color_msg
                depth = self._aligned_depth_msg or self._depth_msg
                info = self._info
            if color is not None and depth is not None and info is not None:
                if min_stamp_sec is not None:
                    cs = _color_stamp_sec(color)
                    if cs > 0 and cs <= float(min_stamp_sec) + 1e-3:
                        time.sleep(0.05)
                        continue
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
            have_d = self._aligned_depth_msg is not None or self._depth_msg is not None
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
        stamp_sec = 0.0
        try:
            stamp_sec = float(color_msg.header.stamp.to_sec())
        except Exception:
            stamp_sec = 0.0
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
            "stamp_sec": stamp_sec,
            "header": color_msg.header,
            "depth_aligned": bool(
                self._aligned_depth_msg is not None
                and depth_msg is self._aligned_depth_msg
            ),
        }

    def unproject_bbox(
        self,
        snap,
        bbox_xyxy,
        min_depth=0.05,
        max_depth=10.0,
        sample_size=10,
    ):
        """bbox 内有效深度 → 相机系 3D 中值 → robot_base_link。

        每个像素单独反投影，而不是「平均 Z + 框中心射线」。相机相对夹爪倾斜时，
        后者会把光轴方向的深度误差漏到基座 xy。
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
        x1, y1, x2, y2 = _clip_xyxy(bbox_xyxy[0], bbox_xyxy[1], bbox_xyxy[2], bbox_xyxy[3], w, h)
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

        fx, fy, cx, cy = snap["fx"], snap["fy"], snap["cx"], snap["cy"]
        half = max(2, int(sample_size) // 2)
        cwin = (
            max(0, center_x - half),
            max(0, center_y - half),
            min(w - 1, center_x + half),
            min(h - 1, center_y + half),
        )
        got_c = _collect_uvz(depth, cwin[0], cwin[1], cwin[2], cwin[3], min_depth, max_depth, step=1)
        z_prior = float(np.median(got_c[2])) if got_c is not None else None
        xa, ya, xb, yb = _inner_roi(x1, y1, x2, y2, clipped_top=clipped_top)
        rois = (
            (xa, ya, xb, yb),
            cwin,
            (x1, y1, x2, y2),
        )

        xyz_m = None
        uv_m = None
        xyz_inliers = None
        n_samples = 0
        for rx1, ry1, rx2, ry2 in rois:
            if rx2 < rx1 or ry2 < ry1:
                continue
            step = _roi_step(rx1, ry1, rx2, ry2)
            got = _collect_uvz(depth, rx1, ry1, rx2, ry2, min_depth, max_depth, step=step)
            if got is None:
                continue
            u, v, z = got
            est = _robust_camera_xyz(u, v, z, fx, fy, cx, cy, z_prior=z_prior)
            if est is None:
                continue
            xyz_m, uv_m, xyz_inliers = est
            n_samples = int(xyz_inliers.shape[0])
            break
        if xyz_m is None:
            # 反光空洞：框内稀疏网格，仍按 3D 中值而不是平均 Z
            us, vs, zs = [], [], []
            for fy_t in (0.25, 0.4, 0.5, 0.6, 0.75):
                for fx_t in (0.25, 0.5, 0.75):
                    px = int(x1 + fx_t * (x2 - x1))
                    py = int(y1 + fy_t * (y2 - y1))
                    px = max(0, min(w - 1, px))
                    py = max(0, min(h - 1, py))
                    d = float(depth[py, px])
                    if float(min_depth) < d < float(max_depth) and np.isfinite(d):
                        us.append(px)
                        vs.append(py)
                        zs.append(d)
            if not zs:
                return None
            est = _robust_camera_xyz(
                np.asarray(us, dtype=np.float32),
                np.asarray(vs, dtype=np.float32),
                np.asarray(zs, dtype=np.float32),
                fx, fy, cx, cy,
            )
            if est is None:
                return None
            xyz_m, uv_m, xyz_inliers = est
            n_samples = int(xyz_inliers.shape[0])

        x, y, z = float(xyz_m[0]), float(xyz_m[1]), float(xyz_m[2])
        center_x = int(round(float(uv_m[0])))
        center_y = int(round(float(uv_m[1])))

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
        used_transform = None
        stamp = snap.get("stamp")
        try:
            stamp_ok = stamp is not None and float(stamp.to_sec()) > 0
        except Exception:
            stamp_ok = False
        lookup_times = []
        if stamp_ok:
            lookup_times.append(stamp)
        lookup_times.append(rospy.Time(0))
        for fid in candidates:
            point_camera.header.frame_id = fid
            deadline = time.time() + 2.0
            while time.time() < deadline:
                for when in lookup_times:
                    try:
                        transform = self._tf_buffer.lookup_transform(
                            self.base_frame,
                            fid,
                            when,
                            rospy.Duration(0.2),
                        )
                        point_base = tf2_geometry_msgs.do_transform_point(point_camera, transform)
                        used_frame = fid
                        used_transform = transform
                        last_err = None
                        break
                    except Exception as e:
                        last_err = e
                if point_base is not None:
                    break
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

        fy = float(snap.get("fy") or 1.0) or 1.0
        approx_height_m = float(y2 - y1) * float(z) / fy if fy > 1e-6 else None
        if used_transform is not None and xyz_inliers is not None and len(xyz_inliers) >= 8:
            try:
                z_base = _transform_xyz(xyz_inliers, used_transform)[:, 2]
                z_span = float(z_base.max() - z_base.min())
                if z_span > 0.01:
                    approx_height_m = z_span
            except Exception:
                pass
        long_axis_xy = _long_axis_xy_from_points(xyz_inliers, used_transform)
        if long_axis_xy is None and used_transform is not None:
            try:
                bw = max(1, int(x2) - int(x1))
                bh = max(1, int(y2) - int(y1))
                z_ax = float(z)
                fx = float(snap["fx"])
                fy_cam = float(snap["fy"])
                cx = float(snap["cx"])
                cy = float(snap["cy"])
                if bw >= bh:
                    u0, v0 = float(x1), 0.5 * (float(y1) + float(y2))
                    u1, v1 = float(x2), 0.5 * (float(y1) + float(y2))
                else:
                    u0, v0 = 0.5 * (float(x1) + float(x2)), float(y1)
                    u1, v1 = 0.5 * (float(x1) + float(x2)), float(y2)

                def _uv_to_base(u, v):
                    pt = PointStamped()
                    pt.header.frame_id = used_frame
                    pt.header.stamp = point_camera.header.stamp
                    pt.point.x = (u - cx) * z_ax / fx
                    pt.point.y = (v - cy) * z_ax / fy_cam
                    pt.point.z = z_ax
                    out = tf2_geometry_msgs.do_transform_point(pt, used_transform)
                    return float(out.point.x), float(out.point.y)

                p0 = _uv_to_base(u0, v0)
                p1 = _uv_to_base(u1, v1)
                dx, dy = p1[0] - p0[0], p1[1] - p0[1]
                n = (dx * dx + dy * dy) ** 0.5
                if n > 1e-4:
                    long_axis_xy = [round(dx / n, 4), round(dy / n, 4)]
            except Exception:
                long_axis_xy = None
        return {
            "x": float(point_base.point.x),
            "y": float(point_base.point.y),
            "z": float(point_base.point.z),
            "camera_xyz": [float(x), float(y), float(z)],
            "bbox_xyxy": [x1, y1, x2, y2],
            "center_uv": [int(center_x), int(center_y)],
            "median_depth": z,
            "approx_height_m": None if approx_height_m is None else round(approx_height_m, 4),
            "long_axis_xy": long_axis_xy,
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
