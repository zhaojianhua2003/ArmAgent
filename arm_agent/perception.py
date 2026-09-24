#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""感知：订阅 graspflow 检测话题，解析瓶子 / 人手 3D 位置；可选 VLM 场景检测。"""
import json
import threading
import time
from typing import List, Optional

from .config import ArmConfig
from .ros_node import init_ros
from .cancel import raise_if_cancelled


BOTTLE_LIKE = (
    "bottle", "can", "tin", "cup", "mug", "drink", "易拉罐", "瓶子", "杯子", "罐",
)


class Perception:
    def __init__(self, cfg: ArmConfig):
        self.cfg = cfg
        self._lock = threading.Lock()
        self._bottles = []  # list of dict
        self._objects = []  # VLM scene objects with 3D
        self._objects_wall = 0.0
        self._last_snap = None
        self._last_grasp_part = None
        self._hands = []
        self._hands_wall = 0.0
        self._hands_by_source = {}  # source -> (wall_time, hands)
        self._camera = None
        self._vlm = None
        init_ros(cfg.ros.get("node_name", "arm_agent"))
        import rospy
        from std_msgs.msg import String

        rospy.Subscriber(
            cfg.ros.get("bottles_topic", "/all_detected_objects"),
            String,
            self._on_bottles,
            queue_size=1,
        )

        def _on_wrist(msg):
            self._on_hands(msg, "wrist")

        def _on_cam3(msg):
            self._on_hands(msg, "cam3")

        rospy.Subscriber(
            cfg.ros.get("hands_topic", "/hands_positions"),
            String,
            _on_wrist,
            queue_size=1,
        )
        rospy.Subscriber(
            cfg.ros.get("hands_topic_3", "/hands_positions_3"),
            String,
            _on_cam3,
            queue_size=1,
        )

    def _ensure_camera(self):
        if self._camera is None:
            from .camera_snap import CameraSnap

            self._camera = CameraSnap(self.cfg)
        return self._camera

    def use_vlm(self) -> bool:
        return self.cfg.use_vlm()

    def _ensure_vlm(self):
        if self._vlm is None:
            from .vlm import VisionLLM

            self._vlm = VisionLLM(self.cfg.vision_llm or {})
        return self._vlm

    def _on_bottles(self, msg):
        try:
            data = json.loads(msg.data)
        except Exception:
            return
        bottles = []
        for b in data.get("bottles") or []:
            pos = b.get("position_robot_base_link") or {}
            if "x" not in pos:
                continue
            bottles.append({
                "class_name": b.get("class_name", "bottle"),
                "confidence": float(b.get("confidence", 0.0)),
                "x": float(pos["x"]),
                "y": float(pos["y"]),
                "z": float(pos["z"]),
                "_wall": time.time(),
            })
        with self._lock:
            self._bottles = bottles

    def _on_hands(self, msg, source="wrist"):
        try:
            data = json.loads(msg.data)
        except Exception:
            return
        hands = []
        items = data.get("hands") or data.get("hand") or []
        if isinstance(data, list):
            items = data
        if isinstance(items, dict):
            items = [items]
        for h in items:
            pos = h.get("position_robot_base_link") or h.get("position") or h
            if not isinstance(pos, dict) or "x" not in pos:
                continue
            hands.append({
                "confidence": float(h.get("confidence", 0.0)),
                "x": float(pos["x"]),
                "y": float(pos["y"]),
                "z": float(pos["z"]),
            })
        if not hands and "x" in data:
            hands.append({
                "confidence": float(data.get("confidence", 0.0)),
                "x": float(data["x"]),
                "y": float(data["y"]),
                "z": float(data["z"]),
            })
        with self._lock:
            # 空帧也要写入，否则腕部相机丢手后会一直沿用旧坐标
            self._hands_by_source[source] = (time.time(), hands)
            merged = self._flatten_hands_unlocked(max_age=2.0)
            self._hands = merged
            if merged:
                self._hands_wall = time.time()

    def _flatten_hands_unlocked(self, max_age):
        now = time.time()
        out = []
        for _src, (stamp, hs) in self._hands_by_source.items():
            if max_age > 0 and (now - stamp) > max_age:
                continue
            out.extend(hs)
        return out

    def _topic_has_publisher(self, topic: str) -> bool:
        import rospy

        try:
            return any(name == topic for name, _typ in rospy.get_published_topics())
        except Exception:
            return False

    def _scene_from_yolo(self, wait: float = 5.0) -> dict:
        """把 detector_mdepth 的瓶子 3D 填成 detect_scene 同款 objects。"""
        yolo = self._detect_bottles_yolo(wait=wait)
        objects = []
        for i, b in enumerate(yolo.get("bottles") or []):
            objects.append({
                "id": i,
                "label": b.get("class_name", "bottle"),
                "class_name": b.get("class_name", "bottle"),
                "confidence": float(b.get("confidence", 0.0)),
                "x": float(b["x"]),
                "y": float(b["y"]),
                "z": float(b["z"]),
                "age_s": b.get("age_s"),
                "reliable": True,
                "_wall": time.time(),
            })
        with self._lock:
            self._objects = objects
            self._objects_wall = time.time()
        public = [self._llm_scene_object(o) for o in objects]
        ok = bool(public)
        return {
            "ok": ok,
            "count": len(public),
            "objects": public,
            "bottles": yolo.get("bottles") or [],
            "skipped": [],
            "source": "yolo",
            "message": yolo.get("message") or "YOLO detected {} bottle(s)".format(len(public)),
            "error": None if ok else (yolo.get("error") or "YOLO saw no bottles with valid 3D"),
        }

    def detect_scene(self, wait: float = None) -> dict:
        """拍照检测。YOLO 模式读 /all_detected_objects；VLM 模式走 Qwen-VL。"""
        if not self.use_vlm():
            return self._scene_from_yolo(wait=5.0 if wait is None else float(wait))
        vcfg = self.cfg.vision_llm or {}
        if wait is None:
            wait = float(vcfg.get("snapshot_timeout", 5.0))
        try:
            cam = self._ensure_camera()
            vlm = self._ensure_vlm()
        except Exception as e:
            return {"ok": False, "count": 0, "objects": [], "error": str(e)}

        snap = cam.wait_snapshot(timeout=wait)
        if not snap.get("ok"):
            return {
                "ok": False,
                "count": 0,
                "objects": [],
                "error": snap.get("error") or "camera snapshot failed",
            }

        try:
            det = vlm.detect_objects(snap["jpeg_b64"], snap["width"], snap["height"])
        except Exception as e:
            return {"ok": False, "count": 0, "objects": [], "error": "VLM detect failed: {}".format(e)}

        objects = []
        skipped = []
        for i, raw in enumerate(det.get("objects") or []):
            raise_if_cancelled()
            obj, skip = self._unproject_bbox_to_object(
                cam, snap, raw["bbox_xyxy"], raw.get("label", "object"),
                extra={"confidence": float(raw.get("confidence", 0.8))},
            )
            if skip:
                skipped.append(skip)
                continue
            objects.append(obj)

        for i, obj in enumerate(objects):
            obj["id"] = i

        with self._lock:
            self._objects = objects
            self._objects_wall = time.time()
            self._bottles = [
                dict(o, class_name=o.get("label", "bottle"))
                for o in objects
                if self._is_bottle_like(o.get("label") or "")
            ]
        self._store_snap(snap)

        public = [self._llm_scene_object(o) for o in objects]
        msg = "detected {} object(s)".format(len(public))
        if skipped:
            msg += ", skipped {} without 3D".format(len(skipped))
        return {
            "ok": True if public else False,
            "count": len(public),
            "objects": public,
            "skipped": skipped,
            "image_size": [snap["width"], snap["height"]],
            "message": msg if public else "no objects with valid 3D",
            "error": None if public else "VLM saw boxes but none had valid depth/TF",
        }

    @staticmethod
    def _is_bottle_like(label: str) -> bool:
        low = (label or "").lower()
        return any(k in low for k in BOTTLE_LIKE)

    def _unproject_bbox_to_object(self, cam, snap, bbox_xyxy, label, extra=None):
        """bbox → robot_base_link 物体字典。失败时返回 (None, skip_info)。"""
        ws = self.cfg.workspace or {}
        z_floor = float(ws.get("z_floor", 0.03))
        z_ceil = float(ws.get("z_ceil", 0.45))
        xy_min = float(ws.get("xy_min", 0.15))
        xy_max = float(ws.get("xy_max", 0.70))
        up = cam.unproject_bbox(snap, bbox_xyxy)
        if not up or "error" in (up or {}):
            return None, {
                "label": label,
                "bbox_xyxy": list(bbox_xyxy) if bbox_xyxy else None,
                "reason": (up or {}).get("error") or "no valid depth",
            }
        zx, zy, zz = float(up["x"]), float(up["y"]), float(up["z"])
        z_raw = zz
        clipped = bool(up.get("clipped"))
        clipped_top = bool(up.get("clipped_top"))
        z_repaired = False
        if zz < z_floor:
            if clipped_top or zz > z_floor - 0.08:
                zz = max(z_floor + 0.02, min(0.10, z_floor + 0.05))
                z_repaired = True
            else:
                return None, {
                    "label": label,
                    "bbox_xyxy": list(up["bbox_xyxy"]),
                    "reason": "z={:.3f} below floor {:.3f}".format(float(up["z"]), z_floor),
                    "xyz": [zx, zy, float(up["z"])],
                }
        if zz > z_ceil:
            return None, {
                "label": label,
                "bbox_xyxy": list(up["bbox_xyxy"]),
                "reason": "z={:.3f} above ceil".format(zz),
            }
        xy = (zx * zx + zy * zy) ** 0.5
        obj = {
            "label": label,
            "class_name": label,
            "confidence": 0.8,
            "x": zx,
            "y": zy,
            "z": zz,
            "z_raw": round(z_raw, 4),
            "bbox_xyxy": list(up["bbox_xyxy"]),
            "median_depth": up.get("median_depth"),
            "approx_height_m": up.get("approx_height_m"),
            "camera_xyz": up.get("camera_xyz"),
            "clipped": clipped,
            "clipped_top": clipped_top,
            "z_repaired": z_repaired,
            "reliable": xy_min <= xy <= xy_max,
            "long_axis_xy": up.get("long_axis_xy"),
            "view_hint": None,
            "_wall": time.time(),
        }
        if extra:
            obj.update(extra)
        return obj, None

    def gripper_span(self, gripper=None):
        """夹爪开度（米）：当前 / 全开 / 抓取张度 / 可用厚度上限。"""
        gcfg = self.cfg.gripper or {}
        max_m = float(gcfg.get("max", 0.07))
        open_m = float(gcfg.get("open", 0.069))
        current = None
        if isinstance(gripper, dict):
            if gripper.get("max_m") is not None:
                max_m = float(gripper["max_m"])
            if gripper.get("open_m") is not None:
                open_m = float(gripper["open_m"])
            current = gripper.get("current_m", gripper.get("gripper"))
        elif gripper is not None:
            current = gripper
        if current is None:
            current = open_m
        current = float(current)
        usable = max(0.01, min(max_m, open_m) - 0.01)
        return {
            "current_m": round(current, 4),
            "current_cm": round(current * 100.0, 1),
            "max_m": round(max_m, 4),
            "max_cm": round(max_m * 100.0, 1),
            "open_m": round(open_m, 4),
            "open_cm": round(open_m * 100.0, 1),
            "usable_m": round(usable, 4),
            "usable_cm": round(usable * 100.0, 1),
        }

    def _get_wrist_snap(self, refresh=False, wait=None):
        vcfg = self.cfg.vision_llm or {}
        if wait is None:
            wait = float(vcfg.get("snapshot_timeout", 5.0))
        cam = self._ensure_camera()
        snap = None if refresh else self.last_snap(max_age=90.0)
        if snap is not None and snap.get("depth_m") is None:
            snap = None
        reused = bool(snap)
        if snap is None:
            min_stamp = None
            if refresh:
                prev = self.last_snap(max_age=90.0)
                if prev and prev.get("stamp_sec"):
                    min_stamp = float(prev["stamp_sec"])
            snap = cam.wait_snapshot(timeout=wait, min_stamp_sec=min_stamp)
            if not snap.get("ok"):
                return None, False, snap.get("error") or "camera snapshot failed"
            self._store_snap(snap)
        return snap, reused, None

    def propose_grasp_part(
        self,
        query=None,
        object_id=None,
        refresh=True,
        part_hint=None,
        wait=None,
        gripper=None,
    ) -> dict:
        """问 VLM 该捏物体哪一块。YOLO 模式直接返回检测 3D，不调视觉模型。"""
        if not self.use_vlm():
            det = self.detect_bottles(wait=5.0 if wait is None else float(wait))
            bottles = det.get("bottles") or []
            bottle = None
            if object_id is not None:
                for b in bottles:
                    if b.get("id") == object_id:
                        bottle = b
                        break
                if bottle is None and 0 <= int(object_id) < len(bottles):
                    bottle = bottles[int(object_id)]
            if bottle is None and bottles:
                bottle = max(bottles, key=lambda b: float(b.get("confidence", 0.0)))
            if not bottle:
                return {
                    "ok": False,
                    "found": False,
                    "query": query,
                    "source": "yolo",
                    "error": det.get("error") or "YOLO 没有有效 3D 瓶子",
                    "detection": det,
                }
            return {
                "ok": True,
                "found": True,
                "query": query,
                "object_id": object_id,
                "object_label": bottle.get("class_name", "bottle"),
                "part": part_hint or "body",
                "part_label": bottle.get("class_name", "bottle"),
                "why": "YOLO 3D from /all_detected_objects",
                "x": float(bottle["x"]),
                "y": float(bottle["y"]),
                "z": float(bottle["z"]),
                "source": "yolo",
                "object": bottle,
                "hint": "use these xyz with grasp_object_at / grasp_detected_bottle",
            }
        try:
            cam = self._ensure_camera()
            vlm = self._ensure_vlm()
        except Exception as e:
            return {"ok": False, "found": False, "error": str(e)}

        span = self.gripper_span(gripper)
        snap, reused, err = self._get_wrist_snap(refresh=refresh, wait=wait)
        if err:
            return {"ok": False, "found": False, "error": err, "gripper": span}

        objects = self.cached_objects(max_age=90.0)
        try:
            raw = vlm.propose_grasp_part(
                snap["jpeg_b64"],
                query=query or "",
                objects=objects,
                width=snap.get("width"),
                height=snap.get("height"),
                part_hint=part_hint,
                object_id=object_id,
                gripper=span,
            )
        except Exception as e:
            return {
                "ok": False,
                "found": False,
                "error": "VLM grasp part failed: {}".format(e),
                "gripper": span,
            }

        if not raw.get("ok"):
            raw["reused_snap"] = reused
            raw.setdefault("gripper", span)
            return raw
        if not raw.get("found"):
            raw["reused_snap"] = reused
            raw.setdefault("gripper", span)
            raw["objects"] = [self._llm_scene_object(o) for o in objects]
            return raw

        label = raw.get("object_label") or query or "object"
        obj, skip = self._unproject_bbox_to_object(
            cam, snap, raw["bbox_xyxy"], label,
            extra={
                "grasp_part": True,
                "part": raw.get("part"),
                "part_label": raw.get("part_label"),
                "why": raw.get("why"),
                "thickness_est_m": raw.get("thickness_est_m"),
                "fit": raw.get("fit"),
                "confidence": 0.85,
            },
        )
        if skip:
            return {
                "ok": False,
                "found": False,
                "error": skip.get("reason") or "part bbox has no 3D",
                "bbox_xyxy": skip.get("bbox_xyxy") or raw.get("bbox_xyxy"),
                "part": raw.get("part"),
                "part_label": raw.get("part_label"),
                "reused_snap": reused,
                "gripper": span,
            }

        matched = None
        if object_id is not None or query:
            matched = self.match_object(query=query, object_id=object_id, max_age=90.0)
        if matched is None and objects:
            matched = objects[0]
        if matched is not None:
            obj["id"] = matched.get("id")
            if not obj.get("label"):
                obj["label"] = matched.get("label")
        else:
            obj["id"] = 0

        with self._lock:
            self._last_grasp_part = dict(obj)

        public = {
            "ok": True,
            "found": True,
            "query": query,
            "object_id": obj.get("id"),
            "object_label": obj.get("label"),
            "part": obj.get("part"),
            "part_label": obj.get("part_label"),
            "why": obj.get("why"),
            "bbox_xyxy": obj.get("bbox_xyxy"),
            "x": obj.get("x"),
            "y": obj.get("y"),
            "z": obj.get("z"),
            "thickness_est_m": raw.get("thickness_est_m"),
            "fit": raw.get("fit") or "ok",
            "gripper": span,
            "reliable": obj.get("reliable"),
            "reused_snap": reused,
            "object": None if matched is None else self._llm_scene_object(matched),
            "hint": (
                "用返回的 x,y,z 调用 grasp_object；mode 由你根据物体姿态选 side/topdown。"
                "不要改坐标、不要框整个物体。"
            ),
        }
        if snap.get("stamp_sec") is not None:
            public["image_stamp_sec"] = snap.get("stamp_sec")
        return public

    def _llm_scene_object(self, o: dict, now: float = None) -> dict:
        """给对话 LLM 的检测结果：label + 基座 3D，不含规则 grasp_mode。"""
        now = time.time() if now is None else now
        out = {
            "id": o.get("id"),
            "label": o.get("label") or o.get("class_name"),
            "x": o.get("x"),
            "y": o.get("y"),
            "z": o.get("z"),
            "bbox_xyxy": o.get("bbox_xyxy"),
            "approx_height_m": o.get("approx_height_m"),
            "age_s": round(now - float(o.get("_wall", now)), 3),
            "part": o.get("part"),
            "part_label": o.get("part_label"),
        }
        return {k: v for k, v in out.items() if v is not None or k in ("id", "label", "x", "y", "z")}

    def _public_object(self, o: dict, now: float = None) -> dict:
        now = time.time() if now is None else now
        out = {k: v for k, v in o.items() if k != "_wall"}
        out["age_s"] = round(now - float(o.get("_wall", now)), 3)
        return out

    def cached_objects(self, max_age: float = 2.0):
        with self._lock:
            objects = list(self._objects)
        now = time.time()
        out = [self._public_object(o, now) for o in objects]
        if max_age and max_age > 0:
            out = [o for o in out if float(o.get("age_s", 0)) <= max_age]
        return out

    def last_snap(self, max_age: float = 5.0):
        with self._lock:
            snap = self._last_snap
        if not snap:
            return None
        if max_age and max_age > 0 and (time.time() - float(snap.get("t", 0))) > max_age:
            return None
        return snap

    def _store_snap(self, snap):
        if not snap or not snap.get("ok"):
            return
        with self._lock:
            stored = dict(snap)
            stored["t"] = time.time()
            self._last_snap = stored

    def ask_vlm(self, question: str, refresh: bool = False, wait: float = None, context: dict = None) -> dict:
        """对腕部画面提问。YOLO 模式禁用。"""
        if not self.use_vlm():
            return {
                "ok": False,
                "error": "VLM 已关闭。请用 detect_bottles / search_bottle / grasp_detected_bottle（YOLO）。",
                "source": "yolo",
            }
        vcfg = self.cfg.vision_llm or {}
        if wait is None:
            wait = float(vcfg.get("snapshot_timeout", 5.0))
        try:
            cam = self._ensure_camera()
            vlm = self._ensure_vlm()
        except Exception as e:
            return {"ok": False, "error": str(e)}

        q = (question or "").strip()
        low = q.lower()
        asks_how = (
            "topdown" in low
            or "侧抓" in q
            or "顶抓" in q
            or "侧夹" in q
            or "怎么抓" in q
            or "如何抓" in q
            or ("side" in low and ("抓" in q or "夹" in q or "mode" in low))
        )
        if asks_how:
            q = (
                "请只描述画面事实：物体是什么、在图像什么位置、是立着还是躺着、颜色和形状。"
                "不要回答该怎么抓。"
            )

        snap = None if refresh else self.last_snap(max_age=90.0)
        reused = bool(snap)
        if snap is None:
            min_stamp = None
            if refresh:
                prev = self.last_snap(max_age=90.0)
                if prev and prev.get("stamp_sec"):
                    min_stamp = float(prev["stamp_sec"])
            snap = cam.wait_snapshot(timeout=wait, min_stamp_sec=min_stamp)
            if not snap.get("ok"):
                return {
                    "ok": False,
                    "error": snap.get("error") or "camera snapshot failed",
                }
            self._store_snap(snap)

        objects = self.cached_objects(max_age=90.0)
        try:
            out = vlm.ask(
                snap["jpeg_b64"],
                q,
                objects=objects,
                width=snap.get("width"),
                height=snap.get("height"),
                context=context,
            )
        except Exception as e:
            return {"ok": False, "error": "VLM ask failed: {}".format(e)}
        out["reused_snap"] = reused
        out["objects"] = [self._llm_scene_object(o) for o in objects]
        if snap.get("stamp_sec") is not None:
            out["image_stamp_sec"] = snap.get("stamp_sec")
        return out

    def clear_objects(self):
        with self._lock:
            self._objects = []
            self._objects_wall = 0.0

    def match_object(self, query: str = None, object_id: int = None, max_age: float = 3.0):
        from .vlm import match_object as _match

        objs = self.cached_objects(max_age=max_age)
        return _match(objs, query=query, object_id=object_id)

    def detect_bottles(self, wait: float = 5.0) -> dict:
        """YOLO：/all_detected_objects。VLM 模式才走 Qwen-VL 再回退 YOLO。"""
        if not self.use_vlm():
            yolo = self._detect_bottles_yolo(wait=wait)
            yolo["source"] = "yolo"
            return yolo
        scene = self.detect_scene(wait=wait)
        if scene.get("ok") or scene.get("count", 0) > 0:
            bottles = [
                {
                    "class_name": o.get("label") or o.get("class_name", "bottle"),
                    "confidence": float(o.get("confidence", 0.0)),
                    "x": float(o["x"]),
                    "y": float(o["y"]),
                    "z": float(o["z"]),
                    "age_s": o.get("age_s"),
                    "id": o.get("id"),
                    "bbox_xyxy": o.get("bbox_xyxy"),
                }
                for o in (scene.get("objects") or [])
                if self._is_bottle_like(o.get("label") or o.get("class_name") or "")
            ]
            if bottles:
                return {
                    "ok": True,
                    "count": len(bottles),
                    "bottles": bottles,
                    "objects": scene.get("objects"),
                    "message": "detected {} bottle-like object(s) via VLM".format(len(bottles)),
                    "source": "vlm",
                }
            if scene.get("objects"):
                return {
                    "ok": False,
                    "count": 0,
                    "bottles": [],
                    "objects": scene.get("objects"),
                    "error": "VLM saw objects but none look like bottles; use detect_scene / grasp_object",
                    "source": "vlm",
                }
        yolo = self._detect_bottles_yolo(wait=min(float(wait), 3.0))
        if yolo.get("ok"):
            yolo["source"] = "yolo"
            return yolo
        return {
            "ok": False,
            "count": 0,
            "bottles": [],
            "error": "VLM: {}; YOLO: {}".format(
                scene.get("error") or scene.get("message"),
                yolo.get("error") or "no bottles",
            ),
            "vlm": scene,
            "yolo": yolo,
        }

    def _detect_bottles_yolo(self, wait: float = 5.0) -> dict:
        """等到一帧带有效 3D 的瓶子。detector 每帧都会发空 JSON，空帧不算看到。"""
        import rospy
        from std_msgs.msg import String

        topic = self.cfg.ros.get("bottles_topic", "/all_detected_objects")
        if not self._topic_has_publisher(topic):
            return {
                "ok": False,
                "count": 0,
                "bottles": [],
                "error": (
                    "no publisher on {}. detector_mdepth 没起来。"
                    "看 ~/.ros/arm_detection.log；常见原因是 start_detection 在 roscore 未就绪时启动（run_id mismatch）。"
                    "相机已起来后可再执行: roslaunch graspflow start_detection.launch"
                ).format(topic),
            }
        deadline = time.time() + float(wait)
        saw_msg = False
        while time.time() < deadline:
            raise_if_cancelled()
            remaining = deadline - time.time()
            if remaining <= 0:
                break
            try:
                msg = rospy.wait_for_message(topic, String, timeout=min(0.4, remaining))
                saw_msg = True
                self._on_bottles(msg)
            except rospy.ROSException:
                continue
            with self._lock:
                bottles = list(self._bottles)
            if bottles:
                now = time.time()
                bottles = [self._public_bottle(b, now) for b in bottles]
                return {
                    "ok": True,
                    "count": len(bottles),
                    "bottles": bottles,
                    "message": "detected {} bottle(s)".format(len(bottles)),
                }
        if not saw_msg:
            return {
                "ok": False,
                "count": 0,
                "bottles": [],
                "error": (
                    "detector 在跑，但 {}s 内 /all_detected_objects 没有任何消息。"
                    "YOLO 还在加载，或检测节点卡住。"
                ).format(wait),
            }
        return {
            "ok": False,
            "count": 0,
            "bottles": [],
            "error": (
                "画面上 YOLO 画框不等于 Agent 看到瓶子。"
                "{}s 内 /all_detected_objects 没有有效 3D 坐标："
                "深度无效、距离相机 <0.1m（夹在爪子里常见）、或 TF 失败都会丢掉。"
            ).format(wait),
        }

    def detect_hands(self, wait: float = 5.0) -> dict:
        import rospy
        from std_msgs.msg import String

        topic = self.cfg.ros.get("hands_topic", "/hands_positions")
        if not self._topic_has_publisher(topic) and not self._topic_has_publisher(
            self.cfg.ros.get("hands_topic_3", "/hands_positions_3")
        ):
            return {
                "ok": False,
                "count": 0,
                "hands": [],
                "error": "no publisher on hand topics; hand_detector not running",
            }
        deadline = time.time() + float(wait)
        while time.time() < deadline:
            raise_if_cancelled()
            hand = self.target_hand()
            if hand:
                break
            time.sleep(0.1)
        with self._lock:
            hands = list(self._hands)
        hand = self.target_hand(max_age=0)
        return {
            "ok": True,
            "count": len(hands),
            "hands": hands,
            "hand": hand,
            "message": "detected {} hand(s)".format(len(hands)) if hands else "no hands in recent detections",
        }

    def _public_bottle(self, b: dict, now: float = None) -> dict:
        now = time.time() if now is None else now
        out = {k: v for k, v in b.items() if k != "_wall"}
        out["age_s"] = round(now - float(b.get("_wall", now)), 3)
        return out

    def cached_bottles(self, max_age: float = 2.0):
        with self._lock:
            bottles = list(self._bottles)
        now = time.time()
        out = [self._public_bottle(b, now) for b in bottles]
        if max_age and max_age > 0:
            out = [b for b in out if float(b.get("age_s", 0)) <= max_age]
        return out

    def best_bottle(self) -> Optional[dict]:
        with self._lock:
            if not self._bottles:
                return None
            best = max(self._bottles, key=lambda b: b.get("confidence", 0.0))
        return self._public_bottle(best)

    def clear_bottles(self):
        with self._lock:
            self._bottles = []

    def clear_hands(self):
        with self._lock:
            self._hands = []
            self._hands_by_source = {}
            self._hands_wall = 0.0

    def target_hand(self, max_age: float = None) -> Optional[dict]:
        """合并腕部 / 第三人称检测，Y、Z 在范围内取 X 最小。对齐 planner_flow。"""
        ho = self.cfg.handover or {}
        if max_age is None:
            max_age = float(ho.get("hand_max_age", 0.8))
        y_min = float(ho.get("hand_y_min", -0.3))
        y_max = float(ho.get("hand_y_max", 0.3))
        z_min = float(ho.get("hand_z_min", 0.04))
        z_max = float(ho.get("hand_z_max", 0.45))
        with self._lock:
            if self._hands_by_source:
                hands = self._flatten_hands_unlocked(max_age)
            else:
                if max_age > 0 and self._hands_wall and (time.time() - self._hands_wall) > max_age:
                    return None
                hands = list(self._hands)
        valid = []
        for h in hands:
            y = float(h.get("y", 0))
            z = float(h.get("z", 0))
            if y < y_min or y > y_max:
                continue
            if z < z_min or z > z_max:
                continue
            valid.append(h)
        if not valid:
            return None
        return min(valid, key=lambda h: float(h.get("x", 0.0)))

    def closest_bottle(
        self,
        ref: List[float],
        min_dist: float = 0.06,
        max_age: float = 0.0,
        max_dist: float = None,
    ) -> Optional[dict]:
        with self._lock:
            bottles = list(self._bottles)
        if not bottles:
            return None
        now = time.time()
        best, best_d = None, 1e9
        rx, ry, rz = ref
        for b in bottles:
            age = now - float(b.get("_wall", now))
            if max_age > 0 and age > max_age:
                continue
            d = ((b["x"] - rx) ** 2 + (b["y"] - ry) ** 2 + (b["z"] - rz) ** 2) ** 0.5
            if d < best_d:
                best, best_d = b, d
        if best is None:
            return None
        if max_dist is not None and best_d > float(max_dist):
            return None
        _ = min_dist  # 兼容旧调用；关联距离用 max_dist
        return self._public_bottle(best, now)

    def closest_object(
        self,
        ref: List[float],
        max_age: float = 0.0,
        max_dist: float = None,
    ) -> Optional[dict]:
        with self._lock:
            objects = list(self._objects) if self._objects else list(self._bottles)
        if not objects:
            return None
        now = time.time()
        best, best_d = None, 1e9
        rx, ry, rz = ref
        for o in objects:
            age = now - float(o.get("_wall", now))
            if max_age > 0 and age > max_age:
                continue
            d = ((o["x"] - rx) ** 2 + (o["y"] - ry) ** 2 + (o["z"] - rz) ** 2) ** 0.5
            if d < best_d:
                best, best_d = o, d
        if best is None:
            return None
        if max_dist is not None and best_d > float(max_dist):
            return None
        return self._public_object(best, now)
