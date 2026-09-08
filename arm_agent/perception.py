#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""感知：订阅 graspflow 检测话题，解析瓶子 / 人手 3D 位置。"""
import json
import threading
import time
from typing import List, Optional

from .config import ArmConfig
from .ros_node import init_ros


class Perception:
    def __init__(self, cfg: ArmConfig):
        self.cfg = cfg
        self._lock = threading.Lock()
        self._bottles = []  # list of dict
        self._hands = []
        self._hands_wall = 0.0
        self._hands_by_source = {}  # source -> (wall_time, hands)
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

    def detect_bottles(self, wait: float = 5.0) -> dict:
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
