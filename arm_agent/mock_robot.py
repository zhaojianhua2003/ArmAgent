#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""无 ROS / 无真机时的 Mock，方便调试 LLM 工具调用。"""
import time


class MockRobot:
    def __init__(self, cfg):
        self.cfg = cfg
        self.joints = list(cfg.named_poses.get("home", [0.0] * 6))
        self.gripper = float(cfg.gripper.get("open", 0.069))
        self._gripper_cmd = self.gripper
        self._gripper_effort = 0.0
        self.enabled = False

    def enable_arm(self, enable=True):
        self.enabled = bool(enable)
        return {"ok": True, "message": "mock enable={}".format(enable), "enabled": self.enabled}

    def disable_arm(self):
        return self.enable_arm(False)

    def emergency_stop(self):
        return {"ok": True, "message": "mock emergency stop", "success": True}

    def reset_arm(self):
        return {"ok": True, "message": "mock reset", "success": True}

    def get_state(self):
        return {
            "ok": True,
            "message": "mock state",
            "joints": list(self.joints),
            "gripper": self.gripper,
            "gripper_effort": self._gripper_effort,
            "gripper_cmd": self._gripper_cmd,
            "connected": True,
        }

    def move_joints(self, joints, max_velocity=None, wait=True, timeout=30.0, stop_func=None):
        from .cancel import requested

        target = [float(v) for v in list(joints)[:6]]

        def combined_stop():
            if requested():
                return True
            if stop_func is not None:
                try:
                    return bool(stop_func())
                except Exception:
                    return False
            return False

        if stop_func is not None or requested():
            for _ in range(12):
                if combined_stop():
                    if requested():
                        return {
                            "ok": False,
                            "error": "cancelled by Ctrl+C",
                            "interrupted": True,
                            "cancelled": True,
                            "joints": list(self.joints),
                        }
                    return {
                        "ok": True,
                        "message": "motion interrupted for retarget",
                        "interrupted": True,
                        "joints": list(self.joints),
                    }
                time.sleep(0.05)
        self.joints = target
        return {"ok": True, "message": "mock moved joints", "joints": list(self.joints)}

    def move_to_named_pose(self, name, max_velocity=None, wait=True):
        if name not in self.cfg.named_poses:
            return {"ok": False, "error": "unknown pose {}".format(name)}
        return self.move_joints(self.cfg.named_poses[name])

    def open_gripper(self, wait=True):
        self._gripper_cmd = float(self.cfg.gripper.get("open", 0.069))
        self.gripper = self._gripper_cmd
        self._gripper_effort = 0.0
        return {"ok": True, "message": "mock gripper opened", "gripper": self.gripper}

    def close_gripper(self, wait=False):
        self._gripper_cmd = float(self.cfg.gripper.get("close", 0.0))
        self.gripper = 0.02  # 假装抓住了东西
        self._gripper_effort = 0.8
        return {"ok": True, "message": "mock gripper closed", "gripper": self.gripper}

    def set_gripper(self, position, wait=True):
        self._gripper_cmd = float(position)
        self.gripper = float(position)
        self._gripper_effort = 0.8 if 0.012 < self.gripper < 0.062 else 0.0
        return {"ok": True, "message": "mock gripper set", "gripper": self.gripper}

    def trigger_activation(self, active=True):
        return {"ok": True, "message": "mock activation={}".format(active), "active": bool(active)}

    def trigger_start_grasp(self):
        return {"ok": True, "message": "mock start_grasp"}

    def rebind(self):
        return None


class MockKinematics:
    def __init__(self, cfg):
        self.cfg = cfg
        self._ee = [0.35, 0.0, 0.20]

    def solve_ik(self, x, y, z, orientation=None, initial_joints=None, use_grasp_orientation=True, **_kwargs):
        self._ee = [float(x), float(y), float(z)]
        joints = [0.2 * y, 0.8, -0.3, 0.0, -0.6, 0.0]
        return {
            "ok": True,
            "reachable": True,
            "joints": joints,
            "position_error": 0.001,
            "orientation_error": 0.01,
            "target": [x, y, z],
        }

    def solve_fk(self, joints):
        return {
            "ok": True,
            "position": list(self._ee),
            "orientation_rpy": [0.0, 1.57, 0.0],
            "joints": list(joints)[:6],
        }

    def clip_grasp_z(self, z):
        z_floor = float((self.cfg.workspace or {}).get("z_floor", 0.03))
        return max(float(z), z_floor)


class MockPerception:
    def __init__(self, cfg):
        self.cfg = cfg
        now = time.time()
        self._objects = [
            {
                "id": 0,
                "label": "red mug",
                "class_name": "red mug",
                "confidence": 0.9,
                "x": 0.40,
                "y": 0.08,
                "z": 0.09,
                "bbox_xyxy": [100, 120, 220, 280],
                "_wall": now,
            },
            {
                "id": 1,
                "label": "bottle",
                "class_name": "bottle",
                "confidence": 0.88,
                "x": 0.42,
                "y": 0.05,
                "z": 0.08,
                "bbox_xyxy": [300, 140, 380, 320],
                "_wall": now,
            },
        ]
        self._bottles = [dict(self._objects[1])]
        self._hands = [{"confidence": 0.8, "x": 0.35, "y": -0.15, "z": 0.18}]
        self._last_snap = {
            "jpeg_b64": "",
            "bgr": None,
            "width": 640,
            "height": 480,
            "t": now,
        }

    def _public(self, o):
        d = {k: v for k, v in o.items() if k != "_wall"}
        d["age_s"] = 0.05
        return d

    def cached_objects(self, max_age=2.0):
        return [self._public(o) for o in self._objects]

    def cached_bottles(self, max_age=2.0):
        return [self._public(b) for b in self._bottles]

    def last_snap(self, max_age=5.0):
        return dict(self._last_snap)

    def clear_objects(self):
        return None

    def clear_bottles(self):
        return None

    def clear_hands(self):
        return None

    def match_object(self, query=None, object_id=None, max_age=3.0):
        from .vlm import match_object

        return match_object(self.cached_objects(), query=query, object_id=object_id)

    def detect_scene(self, wait=0.0):
        objs = self.cached_objects()
        return {
            "ok": True,
            "count": len(objs),
            "objects": objs,
            "message": "mock {} object(s)".format(len(objs)),
            "image_size": [640, 480],
        }

    def detect_bottles(self, wait=0.0):
        bottles = self.cached_bottles()
        return {
            "ok": True,
            "count": len(bottles),
            "bottles": bottles,
            "objects": self.cached_objects(),
            "message": "mock {} bottle(s)".format(len(bottles)),
            "source": "mock",
        }

    def detect_hands(self, wait=0.0):
        return {"ok": True, "count": 1, "hands": self._hands, "hand": self._hands[0], "message": "mock 1 hand"}

    def best_bottle(self):
        return self._public(self._bottles[0]) if self._bottles else None

    def target_hand(self, max_age=None):
        return self._hands[0] if self._hands else None

    def closest_bottle(self, ref, min_dist=0.06, max_age=0.0, max_dist=None):
        if not self._bottles:
            return None
        return self._public(self._bottles[0])

    def closest_object(self, ref, max_age=0.0, max_dist=None):
        if not self._objects:
            return None
        return self._public(self._objects[0])

    def propose_grasp_part(self, query=None, object_id=None, refresh=True, part_hint=None, wait=None, gripper=None):
        obj = self.match_object(query=query, object_id=object_id) or self._objects[0]
        pub = self._public(obj)
        part = part_hint or "body"
        gcfg = self.cfg.gripper or {}
        current = None
        if isinstance(gripper, dict):
            current = gripper.get("current_m", gripper.get("gripper"))
        span = {
            "current_m": round(float(current if current is not None else gcfg.get("open", 0.069)), 4),
            "max_m": float(gcfg.get("max", 0.07)),
            "open_m": float(gcfg.get("open", 0.069)),
        }
        span["current_cm"] = round(span["current_m"] * 100.0, 1)
        span["max_cm"] = round(span["max_m"] * 100.0, 1)
        span["open_cm"] = round(span["open_m"] * 100.0, 1)
        span["usable_m"] = round(max(0.01, min(span["max_m"], span["open_m"]) - 0.01), 4)
        span["usable_cm"] = round(span["usable_m"] * 100.0, 1)
        return {
            "ok": True,
            "found": True,
            "query": query,
            "object_id": pub.get("id"),
            "object_label": pub.get("label"),
            "part": part,
            "part_label": "mock " + part,
            "why": "mock grasp part within gripper {}".format(span["open_cm"]),
            "bbox_xyxy": pub.get("bbox_xyxy"),
            "x": pub.get("x"),
            "y": pub.get("y"),
            "z": pub.get("z"),
            "thickness_est_m": 0.04,
            "fit": "ok",
            "gripper": span,
            "reliable": True,
            "reused_snap": False,
            "object": pub,
            "hint": "mock: use these xyz with grasp_object",
        }


class MockStack:
    def status(self):
        return {
            "ok": True,
            "master": True,
            "piper_separated_ctrl": True,
            "detector_mdepth": True,
            "camera": True,
            "enable_srv": True,
            "joint_states_live": True,
            "robot_status": "normal",
            "can0_up": True,
            "connected": True,
            "nodes": ["mock"],
            "message": "mock stack healthy",
        }

    def restart_backend(self, with_detection=True):
        return {
            "ok": True,
            "message": "mock restart_arm_backend",
            "need_restart_chat": False,
        }

    def restart_full(self):
        return {
            "ok": True,
            "message": "mock restart_robot_stack",
            "need_restart_chat": True,
        }
