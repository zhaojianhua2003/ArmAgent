#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""无 ROS / 无真机时的 Mock，方便调试 LLM 工具调用。"""


class MockRobot:
    def __init__(self, cfg):
        self.cfg = cfg
        self.joints = list(cfg.named_poses.get("home", [0.0] * 6))
        self.gripper = float(cfg.gripper.get("open", 0.069))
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
            "connected": True,
        }

    def move_joints(self, joints, max_velocity=None, wait=True, timeout=30.0, stop_func=None):
        self.joints = [float(v) for v in list(joints)[:6]]
        return {"ok": True, "message": "mock moved joints", "joints": list(self.joints)}

    def move_to_named_pose(self, name, max_velocity=None, wait=True):
        if name not in self.cfg.named_poses:
            return {"ok": False, "error": "unknown pose {}".format(name)}
        return self.move_joints(self.cfg.named_poses[name])

    def open_gripper(self, wait=True):
        self.gripper = float(self.cfg.gripper.get("open", 0.069))
        return {"ok": True, "message": "mock gripper opened", "gripper": self.gripper}

    def close_gripper(self, wait=False):
        self.gripper = 0.02  # 假装抓住了东西
        return {"ok": True, "message": "mock gripper closed", "gripper": self.gripper}

    def set_gripper(self, position, wait=True):
        self.gripper = float(position)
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
        return min(max(float(z), 0.06), 0.12)


class MockPerception:
    def __init__(self, cfg):
        self.cfg = cfg
        self._bottles = [{"class_name": "bottle", "confidence": 0.9, "x": 0.42, "y": 0.05, "z": 0.08}]
        self._hands = [{"confidence": 0.8, "x": 0.35, "y": -0.15, "z": 0.18}]

    def detect_bottles(self, wait=0.0):
        return {"ok": True, "count": 1, "bottles": self._bottles, "message": "mock 1 bottle"}

    def detect_hands(self, wait=0.0):
        return {"ok": True, "count": 1, "hands": self._hands, "hand": self._hands[0], "message": "mock 1 hand"}

    def best_bottle(self):
        return self._bottles[0]

    def clear_bottles(self):
        return None

    def clear_hands(self):
        return None

    def target_hand(self, max_age=None):
        return self._hands[0] if self._hands else None

    def closest_bottle(self, ref, min_dist=0.06):
        return self._bottles[0]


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
