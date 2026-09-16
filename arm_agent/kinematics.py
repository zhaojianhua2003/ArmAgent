#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""运动学：包装 graspflow 的 PiperIKSolver，以及抓取接近位姿计算。"""
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .config import ArmConfig
from .ros_node import ensure_graspflow_path


def chain_to_arm_joints(q: Sequence[float]) -> List[float]:
    """ikpy 链：base + 6 关节 + 2 夹爪虚拟关节 -> 6 关节。"""
    q = list(q)
    if len(q) >= 7:
        return [float(x) for x in q[1:7]]
    return [float(x) for x in q[:6]]


def arm_joints_to_chain(q6: Sequence[float]) -> List[float]:
    return [0.0] + [float(x) for x in list(q6)[:6]] + [0.0, 0.0]


def calculate_approach_position(target_pos, distance=0.12):
    """在 XY 平面上沿径向后退 distance 米，Z 不变。与 planner_flow 一致。"""
    x, y, z = target_pos
    xy = (x * x + y * y) ** 0.5
    if xy > 0:
        scale = max(0.0, (xy - distance) / xy)
        return [scale * x, scale * y, z]
    return [0.0, 0.0, z]


def calculate_approach_position_to_hand(target_pos, distance=0.05, max_x=0.75):
    """人手接近位：XY 径向后退 distance，X 不超过 max_x。与 planner_flow 一致。"""
    x, y, z = target_pos
    xy = (x * x + y * y) ** 0.5
    cap = min(float(max_x), x) if x > 0 else x
    if xy > 0 and x != 0:
        scale1 = cap / x
        scale2 = max(0.0, (xy - distance) / xy)
        scale = min(scale1, scale2)
        return [scale * x, scale * y, z]
    return [0.0, 0.0, z]


def get_grasp_orientation(target_position) -> np.ndarray:
    """末端朝向目标径向的侧抓姿态（planner_flow.get_target_orientation）。"""
    x, y, z = target_position
    dist = (x * x + y * y) ** 0.5
    if dist > 0:
        xn, yn = x / dist, y / dist
    else:
        xn, yn = 1.0, 0.0
    return np.array([
        [0, 0, -1],
        [xn, yn, 0],
        [yn, -xn, 0],
    ]).T


def get_topdown_orientation(target_position=None) -> np.ndarray:
    """顶抓：末端 Z 朝下（-world Z），X 沿径向，便于矮罐/扁平物从上夹。

    列向量为末端坐标系在 base 下的轴向。
    """
    if target_position is None:
        xn, yn = 1.0, 0.0
    else:
        x, y = float(target_position[0]), float(target_position[1])
        dist = (x * x + y * y) ** 0.5
        if dist > 1e-6:
            xn, yn = x / dist, y / dist
        else:
            xn, yn = 1.0, 0.0
    # X: 径向水平；Y: 水平切向；Z: 朝下
    x_axis = np.array([xn, yn, 0.0])
    z_axis = np.array([0.0, 0.0, -1.0])
    y_axis = np.cross(z_axis, x_axis)
    ynrm = np.linalg.norm(y_axis)
    if ynrm < 1e-6:
        y_axis = np.array([0.0, 1.0, 0.0])
    else:
        y_axis = y_axis / ynrm
    x_axis = np.cross(y_axis, z_axis)
    return np.column_stack([x_axis, y_axis, z_axis])


def calculate_topdown_approach(target_pos, height=0.12):
    """顶抓接近点：正上方抬高 height 米。"""
    x, y, z = target_pos
    return [float(x), float(y), float(z) + float(height)]


def rpy_to_rotation(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    return Rz @ Ry @ Rx


def rotation_to_rpy(R: np.ndarray) -> List[float]:
    sy = np.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
    if sy > 1e-6:
        roll = np.arctan2(R[2, 1], R[2, 2])
        pitch = np.arctan2(-R[2, 0], sy)
        yaw = np.arctan2(R[1, 0], R[0, 0])
    else:
        roll = np.arctan2(-R[1, 2], R[1, 1])
        pitch = np.arctan2(-R[2, 0], sy)
        yaw = 0.0
    return [float(roll), float(pitch), float(yaw)]


class Kinematics:
    def __init__(self, cfg: ArmConfig):
        ensure_graspflow_path(cfg.graspflow_src)
        from arm_sovler import PiperIKSolver

        if not os_path_exists(cfg.urdf):
            raise FileNotFoundError("URDF not found: {}".format(cfg.urdf))
        self.cfg = cfg
        self.solver = PiperIKSolver(cfg.urdf)

    def solve_ik(
        self,
        x: float,
        y: float,
        z: float,
        orientation: Optional[np.ndarray] = None,
        initial_joints: Optional[Sequence[float]] = None,
        use_grasp_orientation: bool = True,
        orient_xyz: Optional[Sequence[float]] = None,
        pos_tol: Optional[float] = None,
        rot_tol: Optional[float] = None,
        quick: bool = False,
        mode: Optional[str] = None,
    ) -> dict:
        target = [float(x), float(y), float(z)]
        mode = (mode or "").lower().strip()
        if orientation is None:
            if mode in ("top", "topdown", "y_down"):
                orientation = get_topdown_orientation(orient_xyz or target)
            elif use_grasp_orientation:
                orientation = get_grasp_orientation(orient_xyz or target)
            else:
                orientation = np.eye(3)

        if quick:
            seeds = []
            if initial_joints is not None:
                seeds.append(arm_joints_to_chain(initial_joints))
            if not seeds:
                seeds.append(self.solver.initial_pose)
        else:
            seeds = [self.solver.initial_pose]
            if initial_joints is not None:
                seeds.append(arm_joints_to_chain(initial_joints))
            for pose in self.cfg.named_poses.values():
                seeds.append(arm_joints_to_chain(pose))
            # 顶抓常需腕部更弯：额外种子把 j5 推到限位附近、肘部抬高
            if mode in ("top", "topdown", "y_down"):
                seeds.append(arm_joints_to_chain([0.0, 1.2, -0.8, 0.0, -1.2, 0.0]))
                seeds.append(arm_joints_to_chain([0.0, 0.9, -0.5, 0.0, 1.2, 0.0]))
                seeds.append(arm_joints_to_chain([0.0, 1.4, -1.0, 0.0, -1.0, 0.0]))

        best = None
        for seed in seeds:
            q, success, pos_err, rot_err = self.solver.solve_ik(
                target, np.array(orientation), initial_pose=seed
            )
            cand = {
                "ok": bool(success),
                "reachable": bool(success),
                "joints": chain_to_arm_joints(q),
                "position_error": float(pos_err),
                "orientation_error": float(rot_err),
                "target": target,
                "mode": mode or ("side" if use_grasp_orientation else "custom"),
            }
            if success:
                return cand
            if best is None or float(pos_err) < best["position_error"]:
                best = cand

        # 顶抓：完整姿态失败时退到 arm_sovler.solve_ik_y_down（只约束 Y 朝下）
        if mode in ("top", "topdown", "y_down") and hasattr(self.solver, "solve_ik_y_down"):
            seed = seeds[0] if seeds else None
            try:
                q, success, pos_err, rot_err = self.solver.solve_ik_y_down(
                    target, initial_pose=seed
                )
                cand = {
                    "ok": bool(success),
                    "reachable": bool(success),
                    "joints": chain_to_arm_joints(q),
                    "position_error": float(pos_err),
                    "orientation_error": float(rot_err),
                    "target": target,
                    "mode": "y_down",
                    "relaxed_orientation": True,
                }
                if success:
                    return cand
                if best is None or float(pos_err) < best.get("position_error", 1e9):
                    best = cand
            except Exception:
                pass

        if best is not None and pos_tol is not None and rot_tol is not None:
            if best["position_error"] <= float(pos_tol) and best["orientation_error"] <= float(rot_tol):
                best["ok"] = True
                best["reachable"] = True
                best["relaxed"] = True
                return best
        return best or {
            "ok": False,
            "reachable": False,
            "joints": [],
            "position_error": -1.0,
            "orientation_error": -1.0,
            "target": target,
        }

    def solve_fk(self, joints: Sequence[float]) -> dict:
        q = arm_joints_to_chain(joints)
        pos, rot = self.solver.get_current_end_effector_pose(q)
        return {
            "ok": True,
            "position": [float(v) for v in pos],
            "orientation_rpy": rotation_to_rpy(np.array(rot)),
            "joints": [float(v) for v in joints[:6]],
        }

    def clip_grasp_z(self, z: float) -> float:
        z_min = float(self.cfg.motion.get("z_min", 0.06))
        z_max = float(self.cfg.motion.get("z_max", 0.12))
        return min(max(float(z), z_min), z_max)


def os_path_exists(p):
    import os
    return os.path.exists(p)
