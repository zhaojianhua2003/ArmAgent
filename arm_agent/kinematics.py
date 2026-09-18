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


def get_pitched_side_orientation(target_position, pitch_rad=0.2) -> np.ndarray:
    """侧抓绕 TCP Z（手指开合轴）微调。

    pitch_rad > 0：接近轴 Y 上仰；< 0：接近轴下俯。
    桌面高度 j5 到位限时，略下俯（约 -0.18）才解得出。
    """
    R = get_grasp_orientation(target_position)
    x_axis, y_axis = R[:, 0], R[:, 1]
    c = float(np.cos(pitch_rad))
    s = float(np.sin(pitch_rad))
    x2 = c * x_axis + s * y_axis
    y2 = -s * x_axis + c * y_axis
    x2 = x2 / max(np.linalg.norm(x2), 1e-9)
    y2 = y2 / max(np.linalg.norm(y2), 1e-9)
    z2 = np.cross(x2, y2)
    z2 = z2 / max(np.linalg.norm(z2), 1e-9)
    y2 = np.cross(z2, x2)
    y2 = y2 / max(np.linalg.norm(y2), 1e-9)
    return np.column_stack([x2, y2, z2])


def _horizontal_opening_axis(target_position=None, long_axis_xy=None) -> np.ndarray:
    """夹爪开合方向（TCP Z）：水平，且尽量垂直于躺瓶长轴。"""
    z_axis = None
    if long_axis_xy is not None and len(long_axis_xy) >= 2:
        lx, ly = float(long_axis_xy[0]), float(long_axis_xy[1])
        ln = (lx * lx + ly * ly) ** 0.5
        if ln > 1e-6:
            # 长轴 × 世界Z → XY 平面内的短轴（捏瓶子直径）
            z_axis = np.array([ly / ln, -lx / ln, 0.0])
    if z_axis is None:
        # 默认左右开合（世界 Y）：夹爪横着，不要竖着
        z_axis = np.array([0.0, 1.0, 0.0])
    zn = np.linalg.norm(z_axis)
    if zn < 1e-6:
        z_axis = np.array([0.0, 1.0, 0.0])
    else:
        z_axis = z_axis / zn
    return z_axis


def get_topdown_orientation(
    target_position=None, yaw_offset=0.0, long_axis_xy=None
) -> np.ndarray:
    """躺瓶顶抓：TCP Y 朝下接近（Piper 夹爪接近轴是 Y，不是 Z）。

    侧抓约定：Y=径向水平接近，X=朝下，Z=切向=手指开合。
    顶抓把 Y 转到朝下，Z 保持水平，夹爪横着从上面捏，避免竖着夹。
    yaw_offset 绕接近轴（Y）转，换手指开合方向。
    """
    y_axis = np.array([0.0, 0.0, -1.0])
    z_axis = _horizontal_opening_axis(target_position, long_axis_xy)
    x_axis = np.cross(y_axis, z_axis)
    xnrm = np.linalg.norm(x_axis)
    if xnrm < 1e-6:
        z_axis = np.array([1.0, 0.0, 0.0])
        x_axis = np.cross(y_axis, z_axis)
        xnrm = np.linalg.norm(x_axis)
    x_axis = x_axis / xnrm
    z_axis = np.cross(x_axis, y_axis)
    z_axis = z_axis / max(np.linalg.norm(z_axis), 1e-9)
    if abs(float(yaw_offset or 0.0)) > 1e-6:
        c = float(np.cos(yaw_offset))
        s = float(np.sin(yaw_offset))
        x2 = c * x_axis + s * z_axis
        z2 = -s * x_axis + c * z_axis
        x_axis, z_axis = x2, z2
    return np.column_stack([x_axis, y_axis, z_axis])


def get_pitched_topdown_orientation(
    target_position, tilt_rad=0.45, long_axis_xy=None, yaw_offset=0.0
) -> np.ndarray:
    """近顶抓：TCP Y 相对竖直向基座倾斜，手指仍水平开合。"""
    x, y = float(target_position[0]), float(target_position[1])
    dist = (x * x + y * y) ** 0.5
    if dist > 1e-6:
        xn, yn = x / dist, y / dist
    else:
        xn, yn = 1.0, 0.0
    tilt = float(tilt_rad)
    y_axis = np.array([-np.sin(tilt) * xn, -np.sin(tilt) * yn, -np.cos(tilt)])
    ynrm = np.linalg.norm(y_axis)
    if ynrm < 1e-6:
        return get_topdown_orientation(
            target_position, yaw_offset=yaw_offset, long_axis_xy=long_axis_xy
        )
    y_axis = y_axis / ynrm
    candidates = [
        _horizontal_opening_axis(target_position, long_axis_xy),
        np.array([yn, -xn, 0.0]),
        np.array([0.0, 1.0, 0.0]),
        np.array([1.0, 0.0, 0.0]),
    ]
    best = None
    for z_try in candidates:
        x_try = np.cross(y_axis, z_try)
        n = np.linalg.norm(x_try)
        if n < 1e-6:
            continue
        x_try = x_try / n
        z_fin = np.cross(x_try, y_axis)
        zn = np.linalg.norm(z_fin)
        if zn < 1e-6:
            continue
        z_fin = z_fin / zn
        score = abs(float(z_fin[2]))  # 手指尽量水平
        if best is None or score < best[0]:
            best = (score, x_try, z_fin)
    if best is None:
        return get_topdown_orientation(
            target_position, yaw_offset=yaw_offset, long_axis_xy=long_axis_xy
        )
    x_axis, z_axis = best[1], best[2]
    if abs(float(yaw_offset or 0.0)) > 1e-6:
        c = float(np.cos(yaw_offset))
        s = float(np.sin(yaw_offset))
        x2 = c * x_axis + s * z_axis
        z2 = -s * x_axis + c * z_axis
        x_axis, z_axis = x2, z2
    return np.column_stack([x_axis, y_axis, z_axis])


def calculate_topdown_approach(target_pos, height=0.12):
    """顶抓接近点：正上方抬高 height 米。"""
    x, y, z = target_pos
    return [float(x), float(y), float(z) + float(height)]


def offset_surface_to_axis(target_pos, radius=0.03):
    """表面点沿基座 XY 径向外推 radius，近似圆柱轴线。"""
    x, y, z = float(target_pos[0]), float(target_pos[1]), float(target_pos[2])
    xy = (x * x + y * y) ** 0.5
    if xy < 1e-6 or radius <= 0:
        return [x, y, z]
    scale = (xy + float(radius)) / xy
    return [scale * x, scale * y, z]


def calculate_mode_approach(target_pos, mode="side", distance=0.12):
    """按抓取方式生成接近点：顶抓抬高，侧抓沿径向后退。不缩短 distance。"""
    if (mode or "").lower() in ("top", "topdown", "y_down"):
        return calculate_topdown_approach(target_pos, height=distance)
    pos = calculate_approach_position(target_pos, distance=distance)
    pos[2] = float(target_pos[2])
    return pos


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
        motion = cfg.motion or {}
        self.solver.set_tolerances(
            float(motion.get("ik_pos_tol", 0.005)),
            float(motion.get("ik_rot_tol", 0.25)),
        )

    def _ik_tolerances(self, pos_tol, rot_tol):
        motion = self.cfg.motion or {}
        return (
            float(pos_tol if pos_tol is not None else motion.get("ik_pos_tol", 0.005)),
            float(rot_tol if rot_tol is not None else motion.get("ik_rot_tol", 0.25)),
        )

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
        long_axis_xy: Optional[Sequence[float]] = None,
    ) -> dict:
        target = [float(x), float(y), float(z)]
        mode = (mode or "").lower().strip()
        if orientation is None:
            if mode in ("top", "topdown", "y_down"):
                orientation = get_topdown_orientation(
                    orient_xyz or target, long_axis_xy=long_axis_xy
                )
            elif use_grasp_orientation:
                orientation = get_grasp_orientation(orient_xyz or target)
            else:
                orientation = np.eye(3)

        pos_tol, rot_tol = self._ik_tolerances(pos_tol, rot_tol)
        old_pos = self.solver.position_tolerance
        old_rot = self.solver.orientation_tolerance
        self.solver.set_tolerances(pos_tol, rot_tol)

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
            if mode in ("top", "topdown"):
                seeds.append(arm_joints_to_chain([0.0, 1.2, -0.8, 0.0, -1.2, 0.0]))
                seeds.append(arm_joints_to_chain([0.0, 1.1, -0.4, 1.57, -1.0, 0.0]))
                seeds.append(arm_joints_to_chain([0.0, 1.1, -0.4, -1.57, -1.0, 0.0]))
                seeds.append(arm_joints_to_chain([0.0, 1.4, -0.9, 1.57, -0.9, 0.0]))
                seeds.append(arm_joints_to_chain([0.0, 0.9, -0.5, 0.0, 1.2, 0.0]))
                seeds.append(arm_joints_to_chain([0.0, 1.4, -1.0, 0.0, -1.0, 0.0]))
            else:
                # 桌面侧抓：肘部收、腕部位于 j5 下限附近
                seeds.append(arm_joints_to_chain([0.0, 2.05, -0.55, 0.0, -1.22, 0.0]))
                seeds.append(arm_joints_to_chain([0.0, 1.7, -0.35, 0.0, -1.22, 0.0]))
                seeds.append(arm_joints_to_chain([0.15, 2.05, -0.55, 0.0, -1.22, 0.0]))
                seeds.append(arm_joints_to_chain([-0.15, 2.05, -0.55, 0.0, -1.22, 0.0]))

        best = None
        try:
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
                    "pos_tol": pos_tol,
                    "rot_tol": rot_tol,
                }
                if success:
                    return cand
                if best is None or float(pos_err) < best["position_error"]:
                    best = cand
        finally:
            self.solver.set_tolerances(old_pos, old_rot)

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
        """不再把抓取高度夹到 6–12 cm，只保证不低于工作空间地板。"""
        z_floor = float((self.cfg.workspace or {}).get("z_floor", 0.03))
        return max(float(z), z_floor)


def os_path_exists(p):
    import os
    return os.path.exists(p)
