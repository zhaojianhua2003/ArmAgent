#!/usr/bin/env python3
"""Piper real-robot client for the LingBot-VA websocket server.

Uses the same camera (/camera_3) and action layout as collection. IK matches
ArmAgent collection (ikpy full SO3), not GeomPlanner — dataset quat is
ikpy/wxyz where flange Y ≈ forward for side grasp; GeomPlanner only aims
R@+X and would either look "head-down" or fail IK if remapped.

Default is print-only; pass --move to actually command the arm.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from websocket_client_policy import WebsocketClientPolicy

PROMPT = "抓瓶回 home 松手"
CAM = "observation.images.image"

# Collection: color3.mp4 /camera_3/color → observation.images.image (not wrist image2)
_THIRD_COLOR_TOPIC = "/camera_3/color/image_raw"
_LEROBOT_SCRIPTS = Path("/home/ap/robot_ws/src/piper_lerobot/scripts")
_ARMAGENT = Path("/home/ap/ArmAgent")

_io = None

# Side-grasp seeds from ArmAgent kinematics (desk grasp, j5 near lower limit)
_SIDE_SEEDS = [
    [0.0, 2.05, -0.55, 0.0, -1.22, 0.0],
    [0.0, 1.7, -0.35, 0.0, -1.22, 0.0],
    [0.15, 2.05, -0.55, 0.0, -1.22, 0.0],
    [-0.15, 2.05, -0.55, 0.0, -1.22, 0.0],
    [0.0, 1.2, -0.8, 0.0, -1.2, 0.0],
]

# Reject IK branch flips: max L2 jump from current joints (rad)
_MAX_JOINT_JUMP = 1.2
# Cap per-step joint motion to reduce shake (rad, L2)
_MAX_STEP = 0.35


class _PiperIO:
    """Third-person RGB + fast ikpy IK → /joint_ctrl /gripper_ctrl."""

    def __init__(self, orient_mode: str = "geometric"):
        import threading

        import rospy
        from cv_bridge import CvBridge
        from sensor_msgs.msg import Image, JointState
        from std_msgs.msg import Float64

        if _LEROBOT_SCRIPTS.as_posix() not in sys.path:
            sys.path.insert(0, _LEROBOT_SCRIPTS.as_posix())
        if _ARMAGENT.as_posix() not in sys.path:
            sys.path.insert(0, _ARMAGENT.as_posix())

        from action_layout import gripper_close_to_width, unpack_action
        from arm_agent.config import load_config
        from arm_agent.kinematics import (
            Kinematics,
            arm_joints_to_chain,
            chain_to_arm_joints,
            get_grasp_orientation,
        )
        from transforms3d.quaternions import quat2mat

        self._unpack_action = unpack_action
        self._gripper_close_to_width = gripper_close_to_width
        self._quat2mat = quat2mat
        self._get_grasp_orientation = get_grasp_orientation
        self._arm_joints_to_chain = arm_joints_to_chain
        self._chain_to_arm_joints = chain_to_arm_joints
        self._orient_mode = orient_mode  # geometric | model | auto

        if not rospy.core.is_initialized():
            rospy.init_node("lingbot_va_arm_client", anonymous=True)

        self._lock = threading.Lock()
        self._rgb = None
        self._rgb_stamp = 0.0
        self._qpos = np.zeros(7, dtype=np.float64)
        self._have_joints = False
        self._last_cmd = None  # last commanded 6 joints
        self._bridge = CvBridge()

        cfg = load_config(_ARMAGENT / "config.yaml")
        self._kin = Kinematics(cfg)
        self._pos_tol = float((cfg.motion or {}).get("ik_pos_tol", 0.012))
        self._rot_tol = float((cfg.motion or {}).get("ik_rot_tol", 0.4))
        self._kin.solver.set_tolerances(self._pos_tol, self._rot_tol)

        self._joint_pub = rospy.Publisher("/joint_ctrl", JointState, queue_size=1)
        self._gripper_pub = rospy.Publisher("/gripper_ctrl", Float64, queue_size=1)
        rospy.Subscriber(
            _THIRD_COLOR_TOPIC,
            Image,
            self._on_rgb,
            queue_size=1,
            buff_size=2 ** 24,
        )
        rospy.Subscriber("/robot/joint_states", JointState, self._on_joints, queue_size=1)
        rospy.Subscriber("/robot/joint_states_raw", JointState, self._on_joints, queue_size=1)
        print(
            "PiperIO ready (fast IK, orient={}, max_step={})".format(
                self._orient_mode, _MAX_STEP
            ),
            flush=True,
        )

    def _on_rgb(self, msg):
        bgr = self._bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        rgb = np.ascontiguousarray(bgr[:, :, ::-1], dtype=np.uint8)
        with self._lock:
            self._rgb = rgb
            self._rgb_stamp = time.time()

    def _on_joints(self, msg):
        if len(msg.position) < 6:
            return
        with self._lock:
            n = min(7, len(msg.position))
            self._qpos[:n] = np.asarray(msg.position[:n], dtype=np.float64)
            self._have_joints = True

    def capture_rgb(self, timeout: float = 2.0, allow_stale: bool = False) -> np.ndarray:
        """Grab latest third-person frame. allow_stale: reuse last frame (keyframe loop)."""
        import rospy

        deadline = time.time() + timeout
        while time.time() < deadline and not rospy.is_shutdown():
            with self._lock:
                frame = None if self._rgb is None else self._rgb.copy()
            if frame is not None:
                return frame
            rospy.sleep(0.01)
        with self._lock:
            frame = None if self._rgb is None else self._rgb.copy()
        if allow_stale and frame is not None:
            return frame
        raise TimeoutError("no frame on {}".format(_THIRD_COLOR_TOPIC))

    def _ref_joints(self) -> np.ndarray:
        with self._lock:
            measured = self._qpos[:6].copy() if self._have_joints else None
        if self._last_cmd is not None:
            return self._last_cmd.copy()
        if measured is not None:
            return measured
        return np.zeros(6, dtype=np.float64)

    def _orientation(self, xyz, q_wxyz):
        if self._orient_mode == "model":
            return self._quat2mat(q_wxyz)
        # geometric / auto: Agent side-grasp (fast + stable elbow)
        return self._get_grasp_orientation(xyz)

    def _try_ik(self, xyz, R, seed_chain):
        solver = self._kin.solver
        q, ok, pos_err, rot_err = solver.solve_ik(
            list(map(float, xyz)), np.array(R), initial_pose=seed_chain
        )
        if not ok:
            return None
        return np.asarray(self._chain_to_arm_joints(q), dtype=np.float64)

    def _solve_fast(self, xyz, q_wxyz, ref6: np.ndarray):
        """One geometric IK from ref seed; only on miss try 1–2 side seeds."""
        solver = self._kin.solver
        old_pos, old_rot = solver.position_tolerance, solver.orientation_tolerance
        solver.set_tolerances(self._pos_tol, self._rot_tol)
        try:
            R = self._orientation(xyz, q_wxyz)
            seeds = [self._arm_joints_to_chain(ref6)]
            for s in _SIDE_SEEDS[:2]:
                seeds.append(self._arm_joints_to_chain(s))

            best = None
            best_dist = 1e9
            for seed in seeds:
                joints = self._try_ik(xyz, R, seed)
                if joints is None:
                    continue
                dist = float(np.linalg.norm(joints - ref6))
                if dist < best_dist:
                    best_dist = dist
                    best = joints
                # good enough — stop early (keeps 5 Hz)
                if dist < 0.45:
                    break
            if best is None or best_dist > _MAX_JOINT_JUMP:
                return None
            return best
        finally:
            solver.set_tolerances(old_pos, old_rot)

    @staticmethod
    def _limit_step(ref6: np.ndarray, target6: np.ndarray) -> np.ndarray:
        delta = target6 - ref6
        n = float(np.linalg.norm(delta))
        if n <= _MAX_STEP or n < 1e-9:
            return target6
        return ref6 + delta * (_MAX_STEP / n)

    def send_to_piper(self, xyzquat_grip: np.ndarray) -> None:
        from sensor_msgs.msg import JointState
        from std_msgs.msg import Float64

        ee, gripper_close = self._unpack_action(xyzquat_grip)
        xyz = ee[:3]
        q = ee[3:7]

        if not self._have_joints:
            import rospy

            t0 = time.time()
            while not self._have_joints and time.time() - t0 < 2.0 and not rospy.is_shutdown():
                rospy.sleep(0.02)
            if not self._have_joints:
                print("IK skip: no /robot/joint_states yet", flush=True)
                return

        ref = self._ref_joints()
        target = self._solve_fast(xyz, q, ref)
        if target is None:
            # keep last command — don't freeze/jitter on failed frames
            return

        joints = self._limit_step(ref, target)
        self._last_cmd = joints.copy()
        js = JointState()
        js.name = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]
        js.position = [float(v) for v in joints]
        self._joint_pub.publish(js)
        width = self._gripper_close_to_width(gripper_close)
        self._gripper_pub.publish(Float64(data=float(width)))


def _ensure_io(orient_mode: str = "geometric"):
    global _io
    if _io is None:
        _io = _PiperIO(orient_mode=orient_mode)
    return _io


def capture_rgb(timeout: float = 2.0, allow_stale: bool = False) -> np.ndarray:
    """Return one third-person RGB frame, HxWx3 uint8."""
    return _ensure_io().capture_rgb(timeout=timeout, allow_stale=allow_stale)


def send_to_piper(xyzquat_grip: np.ndarray) -> None:
    """Send one 8-d absolute EEF command via fast ikpy + step limit."""
    _ensure_io().send_to_piper(xyzquat_grip)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=29536)
    p.add_argument("--move", action="store_true", help="actually send commands to the arm")
    p.add_argument("--max-chunks", type=int, default=8)
    p.add_argument(
        "--orient",
        choices=("geometric", "model", "auto"),
        default="geometric",
        help="geometric=Agent side-grasp (default, fast/stable); model=VA quat",
    )
    p.add_argument("--hz", type=float, default=5.0, help="command rate while executing a chunk")
    args = p.parse_args()

    print(f"connecting ws://{args.host}:{args.port} ...", flush=True)
    try:
        model = WebsocketClientPolicy(host=args.host, port=args.port)
    except Exception as e:
        raise SystemExit(
            f"连不上推理服务 ws://{args.host}:{args.port}: {e}\n"
            "4060 到不了 172.31.32.2。先在 Mac 或 4060 上开隧道:\n"
            "  ssh -N -L 29536:127.0.0.1:29536 zhaojianhua@<gpu-host>\n"
            "然后 --host 127.0.0.1 --port 29536"
        )
    print("ws connected, sending reset ...", flush=True)
    model.infer(dict(reset=True, prompt=PROMPT))
    print("reset ok, prompt=", PROMPT, flush=True)

    if args.move:
        _ensure_io(orient_mode=args.orient)

    dt = 1.0 / max(args.hz, 1e-3)
    first = True
    for chunk in range(args.max_chunks):
        frame = capture_rgb(timeout=2.0, allow_stale=False)
        assert frame.ndim == 3 and frame.shape[2] == 3, frame.shape
        ret = model.infer(dict(obs={CAM: frame}, prompt=PROMPT))
        action = np.asarray(ret["action"])  # [8, 4, 4]
        print(
            f"chunk {chunk} shape={action.shape} "
            f"xyz=({action[0,1,0]:.3f},{action[1,1,0]:.3f},{action[2,1,0]:.3f}) "
            f"grip={action[7,1,0]:.3f} infer_ms={ret.get('server_timing', {}).get('infer_ms')}",
            flush=True,
        )

        key_frames = []
        start = 1 if first else 0
        for i in range(start, action.shape[1]):
            for j in range(action.shape[2]):
                t0 = time.time()
                cmd = action[:, i, j]
                if args.move:
                    send_to_piper(cmd)
                else:
                    print("  dry", np.array2string(cmd, precision=3, suppress_small=True))
                # reuse last cam frame if briefly dropped — don't stall 2s
                key_frames.append({CAM: capture_rgb(timeout=0.05, allow_stale=True)})
                remain = dt - (time.time() - t0)
                if remain > 0:
                    time.sleep(remain)
        first = False
        model.infer(dict(
            obs=key_frames,
            compute_kv_cache=True,
            imagine=False,
            state=action,
        ))


if __name__ == "__main__":
    main()
