#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Publish EEF target for LeRobot recording + wrap piper_lerobot Trigger services.

Used while ArmAgent controls the arm (joint/IK path). A 15 Hz timer publishes
/piper/eef_target from FK(xyz+quat) + gripper open/close so record_episode.py
can log two RGB views without teleop.

If the recorder node is not running, start() launches it. Save waits for
H.264 transcode of color.mp4 (wrist) and color3.mp4 (third-person).
"""
from __future__ import annotations

import os
import subprocess
import threading
import time
from typing import Optional


def _rpy_to_wxyz(roll, pitch, yaw):
    from transforms3d.euler import euler2quat

    # transforms3d returns (w, x, y, z)
    return euler2quat(float(roll), float(pitch), float(yaw), axes="sxyz")


class EpisodeRecorderBridge:
    def __init__(self, robot, kinematics, cfg, rate_hz: float = None):
        rec_cfg = getattr(cfg, "recording", None) or {}
        self.robot = robot
        self.kin = kinematics
        self.cfg = cfg
        self.rate_hz = float(rate_hz if rate_hz is not None else rec_cfg.get("fps", 15.0))
        self._lock = threading.Lock()
        self._pub = None
        self._task_pub = None
        self._timer = None
        self._grip_open = float((cfg.gripper or {}).get("open", 0.069))
        self._script = rec_cfg.get(
            "script",
            "/home/ap/robot_ws/src/piper_lerobot/scripts/record_episode.py",
        )
        self._out = rec_cfg.get(
            "out",
            "/home/ap/robot_ws/src/piper_lerobot/raw",
        )
        self._log_path = os.path.expanduser("~/.ros/arm_agent_recorder.log")
        self._recorder_proc = None
        self._init_ros()

    def _init_ros(self):
        import rospy
        from std_msgs.msg import Float64MultiArray, String

        self._pub = rospy.Publisher("/piper/eef_target", Float64MultiArray, queue_size=1)
        self._task_pub = rospy.Publisher("/piper_lerobot/task", String, queue_size=1, latch=True)
        self._timer = rospy.Timer(rospy.Duration(1.0 / self.rate_hz), self._on_timer)

    def _gripper_close_cmd(self) -> float:
        """0=open, 1=closed for LingBot-VA action channel."""
        state = self.robot.get_state()
        width = None
        if state.get("ok"):
            if state.get("gripper") is not None:
                width = float(state["gripper"])
            elif state.get("gripper_cmd") is not None:
                width = float(state["gripper_cmd"])
        if width is None:
            cmd = getattr(self.robot, "_gripper_cmd", None)
            width = float(cmd) if cmd is not None else self._grip_open
        # map width -> close in [0,1]
        open_w = max(self._grip_open, 1e-6)
        return float(max(0.0, min(1.0, 1.0 - width / open_w)))

    def _current_eef8(self):
        state = self.robot.get_state()
        if not state.get("ok") or not state.get("joints"):
            return None
        fk = self.kin.solve_fk(state["joints"])
        if not fk.get("ok"):
            return None
        x, y, z = fk["position"]
        r, p, yaw = fk["orientation_rpy"]
        qw, qx, qy, qz = _rpy_to_wxyz(r, p, yaw)
        g = self._gripper_close_cmd()
        return [x, y, z, qw, qx, qy, qz, g]

    def _on_timer(self, _evt):
        eef = self._current_eef8()
        if eef is None or self._pub is None:
            return
        from std_msgs.msg import Float64MultiArray

        msg = Float64MultiArray()
        msg.data = [float(v) for v in eef]
        self._pub.publish(msg)

    def set_task(self, task: str):
        from std_msgs.msg import String

        if self._task_pub is not None:
            self._task_pub.publish(String(data=str(task)))
        return {"ok": True, "task": task}

    def _service_ready(self, timeout: float = 0.4) -> bool:
        import rospy

        try:
            rospy.wait_for_service("/piper_lerobot/start", timeout=timeout)
            return True
        except Exception:
            return False

    def _spawn_recorder(self, task: Optional[str] = None):
        task = (task or "pick the bottle").replace("'", " ")
        wrapper = (
            "source /home/ap/miniconda3/etc/profile.d/conda.sh && "
            "conda activate py38 && "
            "source /opt/ros/noetic/setup.bash && "
            "source /home/ap/robot_ws/setup.bash && "
            "stdbuf -oL -eL python {script} --task '{task}' --fps {fps} --out {out}"
        ).format(
            script=self._script,
            task=task,
            fps=self.rate_hz,
            out=self._out,
        )
        os.makedirs(os.path.dirname(self._log_path), exist_ok=True)
        log = open(self._log_path, "w")
        proc = subprocess.Popen(
            ["bash", "-lc", wrapper],
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
        self._recorder_proc = proc
        return proc

    def ensure_recorder(self, task: Optional[str] = None):
        """Start record_episode.py if /piper_lerobot/start is not advertised."""
        if self._service_ready(0.4):
            return {"ok": True, "recorder": "already running"}
        try:
            self._spawn_recorder(task=task)
        except Exception as e:
            return {
                "ok": False,
                "error": "failed to spawn recorder: {}".format(e),
                "hint": "手动: python {} --task 'pick the bottle'".format(self._script),
            }
        deadline = time.time() + 25.0
        while time.time() < deadline:
            if self._service_ready(0.8):
                return {
                    "ok": True,
                    "recorder": "started",
                    "log": self._log_path,
                    "out": self._out,
                }
            time.sleep(0.4)
        return {
            "ok": False,
            "error": "recorder started but /piper_lerobot/start never appeared",
            "log": self._log_path,
            "hint": "看日志 {} ；确认两路相机 /camera/color 和 /camera_3/color 在发图".format(
                self._log_path
            ),
        }

    def _call_trigger(self, name: str, timeout: float = 3.0):
        import rospy
        from std_srvs.srv import Trigger

        try:
            rospy.wait_for_service(name, timeout=min(timeout, 8.0))
            proxy = rospy.ServiceProxy(name, Trigger)
            resp = proxy()
            return {"ok": bool(resp.success), "message": resp.message, "service": name}
        except Exception as e:
            return {
                "ok": False,
                "error": str(e),
                "service": name,
                "hint": "先启动: python {} --task '...'".format(self._script),
            }

    def start(self, task: Optional[str] = None):
        ensured = self.ensure_recorder(task=task)
        if not ensured.get("ok"):
            return ensured
        if task:
            self.set_task(task)
        last = None
        # Cameras may need a couple of frames after the recorder node comes up.
        for _ in range(10):
            last = self._call_trigger("/piper_lerobot/start", timeout=5.0)
            if last.get("ok"):
                last["recorder"] = ensured.get("recorder")
                last["out"] = self._out
                last["views"] = ["wrist color.mp4", "third color3.mp4"]
                return last
            text = str(last.get("message") or last.get("error") or "")
            if "waiting for sensors" in text:
                time.sleep(0.5)
                continue
            break
        if last is None:
            last = {"ok": False, "error": "start_recording produced no response"}
        last["recorder"] = ensured.get("recorder")
        return last

    def save(self):
        # H.264 transcode happens inside the service; wait for it.
        result = self._call_trigger("/piper_lerobot/save", timeout=90.0)
        msg = result.get("message") or ""
        if result.get("ok") and msg.startswith("{"):
            try:
                import json

                payload = json.loads(msg)
                result["episode_dir"] = payload.get("episode_dir")
                result["videos"] = payload.get("videos")
                result["frames"] = payload.get("frames")
                result["codec"] = payload.get("codec")
            except Exception:
                pass
        return result

    def discard(self):
        return self._call_trigger("/piper_lerobot/discard")
