#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""重启机械臂底层：控制节点 / 检测 / 全栈。默认不杀 roscore，避免当前 Agent 的 rospy 断掉。"""
import os
import subprocess
import time

from .config import ArmConfig


def _env():
    env = os.environ.copy()
    return env


def _run(cmd, timeout=30, check=False):
    return subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=timeout,
        env=_env(),
        check=check,
    )


def _pkill(pattern):
    try:
        r = _run(["pgrep", "-f", pattern], timeout=5)
        pids = r.stdout.strip()
        if not pids:
            return "no process for {}".format(pattern)
        _run(["pkill", "-9", "-f", pattern], timeout=5)
        return "killed {} ({})".format(pattern, pids.replace("\n", " "))
    except Exception as e:
        return "pkill {}: {}".format(pattern, e)


def _bash_sourced(inner, log_path, wait=False, timeout=120):
    """在 py38 + robot_ws 环境下跑命令。"""
    wrapper = (
        "source /home/ap/miniconda3/etc/profile.d/conda.sh && "
        "conda activate py38 && "
        "source /opt/ros/noetic/setup.bash && "
        "source /home/ap/robot_ws/setup.bash && "
        + inner
    )
    if wait:
        return _run(["bash", "-lc", wrapper], timeout=timeout)
    log = open(log_path, "w")
    proc = subprocess.Popen(
        ["bash", "-lc", wrapper],
        stdout=log,
        stderr=subprocess.STDOUT,
        env=_env(),
        start_new_session=True,
    )
    return proc


def _service_exists(name, timeout=5):
    try:
        r = _run(["rosservice", "list"], timeout=timeout)
        return name in r.stdout.split()
    except Exception:
        return False


def _topic_echo(topic, timeout=1.2):
    try:
        r = _run(
            ["timeout", str(timeout), "rostopic", "echo", topic, "-n", "1"],
            timeout=timeout + 1.5,
        )
        return (r.stdout or "").strip() if r.returncode == 0 else ""
    except Exception:
        return ""


def _can0_up():
    try:
        r = _run(["ip", "link", "show", "can0"], timeout=3)
        text = r.stdout or ""
        return r.returncode == 0 and "UP" in text
    except Exception:
        return False


def _nodes():
    try:
        r = _run(["rosnode", "list"], timeout=5)
        if r.returncode != 0:
            return []
        return [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]
    except Exception:
        return []


class StackManager:
    def __init__(self, cfg: ArmConfig, robot=None):
        self.cfg = cfg
        self.robot = robot
        stack = getattr(cfg, "stack", None) or {}
        self.kill_script = stack.get("kill_script", "/home/ap/kill_robot_all.sh")
        self.start_script = stack.get("start_script", "/home/ap/start_arm_dev.sh")
        self.enable_srv = cfg.ros.get("enable_srv", "/robot/enable_srv")

    def status(self):
        nodes = _nodes()
        master_ok = bool(nodes)
        ctrl = any("piper_separated_ctrl" in n for n in nodes)
        detector = any("detector_mdepth" in n for n in nodes)
        camera = any(n.endswith("/camera") or n == "/camera/camera" for n in nodes)
        enable = _service_exists(self.enable_srv) if master_ok else False
        js_topic = self.cfg.ros.get("joint_states_topic", "/robot/joint_states")
        status_topic = self.cfg.ros.get("status_topic", "/robot/status")
        js_raw = _topic_echo(js_topic, timeout=1.2) if master_ok else ""
        status_raw = _topic_echo(status_topic, timeout=1.5) if master_ok else ""
        robot_status = ""
        for line in status_raw.splitlines():
            if line.strip().startswith("data:"):
                robot_status = line.split(":", 1)[1].strip().strip("'\"")
                break
        can_fps = None
        if "can_fps=" in robot_status:
            try:
                can_fps = float(robot_status.split("can_fps=", 1)[1].split()[0])
            except Exception:
                can_fps = None
        joint_states_live = bool(js_raw)
        disconnected = robot_status.startswith("disconnected") or (
            can_fps is not None and can_fps < 1.0
        )
        can0 = _can0_up()
        healthy = master_ok and ctrl and enable and joint_states_live and not disconnected
        return {
            "ok": healthy,
            "master": master_ok,
            "piper_separated_ctrl": ctrl,
            "detector_mdepth": detector,
            "camera": camera,
            "enable_srv": enable,
            "joint_states_live": joint_states_live,
            "robot_status": robot_status or None,
            "can_fps": can_fps,
            "can0_up": can0,
            "connected": joint_states_live and not disconnected,
            "nodes": nodes,
            "message": (
                "stack healthy"
                if healthy
                else "stack unhealthy: master={} ctrl={} enable_srv={} joint_states={} robot_status={} can0={}".format(
                    master_ok, ctrl, enable, joint_states_live, robot_status or "n/a", can0
                )
            ),
        }

    def _wait_enable_srv(self, seconds=40):
        from .cancel import raise_if_cancelled, sleep as cancel_sleep

        deadline = time.time() + seconds
        while time.time() < deadline:
            raise_if_cancelled()
            if _service_exists(self.enable_srv, timeout=3):
                return True
            cancel_sleep(1.0)
        return False

    def _rebind_robot(self):
        if self.robot is None:
            return
        if hasattr(self.robot, "rebind"):
            self.robot.rebind()

    def restart_backend(self, with_detection=True):
        """软重启：不杀 roscore / 相机，只拉控制节点和检测。"""
        steps = []
        st = self.status()
        if not st.get("master"):
            return {
                "ok": False,
                "error": "roscore 不在，软重启不够。请调用 restart_robot_stack(full=true)，然后退出 chat 再进。",
                "status": st,
                "need_restart_chat": True,
            }

        for pat in (
            "piper_separated_ctrl",
            "detector_mdepth",
            "hand_detector",
            "cls_grasp.py",
            "start_detection.launch",
            "planner_flow",
        ):
            steps.append(_pkill(pat))
        from .cancel import raise_if_cancelled, sleep as cancel_sleep

        raise_if_cancelled()
        cancel_sleep(2.0)

        _bash_sourced(
            "stdbuf -oL -eL roslaunch single_arm piper_separated_ctrl.launch",
            os.path.expanduser("~/.ros/arm_agent_ctrl.log"),
        )
        steps.append("launched piper_separated_ctrl.launch")
        if not self._wait_enable_srv(40):
            return {
                "ok": False,
                "error": "restarted ctrl but {} still missing, see ~/.ros/arm_agent_ctrl.log".format(
                    self.enable_srv
                ),
                "steps": steps,
                "status": self.status(),
            }

        if with_detection:
            _bash_sourced(
                "stdbuf -oL -eL roslaunch graspflow start_detection.launch",
                os.path.expanduser("~/.ros/arm_agent_detection.log"),
            )
            steps.append("launched start_detection.launch")
            from .cancel import raise_if_cancelled, sleep as cancel_sleep

            raise_if_cancelled()
            cancel_sleep(3.0)

        self._rebind_robot()
        enable_result = None
        if self.robot is not None and hasattr(self.robot, "enable_arm"):
            enable_result = self.robot.enable_arm(True)
            steps.append("enable_arm: {}".format(enable_result))

        st2 = self.status()
        ok = bool(st2.get("ok"))
        if enable_result is not None:
            ok = ok and bool(enable_result.get("ok"))
        return {
            "ok": ok,
            "message": "arm backend restarted (roscore kept)",
            "steps": steps,
            "enable": enable_result,
            "status": st2,
            "need_restart_chat": False,
        }

    def restart_full(self):
        """kill_robot_all + start_arm_dev。会杀掉 roscore，当前 chat 的 rospy 会失效。"""
        steps = []
        try:
            r = _run(["bash", self.kill_script], timeout=30)
            steps.append(r.stdout[-800:] if r.stdout else "killed")
        except Exception as e:
            steps.append("kill failed: {}".format(e))
        time.sleep(2.0)
        env = _env()
        env["SKIP_PLANNER"] = "1"
        log = open(os.path.expanduser("~/.ros/arm_ik.log"), "ab")
        subprocess.Popen(
            ["bash", self.start_script],
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )
        steps.append("started {}".format(self.start_script))
        return {
            "ok": True,
            "message": (
                "full stack restart launched (SKIP_PLANNER=1). "
                "roscore 已重建，当前 Agent 的 ROS 连接会失效，请 Ctrl+C 退出后重新 python3 -m arm_agent chat"
            ),
            "steps": steps,
            "need_restart_chat": True,
        }
