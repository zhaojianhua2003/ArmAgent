#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""机械臂硬件层：使能 / 急停 / 关节 / 夹爪。底层走 graspflow.RobotController 与 ROS service。"""
import threading
import time
from typing import List, Optional, Sequence

from .config import ArmConfig
from .ros_node import ensure_graspflow_path, init_ros


def _ok(message="", **extra):
    out = {"ok": True, "message": message}
    out.update(extra)
    return out


def _fail(error, **extra):
    out = {"ok": False, "error": error}
    out.update(extra)
    return out


class Robot:
    def __init__(self, cfg: ArmConfig):
        self.cfg = cfg
        ros = cfg.ros
        self._enable_srv_name = ros.get("enable_srv", "/robot/enable_srv")
        self._stop_srv_name = ros.get("stop_srv", "/robot/stop_srv")
        self._reset_srv_name = ros.get("reset_srv", "/robot/reset_srv")
        self._timeout = float(ros.get("service_timeout", 5.0))
        self._controller = None
        self._enable_proxy = None
        self._stop_proxy = None
        self._reset_proxy = None
        self._start_grasp_pub = None
        self._activation_pub = None
        self._js_sub = None
        self._status_sub = None
        self._fb_lock = threading.Lock()
        self._last_js = None
        self._last_js_wall = 0.0
        self._robot_status = ""
        self._js_topic = ros.get("joint_states_topic", "/robot/joint_states")
        self._status_topic = ros.get("status_topic", "/robot/status")
        self._stale_s = float(ros.get("joint_states_stale_s", 1.0))
        self._gripper_cmd = None

        ensure_graspflow_path(cfg.graspflow_src)
        init_ros(ros.get("node_name", "arm_agent"))

        from robot_controller import RobotController

        self._controller = RobotController()
        self._init_services()
        self._init_pubs()
        self._init_feedback()

    def rebind(self):
        """底层节点重启后重新绑定 service / publisher。"""
        self._init_services()
        self._init_pubs()

    def _init_services(self):
        import rospy
        from piper_msgs.srv import Enable
        from std_srvs.srv import Trigger

        self._enable_proxy = rospy.ServiceProxy(self._enable_srv_name, Enable)
        self._stop_proxy = rospy.ServiceProxy(self._stop_srv_name, Trigger)
        self._reset_proxy = rospy.ServiceProxy(self._reset_srv_name, Trigger)

    def _init_pubs(self):
        import rospy
        from std_msgs.msg import Bool

        self._start_grasp_pub = rospy.Publisher(
            self.cfg.ros.get("start_grasp_topic", "/start_grasp"), Bool, queue_size=1
        )
        self._activation_pub = rospy.Publisher(
            self.cfg.ros.get("activation_topic", "/activation"), Bool, queue_size=1
        )

    def _init_feedback(self):
        import rospy
        from sensor_msgs.msg import JointState
        from std_msgs.msg import String

        if self._js_sub is None:
            self._js_sub = rospy.Subscriber(
                self._js_topic, JointState, self._on_joint_states, queue_size=1
            )
        if self._status_sub is None:
            self._status_sub = rospy.Subscriber(
                self._status_topic, String, self._on_robot_status, queue_size=1
            )

    def _on_joint_states(self, msg):
        with self._fb_lock:
            self._last_js = msg
            self._last_js_wall = time.time()

    def _on_robot_status(self, msg):
        with self._fb_lock:
            self._robot_status = (msg.data or "").strip()

    def _publisher_count(self):
        try:
            return int(self._js_sub.get_num_connections()) if self._js_sub else 0
        except Exception:
            return -1

    def _snapshot_feedback(self):
        with self._fb_lock:
            age = (time.time() - self._last_js_wall) if self._last_js_wall else None
            return self._last_js, age, self._robot_status or ""

    @staticmethod
    def _parse_can_fps(status):
        if not status or "can_fps=" not in status:
            return None
        try:
            return float(status.split("can_fps=", 1)[1].split()[0])
        except Exception:
            return None

    def _status_means_disconnected(self, status):
        s = (status or "").strip()
        if not s:
            return False
        if s.startswith("disconnected"):
            return True
        fps = self._parse_can_fps(s)
        if fps is not None and fps < 1.0:
            return True
        return False

    def _wait_service(self, proxy, name):
        import rospy
        from .cancel import raise_if_cancelled

        deadline = time.time() + self._timeout
        while True:
            raise_if_cancelled()
            remaining = deadline - time.time()
            if remaining <= 0:
                return False, "service timeout: {}".format(name)
            try:
                rospy.wait_for_service(name, timeout=min(0.4, remaining))
                return True, ""
            except rospy.ROSInterruptException:
                raise
            except rospy.ROSException:
                continue

    def enable_arm(self, enable=True):
        ok, err = self._wait_service(self._enable_proxy, self._enable_srv_name)
        if not ok:
            return _fail(err)
        try:
            resp = self._enable_proxy(enable_request=bool(enable))
            enabled = bool(getattr(resp, "enable_response", getattr(resp, "enable_flag", False)))
            if enable and not enabled:
                return _fail(
                    "motors did not enable (no CAN feedback or arm unpowered)",
                    enabled=False,
                )
            return _ok(
                "arm enabled" if enable else "arm disabled",
                enabled=enabled,
            )
        except Exception as e:
            return _fail(str(e))

    def disable_arm(self):
        return self.enable_arm(False)

    def emergency_stop(self):
        ok, err = self._wait_service(self._stop_proxy, self._stop_srv_name)
        if not ok:
            return _fail(err)
        try:
            resp = self._stop_proxy()
            return _ok(getattr(resp, "message", "stopped"), success=bool(resp.success))
        except Exception as e:
            return _fail(str(e))

    def reset_arm(self):
        ok, err = self._wait_service(self._reset_proxy, self._reset_srv_name)
        if not ok:
            return _fail(err)
        try:
            resp = self._reset_proxy()
            return _ok(getattr(resp, "message", "reset"), success=bool(resp.success))
        except Exception as e:
            return _fail(str(e))

    def get_state(self):
        """只返回实时关节反馈。无消息时禁止把 RobotController 的默认全零当成零位。"""
        import rospy

        deadline = time.time() + max(1.2, self._stale_s + 0.2)
        started = time.time()
        msg = age = None
        status = ""
        from .cancel import raise_if_cancelled

        while time.time() < deadline and not rospy.is_shutdown():
            raise_if_cancelled()
            msg, age, status = self._snapshot_feedback()
            if self._status_means_disconnected(status):
                break
            if msg is not None and age is not None and age <= self._stale_s:
                break
            # 没有 publisher 时不必空等满超时
            if self._publisher_count() == 0 and (time.time() - started) > 0.3:
                break
            rospy.sleep(0.05)
        msg, age, status = self._snapshot_feedback()
        pubs = self._publisher_count()

        if self._status_means_disconnected(status):
            fps = self._parse_can_fps(status)
            return _fail(
                "机械臂未连接（CAN 无反馈 fps={}）。关节全零是默认值，不是真机零位。"
                "请检查电源、急停、CAN 线后 restart_arm_backend。".format(
                    fps if fps is not None else status
                ),
                connected=False,
                robot_status=status,
                joint_states_age_s=age,
                publishers=pubs,
                can_fps=fps,
            )
        if msg is None or age is None or age > self._stale_s:
            return _fail(
                "无实时关节反馈（{} 超时 {:.1f}s，publishers={}）。"
                "机械臂未连接或 piper_separated_ctrl 未发布。"
                "不要把默认全零当成 home。".format(self._js_topic, self._stale_s, pubs),
                connected=False,
                robot_status=status or None,
                joint_states_age_s=age,
                publishers=pubs,
            )

        joints = [float(v) for v in list(msg.position[:6])]
        gripper = float(msg.position[6]) if len(msg.position) >= 7 else 0.0
        gripper_effort = 0.0
        if msg.effort and len(msg.effort) >= 7:
            gripper_effort = float(msg.effort[6])
        return _ok(
            "current state",
            joints=joints,
            gripper=gripper,
            gripper_effort=round(gripper_effort, 4),
            gripper_cmd=self._gripper_cmd,
            connected=True,
            robot_status=status or "unknown",
            joint_states_age_s=round(age, 3),
        )

    def move_joints(
        self,
        joints: Sequence[float],
        max_velocity: Optional[float] = None,
        wait: bool = True,
        timeout: float = 30.0,
        stop_func=None,
    ):
        if len(joints) < 6:
            return _fail("joints must have 6 values [j1..j6] in radians")
        state = self.get_state()
        if not state.get("ok") or not state.get("connected", False):
            return _fail(
                state.get("error") or "cannot move without live joint feedback",
                connected=False,
                robot_status=state.get("robot_status"),
            )
        vel = max_velocity
        if vel is None:
            vel = float(self.cfg.motion.get("default_joint_velocity", 0.5))
        from .cancel import requested

        def combined_stop():
            if requested():
                return True
            if stop_func is not None:
                try:
                    return bool(stop_func())
                except Exception:
                    return False
            return False

        result = self._controller.move_joints(
            list(joints)[:6], max_velocity=vel, wait=wait, timeout=timeout, stop_func=combined_stop
        )
        # RobotController: 1 success, 0 fail, 2 stopped (stop_func 打断，用于跟踪重规划)
        if result in (True, 1):
            return _ok("joint motion completed", joints=[float(v) for v in joints[:6]])
        if result == 2:
            if requested():
                return _fail(
                    "cancelled by Ctrl+C",
                    interrupted=True,
                    cancelled=True,
                    joints=[float(v) for v in joints[:6]],
                )
            return _ok(
                "motion interrupted for retarget",
                interrupted=True,
                joints=[float(v) for v in joints[:6]],
            )
        return _fail("joint motion failed or timeout")

    def move_to_named_pose(self, name: str, max_velocity: Optional[float] = None, wait: bool = True):
        poses = self.cfg.named_poses
        if name not in poses:
            return _fail("unknown pose '{}', available: {}".format(name, list(poses.keys())))
        return self.move_joints(poses[name], max_velocity=max_velocity, wait=wait)

    def open_gripper(self, wait: bool = True):
        self._gripper_cmd = float(self.cfg.gripper.get("open", 0.069))
        ok = self._controller.open_gripper(wait=wait)
        return _ok("gripper opened") if ok else _fail("open gripper failed")

    def close_gripper(self, wait: bool = False):
        self._gripper_cmd = float(self.cfg.gripper.get("close", 0.0))
        ok = self._controller.close_gripper(wait=wait)
        return _ok("gripper closing") if ok else _fail("close gripper failed")

    def set_gripper(self, position: float, wait: bool = True):
        vmax = float(self.cfg.gripper.get("max", 0.07))
        position = max(0.0, min(float(position), vmax))
        self._gripper_cmd = position
        ok = self._controller.move_gripper_interpolated(position, wait=wait)
        return _ok("gripper set", gripper=position) if ok else _fail("set gripper failed", gripper=position)

    def trigger_activation(self, active: bool = True):
        from std_msgs.msg import Bool

        self._activation_pub.publish(Bool(data=bool(active)))
        return _ok("activation={}".format(active), active=bool(active))

    def trigger_start_grasp(self):
        from std_msgs.msg import Bool

        self._start_grasp_pub.publish(Bool(data=True))
        return _ok("start_grasp published")
