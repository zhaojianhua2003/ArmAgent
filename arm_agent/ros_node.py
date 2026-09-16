#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ROS 节点懒初始化，并把 graspflow 源码加入 PYTHONPATH。"""
import socket
import subprocess
import sys
import os

_ros_ready = False
_paths_ready = False
_WIFI_IFACES = ("wlp5s0", "wlan0", "wlp3s0", "wlp2s0", "wifi0")


def _looks_ipv4(value):
    parts = (value or "").split(".")
    if len(parts) != 4:
        return False
    try:
        return all(0 <= int(p) <= 255 for p in parts)
    except ValueError:
        return False


def _iface_ipv4(iface):
    try:
        out = subprocess.check_output(
            ["ip", "-4", "-o", "addr", "show", "dev", iface],
            stderr=subprocess.DEVNULL,
            text=True,
        )
    except Exception:
        return ""
    for token in out.split():
        if "/" in token and _looks_ipv4(token.split("/", 1)[0]):
            ip = token.split("/", 1)[0]
            if ip != "127.0.0.1":
                return ip
    return ""


def _default_route_ipv4():
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.connect(("8.8.8.8", 80))
        ip = sock.getsockname()[0]
        sock.close()
        if _looks_ipv4(ip) and ip != "127.0.0.1":
            return ip
    except Exception:
        pass
    return ""


def detect_ros_ip():
    for iface in _WIFI_IFACES:
        ip = _iface_ipv4(iface)
        if ip:
            return ip
    return _default_route_ipv4() or "127.0.0.1"


def _master_host(uri):
    uri = (uri or "").strip()
    if not uri.startswith("http://") and not uri.startswith("https://"):
        return ""
    rest = uri.split("://", 1)[1]
    return rest.split("/", 1)[0].split(":")[0]


def ros_network_broken():
    ros_ip = (os.environ.get("ROS_IP") or "").strip()
    host = (os.environ.get("ROS_HOSTNAME") or "").strip()
    master = (os.environ.get("ROS_MASTER_URI") or "").strip()
    if not _looks_ipv4(ros_ip) or not host:
        return True
    return not _master_host(master)


def ensure_ros_network():
    """在 import rospy 之前补齐 ROS_IP / ROS_HOSTNAME / ROS_MASTER_URI。

    `export ROS_IP=x ROS_HOSTNAME=$ROS_IP` 同一行时 $ROS_IP 仍是空的，
    会得到 ROS_HOSTNAME=\"\" 和 ROS_MASTER_URI=http://:11311。
    bash start_arm_dev.sh 也不会把这三项写回当前 shell。
    """
    if not ros_network_broken():
        return os.environ.get("ROS_IP", "")
    ip = (os.environ.get("ROS_IP") or "").strip()
    if not _looks_ipv4(ip):
        ip = detect_ros_ip()
    os.environ["ROS_IP"] = ip
    os.environ["ROS_HOSTNAME"] = ip
    os.environ["ROS_MASTER_URI"] = "http://{}:11311".format(ip)
    print("[ros] set ROS_IP={} ROS_HOSTNAME={} ROS_MASTER_URI={}".format(
        ip, ip, os.environ["ROS_MASTER_URI"]
    ))
    return ip


def ensure_graspflow_path(graspflow_src: str):
    global _paths_ready
    if _paths_ready:
        return
    if graspflow_src and graspflow_src not in sys.path:
        sys.path.insert(0, graspflow_src)
    _paths_ready = True


def init_ros(node_name: str = "arm_agent", anonymous: bool = True):
    """初始化 rospy 节点。必须用 conda py38，且已 source robot_ws/devel/setup.bash。"""
    global _ros_ready
    if _ros_ready:
        return
    ensure_ros_network()
    import rospy

    if not rospy.get_node_uri():
        # 默认 rospy 会接管 SIGINT，Ctrl+C 只关节点、不抛 KeyboardInterrupt，
        # Agent 工具循环就会继续跑。交给 cancel.py 处理。
        rospy.init_node(node_name, anonymous=anonymous, disable_signals=True)
    from .cancel import install
    install()
    _ros_ready = True
    return True


def is_ros_ready():
    return _ros_ready
