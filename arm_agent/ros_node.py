#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ROS 节点懒初始化，并把 graspflow 源码加入 PYTHONPATH。"""
import sys
import os

_ros_ready = False
_paths_ready = False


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
    import rospy

    if not rospy.get_node_uri():
        rospy.init_node(node_name, anonymous=anonymous)
    _ros_ready = True
    return True


def is_ros_ready():
    return _ros_ready
