#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
from dataclasses import dataclass, field
from typing import Dict, List

import yaml

_DEFAULT_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config.yaml")


@dataclass
class ArmConfig:
    robot_ws: str
    graspflow_src: str
    urdf: str
    ros: dict = field(default_factory=dict)
    named_poses: Dict[str, List[float]] = field(default_factory=dict)
    gripper: dict = field(default_factory=dict)
    motion: dict = field(default_factory=dict)
    workspace: dict = field(default_factory=dict)
    llm: dict = field(default_factory=dict)
    vision_llm: dict = field(default_factory=dict)
    stack: dict = field(default_factory=dict)
    search: dict = field(default_factory=dict)
    handover: dict = field(default_factory=dict)
    loop: dict = field(default_factory=dict)
    grasp_retry: dict = field(default_factory=dict)
    recording: dict = field(default_factory=dict)

    @property
    def home(self):
        return list(self.named_poses.get("home", [0.0] * 6))

    def use_vlm(self) -> bool:
        """Qwen-VL 场景检测。默认 False，走 detector_mdepth YOLO。"""
        return bool((self.vision_llm or {}).get("enabled", False))


def load_config(path: str = None) -> ArmConfig:
    path = path or os.environ.get("ARM_AGENT_CONFIG", _DEFAULT_PATH)
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return ArmConfig(
        robot_ws=raw.get("robot_ws", "/home/ap/robot_ws"),
        graspflow_src=raw.get("graspflow_src", "/home/ap/robot_ws/src/graspflow/src"),
        urdf=raw.get("urdf", ""),
        ros=raw.get("ros", {}),
        named_poses=raw.get("named_poses", {}),
        gripper=raw.get("gripper", {}),
        motion=raw.get("motion", {}),
        workspace=raw.get("workspace", {}),
        llm=raw.get("llm", {}),
        vision_llm=raw.get("vision_llm", {}),
        stack=raw.get("stack", {}),
        search=raw.get("search", {}),
        handover=raw.get("handover", {}),
        loop=raw.get("loop", {}),
        grasp_retry=raw.get("grasp_retry", {}),
        recording=raw.get("recording", {}),
    )
