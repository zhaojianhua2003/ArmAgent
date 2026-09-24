#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""组装 Robot / Kinematics / Perception / Skills。"""
from .config import load_config, ArmConfig
from .skills import Skills


class ArmRuntime:
    def __init__(self, cfg: ArmConfig, mock: bool = False):
        self.cfg = cfg
        self.mock = mock
        if mock:
            from .mock_robot import MockRobot, MockKinematics, MockPerception, MockStack

            self.robot = MockRobot(cfg)
            self.kinematics = MockKinematics(cfg)
            self.perception = MockPerception(cfg)
            self.stack = MockStack()
        else:
            from .robot import Robot
            from .kinematics import Kinematics
            from .perception import Perception

            self.robot = Robot(cfg)
            self.kinematics = Kinematics(cfg)
            self.perception = Perception(cfg)
        self.skills = Skills(self.robot, self.kinematics, self.perception, cfg)
        if not mock:
            from .stack import StackManager
            from .episode_recorder import EpisodeRecorderBridge

            self.stack = StackManager(cfg, robot=self.robot)
            self.recorder = EpisodeRecorderBridge(self.robot, self.kinematics, cfg)
        else:
            self.recorder = None


def create_runtime(config_path=None, mock=False) -> ArmRuntime:
    cfg = load_config(config_path)
    return ArmRuntime(cfg, mock=mock)
