#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LLM 工具目录：OpenAI / DeepSeek function-calling 格式。

每条工具对应 robot_ws 里已经跑通的能力：
  - single_arm/piper_separated_ctrl_node  使能、急停、复位、关节/夹爪底层
  - graspflow/robot_controller.py         插值关节运动、夹爪
  - graspflow/arm_sovler.py               IK / FK
  - graspflow/planner_flow.py             观察位、接近、抓取策略
  - graspflow/detector_mdepth.py          瓶子检测 /all_detected_objects
"""
import json
from typing import Any, Dict, List

# ---------------------------------------------------------------------------
# OpenAI-compatible tool schemas（description 给 LLM 看）
# ---------------------------------------------------------------------------

TOOL_SPECS: List[dict] = [
    {
        "type": "function",
        "function": {
            "name": "get_robot_state",
            "description": "读取机械臂当前 6 关节角度（弧度）和夹爪开合（米，0=闭合，约 0.07=全开）。holding_bottle=true 才表示本次已经抓住瓶子；夹爪半开且 grasped_this_session=false 时视为空手，用户要瓶子必须 grasp_and_handover。成功时 connected=true。若 ok=false/connected=false，不要把缺省全零当成 home。",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_end_pose",
            "description": "用正解(FK)计算当前末端在 robot_base_link 下的位置 xyz（米）和 RPY（弧度）。",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_named_poses",
            "description": "列出已标定的命名姿态：home 回零、watch 观察瓶子、watch_hand 观察人手。",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "enable_arm",
            "description": "使能 Piper 机械臂电机。运动前若关节不动/超时，先调用本工具。对应 rosservice /robot/enable_srv。",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "disable_arm",
            "description": "失能机械臂电机，停止力矩输出。",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "emergency_stop",
            "description": "紧急停止当前运动。出现碰撞、人靠近危险区或指令错误时立刻调用。",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "reset_arm",
            "description": "复位机械臂控制器（解除 stop 后的恢复）。急停之后如需继续运动，先 reset 再 enable。",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "move_to_named_pose",
            "description": "运动到命名姿态。name 取 home / watch / watch_hand / watch_alt_left / watch_alt_right。抓瓶子前先 watch，递东西前用 watch_hand。",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "enum": ["home", "watch", "watch_hand", "watch_alt_left", "watch_alt_right"],
                        "description": "姿态名",
                    },
                    "max_velocity": {
                        "type": "number",
                        "description": "最大关节速度 rad/s，默认 0.5",
                    },
                },
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "move_joints",
            "description": "按 6 关节角度运动（弧度，关节 1-6）。不要一次给过大增量；不确定可达时先 solve_ik。",
            "parameters": {
                "type": "object",
                "properties": {
                    "joints": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 6,
                        "maxItems": 6,
                        "description": "[j1, j2, j3, j4, j5, j6] 弧度",
                    },
                    "max_velocity": {"type": "number", "description": "最大关节速度 rad/s，默认 0.5"},
                },
                "required": ["joints"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "solve_ik",
            "description": "只求解 IK，不运动。输入 robot_base_link 下 xyz（米）。默认使用抓取姿态（末端朝向目标径向）。返回 reachable 和 joints。",
            "parameters": {
                "type": "object",
                "properties": {
                    "x": {"type": "number", "description": "米"},
                    "y": {"type": "number", "description": "米"},
                    "z": {"type": "number", "description": "米"},
                    "roll": {"type": "number", "description": "可选，末端 roll 弧度；不填则用抓取姿态"},
                    "pitch": {"type": "number", "description": "可选 pitch"},
                    "yaw": {"type": "number", "description": "可选 yaw"},
                },
                "required": ["x", "y", "z"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "move_cartesian",
            "description": "笛卡尔点到点：IK + 关节插值运动到 robot_base_link 下的 xyz。默认抓取姿态。工作空间大致 xy 0.15~0.70m、z 0.03~0.45m。",
            "parameters": {
                "type": "object",
                "properties": {
                    "x": {"type": "number"},
                    "y": {"type": "number"},
                    "z": {"type": "number"},
                    "roll": {"type": "number"},
                    "pitch": {"type": "number"},
                    "yaw": {"type": "number"},
                    "max_velocity": {"type": "number"},
                },
                "required": ["x", "y", "z"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "open_gripper",
            "description": "打开夹爪到约 0.069m。抓取前、放东西后调用。",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "close_gripper",
            "description": "关闭夹爪。抓住物体后夹爪不会到 0，一般停在 0.015 以上；若接近 0 说明没抓住。",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_gripper",
            "description": "设置夹爪开度，单位米，范围 0~0.07。",
            "parameters": {
                "type": "object",
                "properties": {
                    "position": {"type": "number", "description": "开度，米，0 闭合 ~ 0.07 全开"},
                },
                "required": ["position"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "detect_bottles",
            "description": "读取最近一次瓶子检测结果（需 detector_mdepth 在运行）。返回 robot_base_link 下 xyz 和置信度。当前视野看不到时不要盲抓，调用 search_bottle 左右扫视。",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "detect_hands",
            "description": "读取人手 3D 位置。仅在本次已经抓住瓶子之后查询。用户说把瓶子给我时不要先调这个，应直接 grasp_and_handover。",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "approach_object",
            "description": "打开夹爪并运动到目标前方（默认径向后退 0.12m，z 限制在 0.06~0.12）。抓取前的安全接近。",
            "parameters": {
                "type": "object",
                "properties": {
                    "x": {"type": "number"},
                    "y": {"type": "number"},
                    "z": {"type": "number"},
                    "distance": {"type": "number", "description": "径向后退距离，米，默认 0.12"},
                },
                "required": ["x", "y", "z"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grasp_object_at",
            "description": "对给定 xyz 执行完整抓取：接近 -> 前探到约 2cm -> 闭合夹爪 -> 根据夹爪开度判断是否抓住。",
            "parameters": {
                "type": "object",
                "properties": {
                    "x": {"type": "number"},
                    "y": {"type": "number"},
                    "z": {"type": "number"},
                },
                "required": ["x", "y", "z"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_bottle",
            "description": "当前视野找不到瓶子时，依次运动到 watch（中）、watch_alt_left（左）、watch_alt_right（右）观察位并检测。找到则返回瓶子 xyz 和所在姿态；三处都没有则 ok=false。detect_bottles 失败或抓取前看不到目标时用这个，不要盲抓。",
            "parameters": {
                "type": "object",
                "properties": {
                    "max_velocity": {
                        "type": "number",
                        "description": "扫视时最大关节速度 rad/s，默认 0.5",
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grasp_detected_bottle",
            "description": "检测视野中置信度最高的瓶子并抓取。默认会先 search_bottle：watch → 左观察位 → 右观察位，找到后再抓。需要检测节点在运行。抓完要递到手用 grasp_and_handover。",
            "parameters": {
                "type": "object",
                "properties": {
                    "search": {
                        "type": "boolean",
                        "description": "当前视野看不到时是否左右扫视，默认 true",
                    },
                    "max_velocity": {
                        "type": "number",
                        "description": "最大关节速度 rad/s，默认 0.5",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "deliver_to_hand",
            "description": "把当前夹着的瓶子放到给定人手 xyz。仅当本次会话已经成功抓过瓶子时可用；否则应改用 grasp_and_handover。",
            "parameters": {
                "type": "object",
                "properties": {
                    "x": {"type": "number", "description": "人手 x，米"},
                    "y": {"type": "number", "description": "人手 y，米"},
                    "z": {"type": "number", "description": "人手 z，米"},
                    "max_velocity": {"type": "number"},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "handover_to_hand",
            "description": "把当前夹着的瓶子递到人手。仅当本次已经成功抓过瓶子时可用。未给坐标则检测一次人手；看不到会先到 watch_hand 等待。用户要瓶子但还没抓时用 grasp_and_handover。",
            "parameters": {
                "type": "object",
                "properties": {
                    "x": {"type": "number", "description": "可选，已知人手 x"},
                    "y": {"type": "number", "description": "可选，已知人手 y"},
                    "z": {"type": "number", "description": "可选，已知人手 z"},
                    "wait": {
                        "type": "boolean",
                        "description": "看不到手时是否去 watch_hand 等待，默认 true",
                    },
                    "max_velocity": {"type": "number"},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grasp_and_handover",
            "description": "完整递送：先搜索并抓住瓶子，再放到手上。用户说把瓶子给人/递到手时用这个。",
            "parameters": {
                "type": "object",
                "properties": {
                    "search": {
                        "type": "boolean",
                        "description": "抓取前是否左右扫视找瓶子，默认 true",
                    },
                    "max_velocity": {"type": "number"},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "trigger_grasp_flow",
            "description": "触发已在运行的 GraspFlow 状态机：先 activation=true，再 start_grasp。仅当 planner_flow.py 已启动时使用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "activate": {
                        "type": "boolean",
                        "description": "是否先发 activation，默认 true",
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_stack_status",
            "description": "检查底层是否活着：roscore、piper_separated_ctrl、/robot/enable_srv、相机、检测、关节反馈是否实时、CAN 是否断开。connected=false 或 joint_states_live=false 时不要报告零位。enable_srv 超时或关节不动时先调这个。",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "restart_arm_backend",
            "description": "软重启机械臂控制节点和检测（不杀 roscore/相机）。enable_srv 超时、关节指令发出但角度不变时用这个，然后 enable_arm。不要反复空打 enable。",
            "parameters": {
                "type": "object",
                "properties": {
                    "with_detection": {
                        "type": "boolean",
                        "description": "是否同时重启瓶子/人手检测，默认 true",
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "restart_robot_stack",
            "description": "全量重启：kill_robot_all.sh + start_arm_dev.sh。会杀掉 roscore，当前 chat 必须退出重进。仅当软重启失败或 master 已死时使用。",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
]


def openai_tools() -> List[dict]:
    return TOOL_SPECS


def tool_names() -> List[str]:
    return [t["function"]["name"] for t in TOOL_SPECS]


class ToolDispatcher:
    def __init__(self, runtime):
        self.rt = runtime

    def call(self, name: str, arguments: Any) -> dict:
        if isinstance(arguments, str):
            arguments = json.loads(arguments or "{}")
        arguments = arguments or {}
        handler = getattr(self, name, None)
        if handler is None:
            return {"ok": False, "error": "unknown tool: {}".format(name)}
        try:
            return handler(**arguments)
        except TypeError as e:
            return {"ok": False, "error": "bad arguments for {}: {}".format(name, e)}
        except Exception as e:
            return {"ok": False, "error": str(e)}

    def get_robot_state(self):
        state = self.rt.robot.get_state()
        if isinstance(state, dict):
            state.update(self.rt.skills.holding_status(state))
        return state

    def get_end_pose(self):
        state = self.rt.robot.get_state()
        if not state.get("ok"):
            return state
        return self.rt.kinematics.solve_fk(state["joints"])

    def list_named_poses(self):
        poses = {k: [float(x) for x in v] for k, v in self.rt.cfg.named_poses.items()}
        return {"ok": True, "poses": poses}

    def enable_arm(self):
        return self.rt.robot.enable_arm(True)

    def disable_arm(self):
        return self.rt.robot.disable_arm()

    def emergency_stop(self):
        return self.rt.robot.emergency_stop()

    def reset_arm(self):
        return self.rt.robot.reset_arm()

    def move_to_named_pose(self, name: str, max_velocity: float = None):
        return self.rt.robot.move_to_named_pose(name, max_velocity=max_velocity)

    def move_joints(self, joints, max_velocity: float = None):
        return self.rt.robot.move_joints(joints, max_velocity=max_velocity)

    def solve_ik(self, x, y, z, roll=None, pitch=None, yaw=None):
        from .kinematics import rpy_to_rotation

        state = self.rt.robot.get_state()
        initial = state.get("joints") if state.get("ok") else None
        ori = None
        use_grasp = True
        if roll is not None and pitch is not None and yaw is not None:
            ori = rpy_to_rotation(roll, pitch, yaw)
            use_grasp = False
        return self.rt.kinematics.solve_ik(
            x, y, z, orientation=ori, initial_joints=initial, use_grasp_orientation=use_grasp
        )

    def move_cartesian(self, x, y, z, roll=None, pitch=None, yaw=None, max_velocity=None):
        ik = self.solve_ik(x, y, z, roll=roll, pitch=pitch, yaw=yaw)
        if not ik.get("reachable"):
            return {"ok": False, "error": "IK unreachable", "ik": ik}
        moved = self.rt.robot.move_joints(ik["joints"], max_velocity=max_velocity)
        moved["ik"] = ik
        return moved

    def open_gripper(self):
        return self.rt.robot.open_gripper()

    def close_gripper(self):
        return self.rt.robot.close_gripper()

    def set_gripper(self, position: float):
        return self.rt.robot.set_gripper(position)

    def detect_bottles(self):
        return self.rt.perception.detect_bottles()

    def detect_hands(self):
        return self.rt.perception.detect_hands()

    def approach_object(self, x, y, z, distance=None):
        return self.rt.skills.approach_object(x, y, z, distance=distance)

    def grasp_object_at(self, x, y, z):
        return self.rt.skills.grasp_object_at(x, y, z)

    def search_bottle(self, max_velocity: float = None):
        return self.rt.skills.search_bottle(max_velocity=max_velocity)

    def grasp_detected_bottle(self, max_velocity: float = None, search: bool = True):
        return self.rt.skills.grasp_detected_bottle(max_velocity=max_velocity, search=search)

    def deliver_to_hand(self, x=None, y=None, z=None, max_velocity: float = None):
        return self.rt.skills.deliver_to_hand(x, y, z, max_velocity=max_velocity)

    def handover_to_hand(self, x=None, y=None, z=None, wait: bool = True, max_velocity: float = None):
        return self.rt.skills.handover_to_hand(x=x, y=y, z=z, wait=wait, max_velocity=max_velocity)

    def grasp_and_handover(self, max_velocity: float = None, search: bool = True):
        return self.rt.skills.grasp_and_handover(max_velocity=max_velocity, search=search)

    def trigger_grasp_flow(self, activate: bool = True):
        results = []
        if activate:
            results.append(self.rt.robot.trigger_activation(True))
        results.append(self.rt.robot.trigger_start_grasp())
        return {"ok": all(r.get("ok") for r in results), "steps": results}

    def get_stack_status(self):
        return self.rt.stack.status()

    def restart_arm_backend(self, with_detection: bool = True):
        return self.rt.stack.restart_backend(with_detection=with_detection)

    def restart_robot_stack(self):
        return self.rt.stack.restart_full()
