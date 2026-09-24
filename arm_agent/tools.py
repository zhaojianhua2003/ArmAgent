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
            "description": "读取机械臂状态。holding_bottle 以末端到瓶子 3D 距离为准：>=0.20m 在桌上没夹着，<=0.12m 才是夹着。仅夹爪开度卡住（open_stalled）不算夹着。用户说没夹着时以用户为准。",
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
            "description": "只求解 IK，不运动。抓取请用 grasp_object，不要用本工具拼姿态。mode=topdown 顶抓，side 侧抓；也可给 rpy。只给 roll/pitch 不给 yaw 时不会再偷偷改成侧抓。",
            "parameters": {
                "type": "object",
                "properties": {
                    "x": {"type": "number", "description": "米"},
                    "y": {"type": "number", "description": "米"},
                    "z": {"type": "number", "description": "米"},
                    "mode": {
                        "type": "string",
                        "description": "topdown 或 side。躺瓶/矮罐用 topdown。",
                    },
                    "roll": {"type": "number", "description": "可选末端 roll 弧度"},
                    "pitch": {"type": "number", "description": "可选 pitch"},
                    "yaw": {"type": "number", "description": "可选 yaw，缺省当 0"},
                },
                "required": ["x", "y", "z"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "move_cartesian",
            "description": "笛卡尔点到点，仅调试用。抓瓶子必须 grasp_object，禁止用本工具拼接近/下探。躺瓶/矮罐传 mode=topdown。",
            "parameters": {
                "type": "object",
                "properties": {
                    "x": {"type": "number"},
                    "y": {"type": "number"},
                    "z": {"type": "number"},
                    "mode": {
                        "type": "string",
                        "description": "topdown 或 side。不填时：roll≈π 且 pitch≈0 按顶抓；否则默认 side。抓瓶不要用本工具。",
                    },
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
            "description": "腕部 YOLO（detector_mdepth）检测瓶/杯 3D，话题 /all_detected_objects。返回 robot_base_link 下 xyz。抓瓶子前先调用；不要用 VLM。",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "detect_scene",
            "description": "检测桌上物体 3D。当前默认是 YOLO（与 detect_bottles 相同）。抓瓶子请用 detect_bottles，不要当 VLM 用。",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ask_vlm",
            "description": "对腕部画面提问，只问视觉事实。没抓住时 refresh=true 问物体在画面/相对夹爪的哪里。禁止问该 side 还是 topdown。抓哪里请用 propose_grasp_part，不要用本工具编造坐标。",
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string",
                        "description": "视觉问题，如：瓶子在画面哪？相对夹爪偏左还是偏右？还在不在视野里？",
                    },
                    "refresh": {
                        "type": "boolean",
                        "description": "true 则重新拍照；默认 false 沿用上一张图",
                    },
                },
                "required": ["question"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "propose_grasp_part",
            "description": "用户要抓东西时必须先调用。把当前夹爪开度告诉 VLM，由它判断夹哪里才能夹住，返回该部位 bbox_xyxy 和 robot_base_link 的 x,y,z。不要自己编坐标。再用这些 xyz 调用 grasp_object。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "要抓的物体，如「灰色毛绒小马」",
                    },
                    "object_id": {
                        "type": "integer",
                        "description": "可选，detect_scene 返回的整物 id",
                    },
                    "refresh": {
                        "type": "boolean",
                        "description": "true 重新拍照，默认 true",
                    },
                    "part_hint": {
                        "type": "string",
                        "description": "重试时保持同一部位，如 body/torso/handle",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_objects",
            "description": "当前视野找不到目标时，依次到 watch / 左 / 右观察位并用 YOLO 检测瓶子。抓瓶请优先 search_bottle。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "要找的物体描述，可空",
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
            "name": "plan_grasp",
            "description": "只规划不运动。用检测 3D + 你给的 mode 生成接近/抓取点。mode 由你根据 label 决定，不要问 VLM 该怎么抓。真抓取用 grasp_object。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "物体描述"},
                    "object_id": {"type": "integer", "description": "detect_scene 返回的 id"},
                    "mode": {
                        "type": "string",
                        "enum": ["side", "topdown"],
                        "description": "side 侧抓，topdown 顶抓。由你根据 label 填写，不要问 VLM。",
                    },
                    "x": {"type": "number", "description": "可选抓点 x，默认用检测值"},
                    "y": {"type": "number"},
                    "z": {"type": "number"},
                    "refresh": {
                        "type": "boolean",
                        "description": "是否重新拍照检测，默认 true",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grasp_object",
            "description": "执行抓取。当前 YOLO 模式：不传 xyz 时等同 grasp_detected_bottle；传入 x,y,z 则几何抓取。抓瓶子请优先 grasp_detected_bottle。禁止自己编坐标。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "物体描述，如「红色杯子」"},
                    "object_id": {"type": "integer", "description": "detect_scene 的物体 id"},
                    "mode": {
                        "type": "string",
                        "enum": ["side", "topdown"],
                        "description": "side=侧面横夹（直立瓶），topdown=从上往下（躺瓶/扁平）",
                    },
                    "x": {"type": "number", "description": "抓取部位 x，必须用来自 propose_grasp_part 的值"},
                    "y": {"type": "number", "description": "抓取部位 y"},
                    "z": {"type": "number", "description": "抓取部位 z"},
                    "search": {
                        "type": "boolean",
                        "description": "视野没有时是否扫视观察位，默认 true",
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
            "name": "detect_hands",
            "description": "读取人手 3D 位置。仅在本次已经抓住瓶子之后查询。用户说把瓶子给我时不要先调这个，应直接 grasp_and_handover。",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "approach_object",
            "description": "【已弃用】旧径向侧抓接近。抓物体请用 grasp_object，不要调用本工具。",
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
            "description": "在给定 robot_base_link xyz 上几何抓取（开爪、径向接近、合爪）。坐标必须来自 detect_bottles / search_bottle。",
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
            "description": "扫视观察位并用腕部 YOLO 找瓶/杯。当前视野看不到瓶子时调用。",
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
            "description": "用腕部 YOLO 找瓶并几何抓取（search_bottle + grasp_object_at）。用户说抓瓶子时优先调用这个。不要走 VLM。",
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
            "description": "完整递送：先搜索并抓住物体（默认瓶类），再放到手上。用户说把东西/瓶子给人时用这个。任意物体可先 grasp_object 再 handover_to_hand。",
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
    {
        "type": "function",
        "function": {
            "name": "start_recording",
            "description": "开始固定帧率采集：只录两路 RGB（腕部 color.mp4 + 第三人称 color3.mp4）和关节/末端。录制进程未开会自动拉起。采集抓瓶子/演示前先调用；task 写进元数据。",
            "parameters": {
                "type": "object",
                "properties": {
                    "task": {
                        "type": "string",
                        "description": "自然语言任务描述，例如 pick the bottle and place it",
                    }
                },
                "required": ["task"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "save_recording",
            "description": "结束并保存当前采集。两路 RGB 会自动转成电脑可播的 H.264。成功后把 wrist_rgb / third_rgb 路径告诉用户。",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "discard_recording",
            "description": "丢弃当前未保存的采集 episode（失败重试、用户取消时）。",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
]


VLM_ONLY_TOOLS = {"ask_vlm", "propose_grasp_part"}


def openai_tools(use_vlm: bool = False) -> List[dict]:
    if use_vlm:
        return TOOL_SPECS
    return [t for t in TOOL_SPECS if t["function"]["name"] not in VLM_ONLY_TOOLS]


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
        from .cancel import Cancelled, raise_if_cancelled

        raise_if_cancelled()
        try:
            return handler(**arguments)
        except (Cancelled, KeyboardInterrupt):
            raise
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

    def solve_ik(self, x, y, z, roll=None, pitch=None, yaw=None, mode=None):
        from .kinematics import (
            rpy_to_rotation,
            get_topdown_orientation,
            get_grasp_orientation,
        )
        import math

        state = self.rt.robot.get_state()
        initial = state.get("joints") if state.get("ok") else None
        mode = (mode or "").lower().strip()
        if mode == "top":
            mode = "topdown"
        rpy_given = roll is not None or pitch is not None or yaw is not None
        if not mode and rpy_given:
            r = 0.0 if roll is None else float(roll)
            p = 0.0 if pitch is None else float(pitch)
            # 常见顶抓写法 roll≈±π、pitch≈0；缺 yaw 时旧逻辑会误用侧抓
            if abs(abs(r) - math.pi) < 0.45 and abs(p) < 0.45:
                mode = "topdown"
            else:
                mode = "custom"

        xyz = [float(x), float(y), float(z)]
        if mode == "topdown":
            ori = get_topdown_orientation(xyz)
            return self.rt.kinematics.solve_ik(
                x, y, z,
                orientation=ori,
                initial_joints=initial,
                use_grasp_orientation=False,
                mode="topdown",
            )
        if mode == "custom" or (rpy_given and mode not in ("side", "topdown")):
            ori = rpy_to_rotation(
                0.0 if roll is None else float(roll),
                0.0 if pitch is None else float(pitch),
                0.0 if yaw is None else float(yaw),
            )
            return self.rt.kinematics.solve_ik(
                x, y, z,
                orientation=ori,
                initial_joints=initial,
                use_grasp_orientation=False,
            )
        return self.rt.kinematics.solve_ik(
            x, y, z,
            initial_joints=initial,
            use_grasp_orientation=True,
            mode="side",
        )

    def move_cartesian(self, x, y, z, roll=None, pitch=None, yaw=None, max_velocity=None, mode=None):
        ik = self.solve_ik(x, y, z, roll=roll, pitch=pitch, yaw=yaw, mode=mode)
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

    def detect_scene(self):
        return self.rt.perception.detect_scene()

    def ask_vlm(self, question: str, refresh: bool = False):
        context = None
        try:
            state = self.rt.robot.get_state()
            est = self.rt.skills.estimate_holding(state)
            context = {
                "ee_xyz": est.get("ee_xyz"),
                "gripper": est.get("gripper"),
                "gripper_cmd": est.get("gripper_cmd"),
                "ee_to_bottle_m": est.get("ee_to_bottle_m"),
                "bottle_xyz": est.get("bottle_xyz"),
            }
        except Exception:
            context = None
        return self.rt.perception.ask_vlm(
            question=question, refresh=refresh, context=context,
        )

    def propose_grasp_part(
        self,
        query: str,
        object_id: int = None,
        refresh: bool = True,
        part_hint: str = None,
    ):
        gripper = None
        try:
            state = self.rt.robot.get_state()
            if state.get("ok") and state.get("gripper") is not None:
                gripper = {"current_m": float(state["gripper"])}
        except Exception:
            gripper = None
        return self.rt.perception.propose_grasp_part(
            query=query,
            object_id=object_id,
            refresh=refresh,
            part_hint=part_hint,
            gripper=gripper,
        )

    def search_objects(self, query: str = None, max_velocity: float = None):
        return self.rt.skills.search_objects(query=query, max_velocity=max_velocity)

    def plan_grasp(
        self,
        query: str = None,
        object_id: int = None,
        refresh: bool = True,
        mode: str = None,
        x: float = None,
        y: float = None,
        z: float = None,
    ):
        return self.rt.skills.plan_grasp(
            query=query, object_id=object_id, refresh=refresh, mode=mode, x=x, y=y, z=z,
        )

    def grasp_object(
        self,
        query: str = None,
        object_id: int = None,
        search: bool = True,
        max_velocity: float = None,
        mode: str = None,
        x: float = None,
        y: float = None,
        z: float = None,
    ):
        return self.rt.skills.grasp_object(
            query=query,
            object_id=object_id,
            search=search,
            max_velocity=max_velocity,
            mode=mode,
            x=x,
            y=y,
            z=z,
        )

    def detect_hands(self):
        return self.rt.perception.detect_hands()

    def approach_object(self, x, y, z, distance=None):
        return {
            "ok": False,
            "error": "approach_object 已弃用（旧径向侧抓）。请改用 grasp_object(query=...)",
            "deprecated": True,
        }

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

    def start_recording(self, task: str):
        if self.rt.recorder is None:
            return {"ok": False, "error": "recording unavailable in mock mode"}
        return self.rt.recorder.start(task=task)

    def save_recording(self):
        if self.rt.recorder is None:
            return {"ok": False, "error": "recording unavailable in mock mode"}
        return self.rt.recorder.save()

    def discard_recording(self):
        if self.rt.recorder is None:
            return {"ok": False, "error": "recording unavailable in mock mode"}
        return self.rt.recorder.discard()
