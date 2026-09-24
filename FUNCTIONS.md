# robot_ws → ArmAgent 函数对照

从 `/home/ap/robot_ws` 提炼、供 LLM 调用的映射。Agent 侧不复制算法，通过 import / ROS 调用原实现。

## 1. 底层驱动（CAN / ROS）

来源：`src/single_arm/scripts/piper_separated_ctrl_node.py`  
SDK：`piper_sdk/interface/piper_interface.py`

| SDK / 节点方法 | ROS 接口 | Agent 工具 |
|---|---|---|
| `EnableArm` / `DisableArm` | `/robot/enable_srv` | `enable_arm` `disable_arm` |
| `MotionCtrl_1(0x01)` 停止 | `/robot/stop_srv` | `emergency_stop` |
| `MotionCtrl_1(0x02)` 恢复 | `/robot/reset_srv` | `reset_arm` |
| `JointCtrl` | 订阅 `/joint_ctrl` | `move_joints`（经 RobotController 插值） |
| `GripperCtrl` | 订阅 `/gripper_ctrl` | `open_gripper` `close_gripper` `set_gripper` |
| `GetArmJointMsgs` | 发布 `/robot/joint_states` | `get_robot_state` |
| `GetArmEndPoseMsgs` / `GetFK` | （Agent 用 ikpy FK） | `get_end_pose` |
| `EndPoseCtrl` | `pos_cmd`（piper_ctrl_single_node） | 暂未暴露，笛卡尔走 IK+关节 |

未直接做成 LLM 工具（过于底层 / 危险）：`CrashProtectionConfig`、`MotorAngleLimitMaxSpdSet`、`JointMaxAccConfig`、`MasterSlaveConfig`。

## 2. 运动控制

来源：`src/graspflow/src/robot_controller.py`

| 原函数 | Agent |
|---|---|
| `get_current_joint_positions` | `get_robot_state` |
| `get_current_gripper_position` | `get_robot_state` |
| `move_joints` | `move_joints` |
| `move_to_home` | `move_to_named_pose(home)` |
| `open_gripper` / `close_gripper` / `move_gripper` | 同名工具 |
| `execute_trajectory` | 内部给 skills 用，暂不单独暴露 |

笛卡尔直线：`robot_controller_v1.PathPlanner.plan_and_execute_linear_path` 暂未接到工具（planner_flow 生产路径用的是 IK + `move_joints`）。需要时再加 `move_linear`。

## 3. 运动学

来源：`src/graspflow/src/arm_sovler.py` `PiperIKSolver`

| 原函数 | Agent |
|---|---|
| `solve_ik` | `solve_ik` / `move_cartesian` |
| `get_current_end_effector_pose` | `get_end_pose` |
| `clip_joint_angles` | IK 内部 |

来源：`planner_flow.py`

| 原函数 | Agent |
|---|---|
| `calculate_approach_position` | `approach_object` / `grasp_object_at` |
| `get_target_orientation` | 默认抓取姿态 |
| `watch_qpos` / `watch_hand_qpos` | `named_poses` → `move_to_named_pose` |
| `_go_to_home` `_go_to_watch_pos` `_go_watch_hand` | `move_to_named_pose` |
| `_handle_approaching` + `_handle_grasping` | `grasp_object_at` |

IK 注意：ikpy 链长度为 9，`joint_angles[1:7]` 才是 6 轴。

## 4. 感知

| 节点 / 模块 | 话题 / API | Agent |
|---|---|---|
| `detector_mdepth.py` | `/all_detected_objects` JSON | `detect_bottles` / `grasp_detected_bottle`（默认） |
| `camera_snap` + Qwen-VL | 腕部 RGB-D + 视觉 API | `detect_scene` / `propose_grasp_part`（需 `vision_llm.enabled: true`） |
| `vlm.propose_grasp_part` | 抓取部位 bbox → 深度+TF xyz | `propose_grasp_part` / `grasp_object` |
| `hand_detector.py` | `/hands_positions` | `detect_hands` |
| `hand_detector_3.py` | `/hands_positions_3` | 合并进 `detect_hands` |

默认抓取走 YOLO：`detect_bottles` → `grasp_detected_bottle`（几何接近合爪）。`detect_scene` / `propose_grasp_part` 仅在 `vision_llm.enabled: true` 时调用 Qwen-VL。

JSON 字段（旧 YOLO）：`bottles[].position_robot_base_link.{x,y,z}`、`confidence`。

## 5. 状态机（可选整段托管）

来源：`planner_flow.py` GraspFlow

| ROS | Agent |
|---|---|
| `/activation` Bool | `trigger_grasp_flow(activate=true)` |
| `/start_grasp` Bool | 同上 |
| `/grasp_flow_state` | 尚未做成读取工具 |

LLM 既可以用细粒度工具自己编排，也可以在 `planner_flow.py` 已启动时一键触发状态机。

## 6. 采集（两路 RGB）

来源：`piper_lerobot/scripts/record_episode.py`

| ROS / 文件 | Agent |
|---|---|
| `/piper_lerobot/start` | `start_recording`（录制未开会自动拉起） |
| `/piper_lerobot/save` | `save_recording`（保存后自动转 H.264） |
| `/piper_lerobot/discard` | `discard_recording` |
| `color.mp4` | 腕部 RGB `/camera/color` |
| `color3.mp4` | 第三人称 RGB `/camera_3/color` |

不录深度 / 点云。电脑直接打开 `color.mp4` / `color3.mp4` 即可播放。
