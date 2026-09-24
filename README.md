# ArmAgent

把 `robot_ws` 里已经跑通的 **Piper 六轴机械臂** 能力，封装成 LLM 可调用的 function calling 工具。上层接 DeepSeek / Qwen / 任意 OpenAI 兼容接口，用中文对话完成使能、运动、找瓶、抓取、递到手。

底层不重写控制算法，直接复用：


| robot_ws 来源                                       | Agent 侧能力                                                    |
| ------------------------------------------------- | ------------------------------------------------------------ |
| `single_arm/scripts/piper_separated_ctrl_node.py` | 使能、急停、复位、`/joint_ctrl` `/gripper_ctrl` `/robot/joint_states` |
| `graspflow/src/robot_controller.py`               | 关节插值、开合夹爪、回 home                                             |
| `graspflow/src/arm_sovler.py`                     | IK / FK（ikpy + URDF）                                         |
| `graspflow/src/planner_flow.py`                   | 观察位、接近距离、抓取姿态、递送几何                                           |
| `graspflow/src/detector_mdepth.py`                | `/all_detected_objects` 瓶子 3D 位置                             |
| `graspflow/src/hand_detector.py`                  | `/hands_positions` 人手 3D 位置                                  |




## 目录

```
ArmAgent/
  config.example.yaml      # 配置模板（复制为 config.yaml）
  arm_agent/
    robot.py               # 硬件：使能 / 运动 / 夹爪
    kinematics.py          # IK / FK / 抓取姿态
    perception.py          # 瓶子 / 人手 / VLM 场景
    camera_snap.py         # 腕部 RGB-D 快照 + 反投影
    vlm.py                 # Qwen-VL 检测与抓取规划
    skills.py              # 扫视、接近、抓取、递送
    tools.py               # LLM 工具 schema + 分发
    agent.py               # function calling 循环
    runtime.py             # 组装上面各组件
    stack.py               # 查/重启底层 ROS 节点
    mock_robot.py          # 无 ROS 联调
    cli.py
    view_cameras.py        # 两路相机 + YOLO 浏览器画面
  scripts/list_tools.py
  scripts/chat.py
  scripts/view_cameras.py
  Lingbot-VA/              # 真机推理客户端（连 GPU websocket server）
    arm_client.py
    websocket_client_policy.py
    msgpack_numpy.py
  FUNCTIONS.md             # robot_ws 原函数 ↔ Agent 工具对照
```



## 怎么组成

从上到下四层，上层只调下一层，不直接碰 CAN。

```
用户 / LLM
    │
    ▼
cli.py  (chat / call / list-tools / view-cameras)
    │
    ▼
agent.py  ArmAgent          ← 对话记忆 + DeepSeek function calling
    │                         SYSTEM_PROMPT 约束怎么用工具
    ▼
tools.py  ToolDispatcher    ← 工具 JSON schema（给 LLM 看）
    │                         收到 name+args 后转到 runtime
    ▼
runtime.py  ArmRuntime
    ├─ robot.py             使能 / 关节插值 / 夹爪
    ├─ kinematics.py        IK / FK、抓取姿态
    ├─ perception.py        瓶子 / 人手
    ├─ skills.py            扫视、抓取、递送编排
    └─ stack.py             查/重启底层节点
         │
         ▼
    robot_ws（相机、piper_separated_ctrl、detector_mdepth）
```

一次 chat 说「把瓶子给我」时：

1. `cli` 把句子交给 `ArmAgent.step_user`
2. LLM 按 schema 选出 `grasp_and_handover`
3. `skills`：`search_bottle` → `grasp_object_at` → `handover_to_hand`
4. 工具 JSON 结果塞回 messages，LLM 用中文汇报

`--mock` 时换成 `mock_robot.py` 假实现，不连 ROS，协议相同。

配置在 `config.yaml`（由 `config.example.yaml` 复制）：ROS 话题、命名姿态、抓取/递送几何、LLM。API key **不要写进仓库**，用环境变量 `DEEPSEEK_API_KEY`。

## 工具一览

**状态** `get_robot_state` `get_end_pose` `list_named_poses`

**安全** `enable_arm` `disable_arm` `emergency_stop` `reset_arm`

**底层** `get_stack_status` `restart_arm_backend` `restart_robot_stack`

**运动** `move_to_named_pose` `move_joints` `solve_ik` `move_cartesian`

**夹爪** `open_gripper` `close_gripper` `set_gripper`

**感知 / 技能** `detect_scene` `propose_grasp_part` `search_objects` `plan_grasp` `grasp_object` `detect_bottles` `detect_hands` `search_bottle` `approach_object` `grasp_object_at` `grasp_detected_bottle` `deliver_to_hand` `handover_to_hand` `grasp_and_handover` `trigger_grasp_flow`

命名姿态：`home` / `watch` / `watch_alt_left` / `watch_alt_right` / `watch_hand`。

LLM 侧约定：

- 抓瓶子：`detect_bottles` / `search_bottle` → `grasp_detected_bottle`（腕部 YOLO 3D + 几何抓取）
- 视野没有瓶子：`search_bottle` 扫视观察位
- 抓任意物体 / VLM：把 `config.yaml` 里 `vision_llm.enabled` 设为 `true` 后再用 `propose_grasp_part` → `grasp_object`
- 「把东西/瓶子给我」：已夹着用 `handover_to_hand`，否则 `grasp_and_handover`
- `get_robot_state` 里 `connected=false` 时，全零关节是软件默认值，不是机械臂真在 home

默认感知是腕部 YOLO（`detector_mdepth` → `/all_detected_objects`）。对话仍用 `llm`（DeepSeek）。只有 `vision_llm.enabled: true` 时才用 Qwen-VL。

完整对照见 [FUNCTIONS.md](FUNCTIONS.md)。

## 环境

必须用 **conda py38**（Python 3.8）。`base` 的 3.12 下 `rospy.init_node` 会卡住。

每个新终端都按这个顺序（`devel/setup.bash` 必须在 conda activate **之后**）：

```bash
conda activate py38
source /home/ap/robot_ws/setup.bash   # 内部会 source devel，并设置 LD_PRELOAD 解 libtiff 冲突
```

本机 hostname `robotarm` 会解析到 IPv6，不设 `ROS_IP` / `ROS_HOSTNAME` 时节点注册会挂死。`start_arm_dev.sh` 会自动按 WiFi IP 写这三项；手动开终端时要自己 export，且与 roscore 用同一个 IP。

```bash
cp config.example.yaml config.yaml   # 按本机改路径
pip install -r requirements.txt      # 只需 openai / PyYAML / numpy
```

`rospy`、ikpy、`piper_msgs` 来自 `robot_ws` + py38，不要在 ArmAgent 里再装一份。

---



## 真机底层怎么启动

ArmAgent **不负责** 起相机、CAN 驱动、检测节点。真机必须先把 `robot_ws` 底层拉起来，Agent 只往已有话题/服务上发命令。

### 一键启动

```bash
bash /home/ap/start_arm_dev.sh
```

脚本会：等网络 → 设置 `ROS_IP` / `ROS_HOSTNAME` / `ROS_MASTER_URI` → `conda activate py38` → `source robot_ws/setup.bash` → **等 roscore 就绪**，然后后台拉起：


| 命令                                           | 作用                                                                            | 日志                         |
| -------------------------------------------- | ----------------------------------------------------------------------------- | -------------------------- |
| `roslaunch single_arm start_robot_ik.launch` | 腕部相机 `camera`、第三人称相机 `camera_3`、`piper_separated_ctrl_node`（CAN `can0`）、手眼 TF | `~/.ros/arm_ik.log`        |
| `roslaunch graspflow start_detection.launch` | 瓶子检测、人手检测、手势分类                                                                | `~/.ros/arm_detection.log` |
| `rosrun graspflow planner_flow_release.py`   | 原抓取状态机                                                                        | `~/.ros/arm_planner.log`   |


`piper_separated_ctrl` 默认 `auto_enable:=true`，起来后会自动使能、回零、张开夹爪。

给 ArmAgent 用时，状态机会和 Agent 抢臂，建议停掉 planner：

```bash
pkill -f planner_flow
```

相机和控制节点留下即可。

### 停止

```bash
bash /home/ap/kill_robot_all.sh
```

会杀掉 roslaunch / rosmaster、`piper_separated_ctrl`、检测、planner 以及 `robot_ws` 相关进程。再启动前先停干净，避免残留节点占 CAN / 相机。

### 确认底层活着

另开终端，同样 `conda activate py38 && source /home/ap/robot_ws/setup.bash`，并把 IP 设成和启动脚本一致：

```bash
export ROS_IP=<启动时打印的IP>
export ROS_HOSTNAME=$ROS_IP
export ROS_MASTER_URI=http://$ROS_IP:11311

rosnode list | grep -E 'piper_separated_ctrl|camera/camera|detector_mdepth|hand_detector'
```

至少应有：`piper_separated_ctrl_node`、`/camera/camera`、`detector_mdepth`。

```bash
rostopic hz /robot/joint_states
rostopic echo /all_detected_objects -n 1
rosservice call /robot/enable_srv "enable_request: true"
```

成功返回 `enable_response: True`。臂不动、日志里 Joint motion timeout 时再使能一次。

其它接口：控制 `/joint_ctrl` `/gripper_ctrl`；急停 `/robot/stop_srv`；复位 `/robot/reset_srv`。

### 分步启动

每个终端都要 py38 + `source /home/ap/robot_ws/setup.bash` + 三件套 `ROS_IP`。

**终端 1：相机 + 机械臂**

```bash
roslaunch single_arm start_robot_ik.launch
```

**终端 2：检测**（conda libtiff 与系统 GDAL 冲突，`setup.bash` 已带 `LD_PRELOAD`）

```bash
roslaunch graspflow start_detection.launch
```

只要瓶子、不要人手时也可以只跑 `rosrun graspflow detector_mdepth.py`。

不要再开 `planner_flow.py` / `planner_flow_release.py`，除非你想用原来的状态机而不是 ArmAgent。

### 常见问题

- **节点注册卡住 / 看不到节点**：没设 `ROS_IP`，或新终端 IP 和 roscore 不一致。
- **臂不动、Joint motion timeout**：电机未使能，`rosservice call /robot/enable_srv "enable_request: true"`。
- `/all_detected_objects` **无 Publisher**：检测没起。旧版 `start_arm_dev.sh` 会在 roscore 未就绪时就 `roslaunch start_detection`，日志里是 `run_id mismatch`。相机起来后补跑：`roslaunch graspflow start_detection.launch`。
- **import tiff / libtiff 崩**：当前 shell 没有 `source /home/ap/robot_ws/setup.bash`。
- **CAN / 使能失败**：`can0` 没起来，或上次进程没杀干净，先 `kill_robot_all.sh` 再重新 `start_arm_dev.sh`。

---



## 用法



### Agent 采集抓瓶轨迹 → LeRobot

一条轨迹：开始录制 → YOLO 抓瓶 → 回 home → 松手 → 保存。只录两路 RGB（腕部 `color.mp4`、第三人称 `color3.mp4`），保存时自动转 H.264，电脑可直接播放。录制进程未开时 Agent 会自己拉起。

底层用 **IK 栈**（不要用 `start_arm_va_dev.sh` / NN 遥操）。

#### 1. 启动

```bash
# 终端 A：臂 + 相机 + YOLO 检测
bash /home/ap/start_arm_dev.sh
pkill -f planner_flow   # 避免和 Agent 抢臂

# 终端 B：Agent
cd /home/ap/ArmAgent
conda activate py38
source /home/ap/robot_ws/setup.bash
export ROS_IP=192.168.50.86          # 改成 start_arm_dev.sh 打印的 IP
export ROS_HOSTNAME=$ROS_IP
export ROS_MASTER_URI=http://$ROS_IP:11311
python3 -m arm_agent chat
```



#### 2. 采集提示词（原样粘贴）

```
开始录制，任务是抓起瓶子，然后执行抓取，抓取之后回到home 松手，结束录制
```

Agent 应按这个顺序调工具：

`start_recording` → `grasp_detected_bottle` → `move_to_named_pose(home)` → `open_gripper` → `save_recording`

失败或不要这段时说「丢弃」，会调 `discard_recording`。不要写成「回到 home 送手」，否则会去等人手。

多采几条就重复粘贴同一句。每条成功保存后会打印两个视频路径。

#### 3. 原始数据

目录：`/home/ap/robot_ws/src/piper_lerobot/raw/<日期>/ep_HHMMSS/`


| 文件             | 内容                                         |
| -------------- | ------------------------------------------ |
| `color.mp4`    | 腕部 RGB（H.264）                              |
| `color3.mp4`   | 第三人称 RGB（H.264）                            |
| `states.jsonl` | 15 Hz：timestamp、qpos[7]、ee_pose[7]、gripper |
| `meta.json`    | task、fps、length、codec                      |




#### 4. 转成 LeRobot

转换脚本要 **Python 3.10 + lerobot==0.3.3**（不要用 Agent 的 py38）：

```bash
conda activate <py310环境>    # 已装 lerobot==0.3.3 的环境
# 若还没有：
#   pip install lerobot==0.3.3 scipy --no-deps   # 再补齐 opencv / numpy 等依赖

python /home/ap/robot_ws/src/piper_lerobot/scripts/convert_to_lerobot.py \
  --src /home/ap/robot_ws/src/piper_lerobot/raw \
  --out /home/ap/robot_ws/src/piper_lerobot/datasets/piper_va \
  --repo-id local/piper_va \
  --fps 15
```

`--src` 会递归收录所有带 `meta.json` + 两路视频的 episode。只转某一天可把 `--src` 改成 `.../raw/20260921`。

输出字段（LingBot-VA / LIBERO 布局）：


| LeRobot 字段                  | 来源                                               |
| --------------------------- | ------------------------------------------------ |
| `observation.images.image`  | 第三人称 `color3.mp4`                                |
| `observation.images.image2` | 腕部 `color.mp4`                                   |
| `observation.state`         | `qpos[7]`                                        |
| `action`                    | 30 维：EEF xyz+quat + 夹爪（见 `piper_lerobot` README） |
| `task`                      | `meta.json` 里的任务描述                               |


数据集在 `--out` 目录，可直接给 LeRobot 训练用。

下一步（在 GPU 上，不在本 README 展开）：Wan2.2 VAE 抽 `latents/` → 后训练 `lingbot-va-base`。训好后用下面真机客户端跑。

### LingBot-VA 真机推理

本机 **不跑模型**。GPU 上起 websocket server，4060 只拍第三人称图、把 8 维绝对末端指令经 IK 发给臂。

```
/camera_3 (第三人称 RGB)
        │
        ▼
Lingbot-VA/arm_client.py   ← 本机 py38
        │  ws://127.0.0.1:29536  (SSH 隧道)
        ▼
LingBot-VA server          ← GPU02
        │  action: xyz+quat+gripper
        ▼
execute_eef_action.py → /joint_ctrl /gripper_ctrl
```

动作约定（与采集 / LeRobot 一致）：

- 相机：`observation.images.image` ← `/camera_3`（不是腕部 `image2`）
- 指令：8 维绝对末端 `xyz(3) + quat(wxyz)(4) + gripper(1)`，对应 parquet `action` 的 `0–6` 和 `28`，**不是关节角**
- 夹爪：`0`=开，`1`=关
- 默认 prompt：`抓瓶回 home 松手`
- 默认 dry-run；加 `--move` 才真动臂



#### 1. GPU 上起推理服务

在 GPU02 的 `lingbot-va` 仓库里启动 websocket server，监听本机 `127.0.0.1:29536`（权重目录 `transformer/config.json` 的 `attn_mode` 须为 `"torch"` 或 `"flashattn"`，训练用的 `"flex"` 推理会挂）。

本机 **直连不了** GPU 的 29536（外网不通），用 SSH 本地转发。

#### 2. 本机开 SSH 隧道（单独留一个终端）

```bash
ssh -N -L 29536:127.0.0.1:29536 zhaojianhua@115.190.73.213
```

输完密码后终端会一直空白——这是正常的：`-N` 只做端口转发、不开远程 shell。**不要 Ctrl+C**，关掉隧道客户端就连不上。

另开终端确认本机转发口通了：

```bash
nc -vz 127.0.0.1 29536
```



#### 3. 本机起臂 + 相机（IK 栈）

```bash
bash /home/ap/kill_robot_all.sh    # 先清干净
bash /home/ap/start_arm_dev.sh
pkill -f planner_flow              # 别和客户端抢臂
```

**不要**用 `start_arm_va_dev.sh`（会起 `interactive_piper.py` 遥操，抢 `/joint_ctrl`）。

#### 4. 跑客户端

```bash
conda activate py38
source /home/ap/robot_ws/setup.bash
export ROS_IP=192.168.50.86        # 改成 start_arm_dev.sh 打印的 IP
export ROS_HOSTNAME=$ROS_IP
export ROS_MASTER_URI=http://$ROS_IP:11311

cd /home/ap/ArmAgent/Lingbot-VA

# dry-run：只推理、打印指令，臂不动
python arm_client.py --host 127.0.0.1 --port 29536

# 确认动作合理后再真动臂
python arm_client.py --host 127.0.0.1 --port 29536 --move
```

`--host` 必须是 `127.0.0.1`（走隧道），不要填 `115.190.73.213`。

成功时大致会看到：

```
connecting ws://127.0.0.1:29536 ...
ws connected, sending reset ...
reset ok, prompt= 抓瓶回 home 松手
chunk 0 shape=(8, 4, 4) xyz=(...) grip=... infer_ms=...
  dry [...]
```

客户端循环：拍第三人称图 → 推理一个 chunk → 按约 5 Hz 下发/打印指令 → 把关键帧塞回 server 做 KV cache → 下一段。`--max-chunks` 默认 8。

#### 常见问题


| 现象                           | 原因 / 处理                                                                                                      |
| ---------------------------- | ------------------------------------------------------------------------------------------------------------ |
| 输完 SSH 密码后没提示符               | 正常，`-N` 隧道在工作，另开终端跑客户端                                                                                       |
| `connecting...` 一直卡住         | 以前是本机 `websockets 13.1` 不支持 `ping_interval`，已在 `websocket_client_policy.py` 兼容；仍卡则查 GPU 上 29536 是否在听、隧道是否还活着 |
| `nc 115.190.73.213 29536` 不通 | 预期如此，必须走 SSH `-L` 转发                                                                                         |
| `no frame on /camera_3/...`  | 相机没起，或 `ROS_IP` 和 roscore 不一致                                                                                |
| 臂不动 / 和遥操抢                   | 用 `start_arm_dev.sh`，杀掉 `planner_flow` / `interactive_piper`                                                 |


问题1: 24GB卡上推理一次要6-7s，输出16个动作，5Hz，3s左右

问题2: 动作执行过程也会有点卡卡的，因为动作有5Hz，每次固定移动到一个点，PID有超调

问题3:定位不准，因为只用了第三人称视角，瓶子和夹爪位置不重合，对第三人称视角的图片来说，变化不大

问题4:夹爪没有学会开合，一直维持在夹住瓶子的值



### 1. 只看工具目录（不需要 ROS / 真机）

```bash
cd /home/ap/ArmAgent
python3 -m arm_agent list-tools
```



### 2. Mock 调用（不运动机械臂，测工具协议）

```bash
python3 -m arm_agent --mock call get_robot_state
python3 -m arm_agent --mock call move_to_named_pose --args '{"name":"watch"}'
python3 -m arm_agent --mock call grasp_detected_bottle
python3 -m arm_agent --mock call grasp_and_handover
```



### 3. 真机启动代码

```bash
一次启动代码
cd /home/ap/ArmAgent
conda activate py38
source /home/ap/robot_ws/setup.bash
bash /home/ap/start_arm_dev.sh
export ROS_IP=192.168.50.86
export ROS_HOSTNAME=$ROS_IP
export ROS_MASTER_URI=http://$ROS_IP:11311
cd /home/ap/ArmAgent
python3 -m arm_agent chat


//stop
bash /home/ap/kill_robot_all.sh


python3 -m arm_agent call enable_arm
python3 -m arm_agent call move_to_named_pose --args '{"name":"watch"}'
python3 -m arm_agent call search_bottle
python3 -m arm_agent call grasp_detected_bottle
python3 -m arm_agent call grasp_and_handover
```



### 4. 和 LLM 对话

```bash
export DEEPSEEK_API_KEY=sk-...
python3 -m arm_agent chat                 # 真机
python3 -m arm_agent --mock chat          # 假数据练 prompt
```

`base_url` / `model` 可改成 OpenAI 或本地 vLLM（需 OpenAI 兼容接口）。

chat 提示符是 `>` （ASCII）。不要用中文 prompt，readline 会把「你」算成 1 列，退格删不掉开头几个字。

enable_srv 超时或关节不动时，让 Agent 调 `restart_arm_backend`（只重启控制节点+检测，保留 roscore）。仍不行再用 `restart_robot_stack`，然后必须退出 chat 重进。

### 5. 看两路相机和 YOLO

底层相机和检测已经起来之后，另开终端：

```bash
conda activate py38
source /home/ap/robot_ws/setup.bash
export ROS_IP=192.168.50.86
export ROS_HOSTNAME=$ROS_IP
export ROS_MASTER_URI=http://$ROS_IP:11311

cd /home/ap/ArmAgent
python3 -m arm_agent view-cameras --no-window
```

终端会打印 `Open http://192.168.50.86:8765/`。在能访问这台机器的浏览器打开该地址。本机无桌面时必须加 `--no-window`；有 `DISPLAY` 时可去掉，会再开 OpenCV 窗口。

四宫格：


|     | 左                    | 右                        |
| --- | -------------------- | ------------------------ |
| 上   | 腕部原图 `/camera/color` | 第三人称原图 `/camera_3/color` |
| 下   | 腕部 YOLO 瓶子           | 第三人称 YOLO 人手             |


两路不是同一个权重：腕部 `detector_mdepth` 用 `yolo11x_tincan_0.99.pt` 找瓶/杯；第三人称 `hand_detector_3` 用 `YOLOv10x_hands.pt` 找手。画面上的框是 2D；抓取用的 xyz 在 `/all_detected_objects` 的 `position_robot_base_link`。

`export ROS_IP=x ROS_HOSTNAME=$ROS_IP` **不要写在同一行**（`$ROS_IP` 还是空的，会变成 `ROS_MASTER_URI=http://:11311`）。`bash start_arm_dev.sh` 也不会把这三项写回当前 shell，查看器会在连 ROS 前尝试自动补；仍失败就按上面三行分开 export。

8765 被占用时会自动试 8766 起。`kill_robot_all.sh` 不会杀掉查看器，残留进程可 `pkill -f view-cameras`。Ctrl+C 退出。

## 抓取与递送

对外入口：


| 意图         | 工具                                                                     |
| ---------- | ---------------------------------------------------------------------- |
| 只抓桌上的瓶子    | `grasp_detected_bottle`（腕部 YOLO）                                       |
| 已知坐标抓      | `grasp_object_at`                                                      |
| 抓完再递到手上    | `grasp_and_handover`                                                   |
| 已经抓住、只要递   | `handover_to_hand`                                                     |
| 任意物体 / VLM | 先设 `vision_llm.enabled: true`，再用 `propose_grasp_part` → `grasp_object` |


推荐先到观察位再抓；`grasp_detected_bottle` 默认会自己扫视（YOLO）。

```bash
python3 -m arm_agent call grasp_detected_bottle
python3 -m arm_agent call grasp_and_handover
```



### 抓取调用链

```
grasp_detected_bottle
  ├─ search_bottle                      # watch → 左 → 右，找到即停
  │    └─ perception.detect_bottles
  └─ grasp_object_at(x, y, z)
       ├─ approach_object               # 开爪 + 径向后退 0.12 → 0.04
       │    └─ _move_to_xyz(..., distance=d)
       ├─ _move_to_xyz(..., distance=0.02)   # 前探到抓取点
       ├─ robot.close_gripper
       ├─ sleep 0.6s
       └─ 夹爪开度 > 0.015 视为抓住
```

`_move_to_xyz` 每走一步：

```
_check_workspace(x,y,z)                 # xy 0.15~0.70m，z 0.03~0.45m
calculate_approach_position             # XY 径向后退 distance，Z 不变
clip_grasp_z                            # z 限制在 0.06~0.12
kinematics.solve_ik                     # 姿态按物体径向
robot.move_joints                       # 插值发 /joint_ctrl
```

失败时返回里带 `stage`：


| stage                              | 卡在哪                           |
| ---------------------------------- | ----------------------------- |
| `search` / `no bottle detected`    | 三处观察位都没看到瓶子，或检测话题无数据          |
| `approach`                         | 所有后退距离 IK 都失败                 |
| `grasp_move`                       | 接近成功，前探 2cm 的 IK 或运动失败        |
| `done`                             | 已闭合夹爪；`ok=false` 表示夹爪几乎合死（空抓） |
| `hold_check`                       | 本次没抓成功就去递送                    |
| `wait_hand`                        | 看不到人手                         |
| `lift` / `hand_approach` / `place` | 递送过程中 IK 或运动失败                |




### 递送调用链

```
grasp_and_handover
  ├─ grasp_detected_bottle
  └─ handover_to_hand
       ├─ 检测人手；没有则去 watch_hand 等待
       └─ deliver_to_hand
            ├─ 必要时先抬升
            ├─ 接近手上方 → 放到手高度 + 4cm
            ├─ 张开夹爪
            └─ 后退，回 watch
```



### 和 planner_flow 的对应


| 本 Agent                             | `planner_flow.py`             |
| ----------------------------------- | ----------------------------- |
| `search_bottle`                     | 多观察位 `DETECTING`              |
| `approach_object` 后退 0.12m（不可达则缩短）  | `APPROACHING`                 |
| `_move_to_xyz(..., 0.02)`           | `GRASPING` 前探 `distance=0.02` |
| `close_gripper` + 开度判断              | `_check_grasp_success`        |
| `wait_for_hand` / `deliver_to_hand` | `HAND_WAITING` / `DELIVERING` |


姿态矩阵与状态机相同：`get_target_orientation`（末端朝向目标 XY 径向）。IK 用 ikpy 全链，下标 `[1:7]` 才是 6 个臂关节。

`trigger_grasp_flow` 是另一条路：只给已在跑的 `planner_flow` 发 `/activation` 和 `/start_grasp`，不走上面的 Python 链。

## 坐标系与单位

- 位置：`robot_base_link`，米
- 关节：弧度
- 夹爪：米，0 ~ 0.07
- 抓取默认姿态：末端 z 轴指向目标径向（`get_target_orientation`）

