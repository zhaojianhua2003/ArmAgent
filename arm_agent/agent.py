#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""OpenAI-compatible LLM 循环（DeepSeek / Qwen / vLLM 均可）。"""
import json
import os
from typing import List

from .cancel import Cancelled, clear, raise_if_cancelled
from .tools import ToolDispatcher, openai_tools

SYSTEM_PROMPT = """你是 Piper 六轴机械臂操作 Agent。通过 function calling 控制真实机器人。

坐标系：robot_base_link，单位米、弧度。夹爪 0=闭合，0.07=全开。
命名姿态：home 回零；watch 低头看桌面；watch_hand 抬头看人手。

安全规则：
1. 不确定当前状态时先 get_robot_state。
2. 关节不动时先 enable_arm。
3. 危险情况立刻 emergency_stop。
4. 抓取工作流：
   a. 需要认桌上有什么时用 detect_scene（整物 label + xyz）。不要发明坐标。
   b. 用户说抓某物：必须先 propose_grasp_part(query=物体)。VLM 已知当前夹爪开度，会选出夹得住的部位 bbox 和 x,y,z。
      没有部位坐标禁止 grasp_object。找不到或夹不住再用 search_objects 后重新 propose_grasp_part。
   c. 根据物体姿态自己选 mode：竖直瓶罐 side，躺倒/扁平 topdown。选定后不要改。
   d. grasp_object(query, mode, x,y,z=propose_grasp_part 的部位坐标)。接近路点由运动学计算。
      禁止用 move_cartesian / solve_ik / open_gripper 自己拼抓取。
   e. ask_vlm 只问画面事实。禁止问该用侧抓还是顶抓。抓哪里用 propose_grasp_part，不要问完自己编坐标。
      没抓住：propose_grasp_part(refresh=true, part_hint=同一部位) 更新 xyz，再用【同一个 mode】重试。
      IK 报 rot_err 且 pos_err 很小（例如 0.002）：是腕部朝向限位，不要微调 xyz/z。同一 mode 再调一次 grasp_object 即可。
5. 当前视野没有目标时用 search_objects(query=...) 扫视观察位。不要盲抓。
6. 没夹住时禁止 move_to_named_pose(home)。
7. 用户说把东西/瓶子给我：已夹着则 handover_to_hand；否则 grasp_and_handover 或 grasp_object 后再递。
   holding_bottle 以末端到瓶子 3D 距离为准（>=0.20m=桌上）。不要把夹爪没张到位当成夹着。
   用户明确说没夹着时以用户为准，去桌上抓。腕部画面里看到瓶子常常是桌上的，不等于夹在爪子里。
8. 工作空间大约水平距离 0.15~0.70m，高度 0.03~0.45m。没夹住：propose_grasp_part 更新部位坐标，保持原 mode；不要换抓取方式。IK 只是朝向超差时不要改抓点。
9. 每次只做当前步骤需要的工具调用，观察结果再继续。用中文简短汇报。
10. enable/关节不动：先 get_stack_status，再 restart_arm_backend，再 enable_arm。
11. restart_robot_stack 会杀 roscore，之后必须退出 chat 重进 Agent。
12. connected=false 时禁止说已在 home；全零关节是软件默认值。
"""


class ArmAgent:
    def __init__(self, runtime, llm_cfg=None, world=None):
        self.runtime = runtime
        self.tools = ToolDispatcher(runtime)
        self.llm_cfg = llm_cfg or runtime.cfg.llm
        self.messages: List[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
        self._client = None
        if world:
            self.set_world_state(world)

    def set_world_state(self, world: dict):
        payload = json.dumps(world, ensure_ascii=False, default=str)
        self.messages.append({
            "role": "system",
            "content": (
                "【开场世界状态，程序刚根据机械臂关节/夹爪和物体 3D 测的，必须遵守】\n"
                "{}\n"
                "holding_bottle=true 仅当瓶子 3D 靠近夹爪。ee_to_bottle_m 较大=桌上没夹着。"
                "用户说没夹着时以用户为准。腕部图里看到瓶子不等于夹着。"
                "抓任意物体：propose_grasp_part 拿部位坐标，再 grasp_object。"
            ).format(payload),
        })

    def _resolve_api_key(self):
        key = (self.llm_cfg.get("api_key") or "").strip()
        if key:
            return key
        env_name = self.llm_cfg.get("api_key_env", "DEEPSEEK_API_KEY")
        key = os.environ.get(env_name, "") or os.environ.get("OPENAI_API_KEY", "")
        return key.strip()

    def _client_or_create(self):
        if self._client is not None:
            return self._client
        from openai import OpenAI

        api_key = self._resolve_api_key()
        if not api_key:
            raise RuntimeError(
                "缺少 LLM API key。在 config.yaml 的 llm.api_key 填入，"
                "或 export {}=sk-...".format(self.llm_cfg.get("api_key_env", "DEEPSEEK_API_KEY"))
            )
        self._client = OpenAI(
            api_key=api_key,
            base_url=self.llm_cfg.get("base_url", "https://api.deepseek.com/v1"),
        )
        return self._client

    def reset(self):
        self.messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    def _close_cancelled_tools(self):
        pending = []
        for msg in self.messages:
            if msg.get("role") == "assistant" and msg.get("tool_calls"):
                pending = list(msg["tool_calls"])
            elif msg.get("role") == "tool":
                tid = msg.get("tool_call_id")
                pending = [tc for tc in pending if tc.get("id") != tid]
        payload = json.dumps({"ok": False, "error": "cancelled by Ctrl+C"}, ensure_ascii=False)
        for tc in pending:
            fn = tc.get("function") or {}
            self.messages.append({
                "role": "tool",
                "tool_call_id": tc.get("id"),
                "name": fn.get("name") or "",
                "content": payload,
            })
        self.messages.append({
            "role": "system",
            "content": "用户按 Ctrl+C 取消了当前任务。不要继续刚才的操作，等待新指令。",
        })

    def step_user(self, text: str, max_tool_rounds: int = 24) -> str:
        clear()
        self.messages.append({"role": "user", "content": text})
        client = self._client_or_create()
        model = self.llm_cfg.get("model", "deepseek-chat")
        tools = openai_tools()

        try:
            for _ in range(max_tool_rounds):
                raise_if_cancelled()
                resp = client.chat.completions.create(
                    model=model,
                    messages=self.messages,
                    tools=tools,
                    tool_choice="auto",
                    temperature=float(self.llm_cfg.get("temperature", 0.2)),
                    max_tokens=int(self.llm_cfg.get("max_tokens", 2048)),
                )
                msg = resp.choices[0].message
                tool_calls = msg.tool_calls or []
                assistant = {"role": "assistant", "content": msg.content or ""}
                if tool_calls:
                    assistant["tool_calls"] = [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments or "{}",
                            },
                        }
                        for tc in tool_calls
                    ]
                self.messages.append(assistant)

                if not tool_calls:
                    return msg.content or ""

                for tc in tool_calls:
                    raise_if_cancelled()
                    name = tc.function.name
                    args = tc.function.arguments or "{}"
                    print("[tool] {} {}".format(name, args))
                    result = self.tools.call(name, args)
                    payload = json.dumps(result, ensure_ascii=False, default=str)
                    print("[tool result] {}".format(payload[:500]))
                    self.messages.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": name,
                        "content": payload,
                    })
                    raise_if_cancelled()

            return "达到最大工具调用轮次，已停止。请查看上面的工具结果。"
        except (KeyboardInterrupt, Cancelled):
            self._close_cancelled_tools()
            clear()
            return "已取消。"
