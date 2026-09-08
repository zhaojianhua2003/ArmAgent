#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""OpenAI-compatible LLM 循环（DeepSeek / Qwen / vLLM 均可）。"""
import json
import os
from typing import List

from .tools import ToolDispatcher, openai_tools

SYSTEM_PROMPT = """你是 Piper 六轴机械臂操作 Agent。通过 function calling 控制真实机器人。

坐标系：robot_base_link，单位米、弧度。夹爪 0=闭合，0.07=全开。
命名姿态：home 回零；watch 低头看桌面瓶子；watch_hand 抬头看人手。

安全规则：
1. 不确定当前状态时先 get_robot_state。
2. 关节不动时先 enable_arm。
3. 危险情况立刻 emergency_stop。
4. 抓瓶子：search_bottle 或 grasp_detected_bottle。看不到时不要停在原处，search_bottle 会按 watch → 左观察位 → 右观察位扫视。抓取接近过程中若开启 loop，会把下发目标与实际末端/瓶子位置交给监督 LLM 判断是否打断重规划；你不必自己循环 detect + 重下发坐标。
5. 没夹住时禁止 move_to_named_pose(home)，也禁止再从头 search_bottle 全桌扫视。grasp_object_at / grasp_detected_bottle 会在失败点附近后退重检再夹。只有附近找不到瓶子才告诉用户。
6. 用户说把瓶子给我/递过来：调用 grasp_and_handover。holding_bottle 由程序根据「末端位置 vs 瓶子 3D」计算：ee_to_bottle_m>=0.20 是桌上没夹着，<=0.12 是夹着。开场世界状态必须遵守，不要用夹爪开度反驳。holding_bottle=true 时禁止再 search_bottle。不要发明手坐标。
7. 不要发明坐标；左右扫视后仍检测不到就告诉用户，不要盲抓。
8. 工作空间大约水平距离 0.15~0.70m，高度 0.03~0.45m；IK 失败说明目标不可达。
9. 每次只做当前步骤需要的工具调用，观察结果再继续。
10. 用中文简短汇报执行结果。
11. enable_srv / reset_srv 超时，或发出关节指令但角度完全不变：先 get_stack_status，再 restart_arm_backend，成功后再 enable_arm。不要连续空打 enable。
12. restart_robot_stack 会杀掉 roscore，调用后必须告诉用户退出 chat 再重新启动 Agent。
13. get_robot_state 若 ok=false 或 connected=false：没有真机反馈。禁止说“已在零位/home”。全零关节在无反馈时是软件默认值，不是机械臂姿态。应明确告诉用户机械臂未连接，并建议检查电源/CAN、get_stack_status、restart_arm_backend。只有 connected=true 且关节接近 [0,0,0,0,0,0] 才能说在 home。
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
                "【开场世界状态，程序刚根据机械臂关节/夹爪和瓶子 3D 测的，必须遵守】\n"
                "{}\n"
                "holding_bottle=true 表示夹着，不要去桌上搜。"
                "holding_bottle=false 表示没夹着；ee_to_bottle_m 较大表示瓶子在桌上。"
                "不要用夹爪开度数字反驳这个结论。"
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

    def step_user(self, text: str, max_tool_rounds: int = 24) -> str:
        self.messages.append({"role": "user", "content": text})
        client = self._client_or_create()
        model = self.llm_cfg.get("model", "deepseek-chat")
        tools = openai_tools()

        for _ in range(max_tool_rounds):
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

        return "达到最大工具调用轮次，已停止。请查看上面的工具结果。"
