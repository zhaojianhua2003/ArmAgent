#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Qwen-VL（OpenAI 兼容）调用：场景检测 JSON、抓取路点 JSON。"""
from __future__ import print_function

import json
import os
import re
from typing import Any, Dict, List, Optional


SCENE_SYSTEM = """你是机械臂腕部相机的视觉助手。
只输出一个 JSON 对象，不要 markdown，不要解释。
列出画面中所有可抓的物体（桌上的物品、瓶、罐、杯、盒、工具等）。
忽略背景、桌面本身、机械臂本体、夹爪、人手。
bbox_xyxy 是像素坐标 [x1,y1,x2,y2]，相对当前图像宽高，整数，框要紧贴物体。
对瓶/罐务必在 label 里标明姿态：竖直用 upright（如 upright water bottle），躺着用 lying（如 lying bottle）。
格式：
{"objects":[{"label":"upright water bottle","bbox_xyxy":[100,120,220,280]}]}
若没有可抓物体：{"objects":[]}
"""

GRASP_SYSTEM = """你是 Piper 六轴机械臂的抓取规划器。
坐标系：robot_base_link，单位米、弧度。夹爪开度 0=闭合，0.07=全开。
只输出一个 JSON，不要 markdown。

按物体姿态选抓取方式（瓶/罐尤其重要）：
- 竖直站立（upright）：mode="side"，水平横着从侧面夹瓶身。
  approach 沿水平径向后退约 0.10~0.14m，z≈瓶身中部；grasp 到瓶身 xyz。
  夹爪开口要能包住圆柱侧面，不要竖直下压瓶盖。
- 躺倒在桌面（lying）：mode="topdown"，从正上方下压夹。
  approach 在物体正上方高约 0.10~0.15m；grasp 降到同一 xy、z 略低。

grasp.xyz 贴近已测物体坐标。工作空间：sqrt(x^2+y^2)∈[0.15,0.70]，z∈[0.03,0.45]。

竖瓶侧抓示例：
{
  "object_id": 0,
  "mode": "side",
  "approach": {"x":0.32,"y":-0.05,"z":0.10,"roll":0.0,"pitch":0.2,"yaw":0.0},
  "grasp": {"x":0.42,"y":-0.05,"z":0.09,"roll":0.0,"pitch":0.2,"yaw":0.0},
  "gripper_open": 0.06,
  "lift_z": 0.08,
  "rationale": "upright bottle, horizontal side grasp"
}

躺瓶顶抓示例：
{
  "object_id": 0,
  "mode": "topdown",
  "approach": {"x":0.42,"y":-0.05,"z":0.20,"roll":3.14,"pitch":0.0,"yaw":0.0},
  "grasp": {"x":0.42,"y":-0.05,"z":0.06,"roll":3.14,"pitch":0.0,"yaw":0.0},
  "gripper_open": 0.06,
  "lift_z": 0.08,
  "rationale": "lying bottle, top-down grasp"
}
"""

REFINE_SYSTEM = """你是 Piper 机械臂的抓取精修器。末端已在接近点，即将合爪。
坐标系：robot_base_link，单位米、弧度。只输出一个 JSON，不要 markdown。

根据接近位新图与最新物体 3D 精修 grasp，保持初计划 mode：
- side（竖瓶横抓）：微调水平位置对准瓶身中部，不要改成顶抓。
- topdown（躺瓶上抓）：保持 xy 对准，只微调 z。
grasp.xyz 贴近最新测得坐标（偏移通常 <3cm）。不要再规划 approach。

格式：
{
  "object_id": 0,
  "mode": "side",
  "grasp": {"x":0.42,"y":-0.05,"z":0.09,"roll":0.0,"pitch":0.2,"yaw":0.0},
  "gripper_open": 0.06,
  "lift_z": 0.08,
  "rationale": "refined side grasp on upright bottle"
}
"""


def _resolve_api_key(cfg: dict) -> str:
    key = (cfg.get("api_key") or "").strip()
    if key:
        return key
    env_name = cfg.get("api_key_env", "DASHSCOPE_API_KEY")
    return (
        os.environ.get(env_name, "")
        or os.environ.get("QWEN_API_KEY", "")
        or os.environ.get("OPENAI_API_KEY", "")
    ).strip()


def _extract_json(text: str) -> Any:
    if not text:
        raise ValueError("empty VLM response")
    text = text.strip()
    # strip ```json ... ```
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if fence:
        text = fence.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            return json.loads(text[start : end + 1])
        raise


class VisionLLM:
    def __init__(self, cfg: Optional[dict] = None):
        self.cfg = cfg or {}
        self._client = None

    def _client_or_create(self):
        if self._client is not None:
            return self._client
        from openai import OpenAI

        api_key = _resolve_api_key(self.cfg)
        if not api_key:
            raise RuntimeError(
                "缺少视觉 LLM API key。在 config.yaml 的 vision_llm.api_key 填入，"
                "或 export {}=sk-...".format(self.cfg.get("api_key_env", "DASHSCOPE_API_KEY"))
            )
        self._client = OpenAI(
            api_key=api_key,
            base_url=self.cfg.get(
                "base_url",
                "https://dashscope.aliyuncs.com/compatible-mode/v1",
            ),
        )
        return self._client

    def _chat_vision(self, system: str, user_text: str, jpeg_b64: str) -> dict:
        client = self._client_or_create()
        model = self.cfg.get("model", "qwen-vl-plus")
        content = [
            {"type": "text", "text": user_text},
            {
                "type": "image_url",
                "image_url": {"url": "data:image/jpeg;base64,{}".format(jpeg_b64)},
            },
        ]
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": content},
            ],
            temperature=float(self.cfg.get("temperature", 0.1)),
            max_tokens=int(self.cfg.get("max_tokens", 2048)),
        )
        raw = (resp.choices[0].message.content or "").strip()
        data = _extract_json(raw)
        if not isinstance(data, dict):
            raise ValueError("VLM JSON root must be object, got {}".format(type(data)))
        return data

    def detect_objects(self, jpeg_b64: str, width: int, height: int) -> dict:
        user = (
            "图像尺寸 {}x{} 像素。列出所有可抓物体的 label 与 bbox_xyxy。"
            "只输出 JSON。"
        ).format(int(width), int(height))
        data = self._chat_vision(SCENE_SYSTEM, user, jpeg_b64)
        objects = data.get("objects") or []
        if not isinstance(objects, list):
            objects = []
        cleaned = []
        for obj in objects:
            if not isinstance(obj, dict):
                continue
            label = str(obj.get("label") or obj.get("class_name") or "").strip()
            bbox = obj.get("bbox_xyxy") or obj.get("bbox") or obj.get("box")
            if not label or not bbox or len(bbox) < 4:
                continue
            try:
                x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
            except (TypeError, ValueError):
                continue
            # 若模型给出 0~1 归一化，转成像素
            if 0 <= x1 <= 1 and 0 <= y1 <= 1 and 0 <= x2 <= 1 and 0 <= y2 <= 1 and width > 1:
                x1, x2 = x1 * width, x2 * width
                y1, y2 = y1 * height, y2 * height
            cleaned.append({
                "label": label,
                "bbox_xyxy": [int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))],
                "confidence": float(obj.get("confidence", 0.8)),
            })
        return {"ok": True, "objects": cleaned, "raw": data}

    def plan_grasp(
        self,
        jpeg_b64: str,
        objects: List[dict],
        query: str,
        ee_xyz: Optional[List[float]] = None,
        workspace: Optional[dict] = None,
        object_id: Optional[int] = None,
    ) -> dict:
        ws = workspace or {}
        lines = []
        for o in objects:
            lines.append(
                "id={id} label={label} xyz=({x:.3f},{y:.3f},{z:.3f})".format(
                    id=o.get("id"),
                    label=o.get("label") or o.get("class_name"),
                    x=float(o.get("x", 0)),
                    y=float(o.get("y", 0)),
                    z=float(o.get("z", 0)),
                )
            )
        user = (
            "用户目标: {query}\n"
            "指定 object_id: {oid}\n"
            "当前末端 xyz: {ee}\n"
            "工作空间 xy_min={xy_min} xy_max={xy_max} z_floor={z_floor} z_ceil={z_ceil}\n"
            "物体列表:\n{objs}\n"
            "自行选择 mode：竖直瓶/罐用 side 水平横抓；躺倒瓶用 topdown 从上面抓。"
            "只输出 JSON。"
        ).format(
            query=query or "",
            oid=object_id if object_id is not None else "auto",
            ee=ee_xyz or [],
            xy_min=ws.get("xy_min", 0.15),
            xy_max=ws.get("xy_max", 0.70),
            z_floor=ws.get("z_floor", 0.03),
            z_ceil=ws.get("z_ceil", 0.45),
            objs="\n".join(lines) if lines else "(none)",
        )
        data = self._chat_vision(GRASP_SYSTEM, user, jpeg_b64)
        for key in ("approach", "grasp"):
            pose = data.get(key)
            if not isinstance(pose, dict) or "x" not in pose:
                return {"ok": False, "error": "VLM plan missing {}".format(key), "raw": data}
        mode = str(data.get("mode") or "").lower().strip()
        if mode not in ("topdown", "side", "top", "y_down"):
            # 从几何推断：approach 明显高于 grasp → 顶抓
            try:
                if float(data["approach"]["z"]) - float(data["grasp"]["z"]) >= 0.06:
                    mode = "topdown"
                else:
                    mode = "side"
            except Exception:
                mode = "side"
        if mode == "top":
            mode = "topdown"
        approach = _pose_dict(data["approach"])
        grasp = _pose_dict(data["grasp"])
        approach["mode"] = mode
        grasp["mode"] = mode
        return {
            "ok": True,
            "object_id": data.get("object_id", object_id),
            "mode": mode,
            "approach": approach,
            "grasp": grasp,
            "gripper_open": float(data.get("gripper_open", 0.06)),
            "lift_z": float(data.get("lift_z", 0.08)),
            "rationale": str(data.get("rationale") or ""),
            "raw": data,
        }

    def refine_grasp(
        self,
        jpeg_b64: str,
        objects: List[dict],
        query: str,
        ee_xyz: Optional[List[float]] = None,
        prior_grasp: Optional[dict] = None,
        mode: Optional[str] = None,
        object_id: Optional[int] = None,
        max_shift_m: float = 0.08,
    ) -> dict:
        """接近位再拍图，只精修 grasp（不开新 approach）。"""
        lines = []
        for o in objects:
            lines.append(
                "id={id} label={label} xyz=({x:.3f},{y:.3f},{z:.3f})".format(
                    id=o.get("id"),
                    label=o.get("label") or o.get("class_name"),
                    x=float(o.get("x", 0)),
                    y=float(o.get("y", 0)),
                    z=float(o.get("z", 0)),
                )
            )
        prior = prior_grasp or {}
        user = (
            "用户目标: {query}\n"
            "mode: {mode}\n"
            "当前末端（已在接近点）xyz: {ee}\n"
            "初计划 grasp: ({px:.3f},{py:.3f},{pz:.3f}) "
            "rpy=({pr:.3f},{pp:.3f},{pyaw:.3f})\n"
            "物体列表（接近位新检测）:\n{objs}\n"
            "请输出更精确的 grasp。xyz 相对初计划偏移应 <{shift}m。"
            "只输出 JSON。"
        ).format(
            query=query or "",
            mode=mode or prior.get("mode") or "topdown",
            ee=ee_xyz or [],
            px=float(prior.get("x", 0)),
            py=float(prior.get("y", 0)),
            pz=float(prior.get("z", 0)),
            pr=float(prior.get("roll", 0)),
            pp=float(prior.get("pitch", 0)),
            pyaw=float(prior.get("yaw", 0)),
            objs="\n".join(lines) if lines else "(none)",
            shift=float(max_shift_m),
        )
        data = self._chat_vision(REFINE_SYSTEM, user, jpeg_b64)
        grasp_raw = data.get("grasp")
        if not isinstance(grasp_raw, dict) or "x" not in grasp_raw:
            return {"ok": False, "error": "VLM refine missing grasp", "raw": data}
        grasp = _pose_dict(grasp_raw)
        out_mode = str(data.get("mode") or mode or prior.get("mode") or "topdown").lower()
        if out_mode == "top":
            out_mode = "topdown"
        grasp["mode"] = out_mode

        # 相对初计划偏移过大则拒绝，保留旧 grasp
        if prior and "x" in prior:
            dx = grasp["x"] - float(prior["x"])
            dy = grasp["y"] - float(prior["y"])
            dz = grasp["z"] - float(prior["z"])
            shift = (dx * dx + dy * dy + dz * dz) ** 0.5
            if shift > float(max_shift_m):
                return {
                    "ok": False,
                    "error": "refine shift {:.3f}m > {:.3f}m, keep prior".format(
                        shift, float(max_shift_m)
                    ),
                    "shift_m": round(shift, 4),
                    "raw": data,
                }

        return {
            "ok": True,
            "object_id": data.get("object_id", object_id),
            "mode": out_mode,
            "grasp": grasp,
            "gripper_open": float(data.get("gripper_open", prior.get("gripper_open", 0.06))),
            "lift_z": float(data.get("lift_z", 0.08)),
            "rationale": str(data.get("rationale") or "refined"),
            "raw": data,
        }


def _pose_dict(p: dict) -> dict:
    return {
        "x": float(p["x"]),
        "y": float(p["y"]),
        "z": float(p["z"]),
        "roll": float(p.get("roll", 0.0)),
        "pitch": float(p.get("pitch", 0.0)),
        "yaw": float(p.get("yaw", 0.0)),
    }


def match_object(objects: List[dict], query: str = None, object_id: Optional[int] = None) -> Optional[dict]:
    if not objects:
        return None
    if object_id is not None:
        for o in objects:
            if int(o.get("id", -1)) == int(object_id):
                return o
    q = (query or "").strip().lower()
    if not q:
        return objects[0]
    # 精确 / 子串匹配 label
    for o in objects:
        label = str(o.get("label") or o.get("class_name") or "").lower()
        if q == label or q in label or label in q:
            return o
    # 关键词任意命中
    tokens = [t for t in re.split(r"[\s,，、]+", q) if t]
    best, best_score = None, 0
    for o in objects:
        label = str(o.get("label") or o.get("class_name") or "").lower()
        score = sum(1 for t in tokens if t in label)
        if score > best_score:
            best, best_score = o, score
    return best if best_score > 0 else None
