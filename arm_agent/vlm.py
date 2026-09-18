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

ASK_SYSTEM = """你是机械臂腕部相机的视觉助手。
腕部相机从夹爪后方往外看。画面里出现瓶子通常是桌上的，不等于夹在手指里。
判断夹爪是否夹着：
- 夹着：物体卡在两指之间、很近、常被手指挡住一部分。
- 没夹着：能看到完整躺在桌上的瓶子、物体在画面远处/桌面、指缝是空的。
只回答画面事实：是什么、在图像哪、立着还是躺着、夹爪里有没有东西。
已给的 robot_base_link xyz 来自深度+TF；若物体 xyz 离末端较远，那是桌上的，不要说夹着。
禁止建议抓取方式（不要提 side/topdown/侧抓/顶抓）。
用中文简短回答。尽量输出 JSON：{"answer":"……","in_gripper":false}
"""

GRASP_PART_SYSTEM = """你是机械臂腕部相机的抓取部位标注器。
只输出一个 JSON 对象，不要 markdown，不要解释。
用户要抓某个物体时，根据夹爪开度判断「夹哪里才能夹住」，标出那一小块，不要框整个物体。

夹爪是两指平行开合：开度单位米，0=闭合，最大约 0.07m（7cm）。
抓取前会先张到给定的抓取开度。你必须用这个开度判断：
- 夹持方向上的厚度必须小于最大开度，并留约 1cm 余量（厚度 ≲ 可用开度）。
- 比夹爪更粗的部位夹不住，不要标。
- 太细的绳、腿、尾巴、薄片容易滑，不要标，改选能被两指包住的厚实部位。
- 框要紧贴可夹部位，框的短边大致对应夹持厚度。
- 瓶子/罐子：夹瓶身中段（直径通常 5~6.5cm，全开夹爪刚好），不要瓶盖。
- 杯子：杯身或把手中能夹住的一段。
- 毛绒/玩具：夹躯干最厚且仍小于夹爪开度的地方。
- 忽略机械臂、夹爪、桌面、人手。
bbox_xyxy 是像素 [x1,y1,x2,y2]，整数，相对当前图像宽高。
禁止输出 xyz。禁止建议 side/topdown。
格式：
{"found":true,"object_label":"upright water bottle","part":"body","part_label":"瓶身中段","bbox_xyxy":[120,150,200,260],"thickness_est_m":0.055,"fit":"ok","why":"直径约5.5cm，小于夹爪7cm"}
夹不住：
{"found":false,"reason":"物体最细处仍宽于夹爪开度"}
找不到物体：
{"found":false,"reason":"画面里没有用户要的物体"}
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

    def _chat_vision(self, system: str, user_text: str, jpeg_b64: str, as_json: bool = True):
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
        if not as_json:
            return raw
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
            bbox = parse_bbox_xyxy(
                obj.get("bbox_xyxy") or obj.get("bbox") or obj.get("box"),
                width,
                height,
            )
            if not label or not bbox:
                continue
            cleaned.append({
                "label": label,
                "bbox_xyxy": bbox,
                "confidence": float(obj.get("confidence", 0.8)),
            })
        return {"ok": True, "objects": cleaned, "raw": data}

    def ask(
        self,
        jpeg_b64: str,
        question: str,
        objects: Optional[List[dict]] = None,
        width: Optional[int] = None,
        height: Optional[int] = None,
        context: Optional[dict] = None,
    ) -> dict:
        lines = []
        for o in objects or []:
            lines.append(
                "id={id} label={label} xyz=({x:.3f},{y:.3f},{z:.3f}) bbox={bbox}".format(
                    id=o.get("id"),
                    label=o.get("label") or o.get("class_name"),
                    x=float(o.get("x", 0)),
                    y=float(o.get("y", 0)),
                    z=float(o.get("z", 0)),
                    bbox=o.get("bbox_xyxy"),
                )
            )
        ctx = context or {}
        extra = []
        if ctx.get("ee_xyz"):
            extra.append("末端 ee_xyz={}".format(ctx.get("ee_xyz")))
        if ctx.get("gripper") is not None:
            extra.append("夹爪开度 gripper={}".format(ctx.get("gripper")))
        if ctx.get("gripper_cmd") is not None:
            extra.append("夹爪指令 gripper_cmd={}".format(ctx.get("gripper_cmd")))
        if ctx.get("ee_to_bottle_m") is not None:
            extra.append("末端到最近物体 ee_to_bottle_m={}m".format(ctx.get("ee_to_bottle_m")))
        if ctx.get("bottle_xyz"):
            extra.append("最近物体 xyz={}".format(ctx.get("bottle_xyz")))
        user = (
            "图像尺寸 {w}x{h}。\n"
            "机械臂状态：{st}\n"
            "已测物体（robot_base_link，米）：\n{objs}\n"
            "问题：{q}\n"
            "夹爪是否夹着请看两指之间；桌上的躺瓶不要说成夹着。"
        ).format(
            w=int(width or 0),
            h=int(height or 0),
            st="; ".join(extra) if extra else "(none)",
            objs="\n".join(lines) if lines else "(none)",
            q=(question or "").strip() or (
                "描述画面中可抓物体：是什么、在画面什么位置、立着还是躺着、夹爪里有没有东西。"
            ),
        )
        raw = self._chat_vision(ASK_SYSTEM, user, jpeg_b64, as_json=False)
        answer = raw
        parsed = None
        try:
            parsed = _extract_json(raw)
        except Exception:
            parsed = None
        if isinstance(parsed, dict):
            answer = str(parsed.get("answer") or parsed.get("rationale") or raw).strip()
        out = {
            "ok": True,
            "answer": answer,
            "raw": parsed if parsed is not None else raw,
        }
        if isinstance(parsed, dict) and "in_gripper" in parsed:
            out["in_gripper"] = bool(parsed.get("in_gripper"))
        return out

    def propose_grasp_part(
        self,
        jpeg_b64: str,
        query: str,
        objects: Optional[List[dict]] = None,
        width: Optional[int] = None,
        height: Optional[int] = None,
        part_hint: Optional[str] = None,
        object_id: Optional[int] = None,
        gripper: Optional[dict] = None,
    ) -> dict:
        lines = []
        for o in objects or []:
            h = o.get("approx_height_m")
            htxt = "" if h is None else " height≈{:.3f}m".format(float(h))
            lines.append(
                "id={id} label={label} xyz=({x:.3f},{y:.3f},{z:.3f}) bbox={bbox}{ht}".format(
                    id=o.get("id"),
                    label=o.get("label") or o.get("class_name"),
                    x=float(o.get("x", 0)),
                    y=float(o.get("y", 0)),
                    z=float(o.get("z", 0)),
                    bbox=o.get("bbox_xyxy"),
                    ht=htxt,
                )
            )
        hint = ""
        if part_hint:
            hint = "尽量仍标注部位「{}」，只根据新画面把框画准。\n".format(part_hint)
        g = gripper or {}
        user = (
            "图像尺寸 {w}x{h} 像素。\n"
            "夹爪开度：当前 {cur_m:.3f}m（{cur_cm:.1f}cm），"
            "全开最大 {max_m:.3f}m（{max_cm:.1f}cm），"
            "抓取前会张到 {open_m:.3f}m（{open_cm:.1f}cm）。"
            "可夹厚度必须 ≲ {use_m:.3f}m（{use_cm:.1f}cm）。\n"
            "用户要抓：{query}\n"
            "指定 object_id：{oid}\n"
            "{hint}"
            "已测整物（仅供参考，抓取框必须是夹爪能夹住的那一块）：\n{objs}\n"
            "根据夹爪开度选出能夹住的部位 bbox_xyxy。只输出 JSON。"
        ).format(
            w=int(width or 0),
            h=int(height or 0),
            cur_m=float(g.get("current_m", g.get("open_m", 0.069))),
            cur_cm=float(g.get("current_cm", 6.9)),
            max_m=float(g.get("max_m", 0.07)),
            max_cm=float(g.get("max_cm", 7.0)),
            open_m=float(g.get("open_m", 0.069)),
            open_cm=float(g.get("open_cm", 6.9)),
            use_m=float(g.get("usable_m", 0.06)),
            use_cm=float(g.get("usable_cm", 6.0)),
            query=(query or "").strip() or "画面中最适合抓的物体",
            oid=object_id if object_id is not None else "auto",
            hint=hint,
            objs="\n".join(lines) if lines else "(none)",
        )
        data = self._chat_vision(GRASP_PART_SYSTEM, user, jpeg_b64)
        if not bool(data.get("found", True)):
            return {
                "ok": True,
                "found": False,
                "reason": str(data.get("reason") or "VLM did not find a graspable part"),
                "gripper": g,
                "raw": data,
            }
        bbox = parse_bbox_xyxy(
            data.get("bbox_xyxy") or data.get("bbox") or data.get("box"),
            int(width or 0),
            int(height or 0),
        )
        if not bbox:
            return {"ok": False, "found": False, "error": "VLM grasp part missing bbox", "raw": data}
        thickness = data.get("thickness_est_m")
        try:
            thickness = float(thickness) if thickness is not None else None
        except (TypeError, ValueError):
            thickness = None
        fit = str(data.get("fit") or "ok").strip().lower()
        max_m = float(g.get("max_m", 0.07))
        if fit in ("too_thick", "too_wide", "cannot") or (
            thickness is not None and thickness > max_m + 0.005
        ):
            return {
                "ok": True,
                "found": False,
                "reason": str(
                    data.get("why") or data.get("reason")
                    or "part thicker than gripper ({:.3f}m > {:.3f}m)".format(
                        thickness if thickness is not None else -1.0, max_m
                    )
                ),
                "thickness_est_m": thickness,
                "fit": fit or "too_thick",
                "gripper": g,
                "raw": data,
            }
        part = str(data.get("part") or data.get("part_label") or "body").strip() or "body"
        return {
            "ok": True,
            "found": True,
            "object_label": str(data.get("object_label") or query or "").strip(),
            "part": part,
            "part_label": str(data.get("part_label") or part).strip(),
            "bbox_xyxy": bbox,
            "thickness_est_m": thickness,
            "fit": fit or "ok",
            "why": str(data.get("why") or data.get("rationale") or "").strip(),
            "gripper": g,
            "raw": data,
        }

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


def parse_bbox_xyxy(bbox, width: int = 0, height: int = 0):
    if not bbox or len(bbox) < 4:
        return None
    try:
        x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
    except (TypeError, ValueError):
        return None
    if 0 <= x1 <= 1 and 0 <= y1 <= 1 and 0 <= x2 <= 1 and 0 <= y2 <= 1 and width > 1:
        x1, x2 = x1 * width, x2 * width
        y1, y2 = y1 * height, y2 * height
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    if (x2 - x1) < 4 or (y2 - y1) < 4:
        return None
    return [int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))]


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
