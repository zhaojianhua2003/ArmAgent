#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""抓取过程中的 LLM 监督：只判断 continue/retarget/abort/commit，不发明坐标。"""
import json
import os
import threading
import time

from .cancel import requested

JUDGE_PROMPT = """你是 Piper 机械臂抓取过程的运动监督器。根据快照判断当前插值要不要打断。
坐标系 robot_base_link，单位米。只输出一个 JSON 对象，不要输出坐标，不要输出其它文字。

action 只能是：
- continue：瓶子没明显挪，或误差像检测噪声，继续当前轨迹
- retarget：同一只瓶子明显被挪走，且 detected_bottle 新鲜，应打断后对它重规划
- commit：已经足够近，应冻结目标并合爪（不要再追视觉）
- abort：丢检太久、出工作空间、或不应再追

规则：
1. 禁止发明 xyz；重规划由程序用最近瓶完成。
2. bottle_fresh=false 或 detected_bottle=null 时不要 retarget。
3. commit_zone=true 时只能 continue / commit / abort。
4. bottle_drift_m 小于约 0.03 视为噪声，continue。
5. 末端还在接近、瓶子已明显离开 commanded_target_xyz，选 retarget。
JSON 格式：{"action":"continue|retarget|abort|commit","reason":"短中文"}
"""


def _parse_action(text):
    if not text:
        return "continue", "empty llm reply"
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return "continue", "llm reply is not json"
    try:
        data = json.loads(text[start : end + 1])
    except Exception:
        return "continue", "llm json parse failed"
    action = str(data.get("action") or "continue").strip().lower()
    if action not in ("continue", "retarget", "abort", "commit"):
        return "continue", "unknown action {}".format(action)
    reason = str(data.get("reason") or "").strip() or action
    return action, reason


class MotionJudge:
    def __init__(self, cfg):
        self.cfg = cfg
        self._client = None
        self._client_failed = None

    def _loop_cfg(self):
        return self.cfg.loop or {}

    def _llm_cfg(self):
        return self.cfg.llm or {}

    def _resolve_api_key(self):
        llm = self._llm_cfg()
        key = (llm.get("api_key") or "").strip()
        if key:
            return key
        env_name = llm.get("api_key_env", "DEEPSEEK_API_KEY")
        return (os.environ.get(env_name, "") or os.environ.get("OPENAI_API_KEY", "")).strip()

    def _client_or_create(self):
        if self._client is not None:
            return self._client
        if self._client_failed:
            raise RuntimeError(self._client_failed)
        key = self._resolve_api_key()
        if not key:
            self._client_failed = "no llm api key for motion judge"
            raise RuntimeError(self._client_failed)
        from openai import OpenAI

        timeout = float(self._loop_cfg().get("llm_timeout_s", 2.0))
        self._client = OpenAI(
            api_key=key,
            base_url=self._llm_cfg().get("base_url", "https://api.deepseek.com/v1"),
            timeout=timeout,
        )
        return self._client

    def available(self):
        try:
            self._client_or_create()
            return True
        except Exception:
            return False

    def heuristic(self, snapshot):
        """无 LLM 或超时的保底：大位移且检测新鲜才 retarget。"""
        if snapshot.get("commit_zone") and snapshot.get("stage") == "approach":
            return {"action": "commit", "reason": "heuristic: in commit zone", "source": "heuristic"}
        bottle = snapshot.get("detected_bottle")
        if not bottle or not snapshot.get("bottle_fresh"):
            if snapshot.get("bottle_age_s") is None or float(snapshot.get("bottle_age_s") or 99) > 1.5:
                return {"action": "abort", "reason": "heuristic: lost bottle", "source": "heuristic"}
            return {"action": "continue", "reason": "heuristic: stale bottle, keep going", "source": "heuristic"}
        drift = float(snapshot.get("errors", {}).get("bottle_drift_m") or 0.0)
        hard = float(self._loop_cfg().get("hard_interrupt_m", 0.03))
        if drift >= hard:
            return {"action": "retarget", "reason": "heuristic: drift {:.3f}m".format(drift), "source": "heuristic"}
        return {"action": "continue", "reason": "heuristic: drift small", "source": "heuristic"}

    def judge(self, snapshot):
        loop = self._loop_cfg()
        use_llm = bool(loop.get("use_llm", True))
        if not use_llm:
            return self.heuristic(snapshot)
        try:
            client = self._client_or_create()
        except Exception as e:
            out = self.heuristic(snapshot)
            out["reason"] = "{} ({})".format(out.get("reason"), e)
            return out

        model = loop.get("model") or self._llm_cfg().get("model", "deepseek-chat")
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": JUDGE_PROMPT},
                    {"role": "user", "content": json.dumps(snapshot, ensure_ascii=False, default=str)},
                ],
                temperature=0.0,
                max_tokens=80,
            )
            text = (resp.choices[0].message.content or "").strip()
            action, reason = _parse_action(text)
            return {"action": action, "reason": reason, "source": "llm", "raw": text[:200]}
        except Exception as e:
            out = self.heuristic(snapshot)
            out["reason"] = "{} (llm error: {})".format(out.get("reason"), e)
            return out


class MotionLoop:
    """后台问 LLM；stop_func 只读标志位 + 大位移硬打断。"""

    def __init__(self, judge, snapshot_fn, cfg):
        self.judge = judge
        self._snapshot_fn = snapshot_fn
        self.cfg = cfg
        self._flag = threading.Event()
        self._lock = threading.Lock()
        self._action = {"action": "continue", "reason": "", "source": ""}
        self._running = False
        self._thread = None
        self.decisions = []

    def _loop_cfg(self):
        return self.cfg.loop or {}

    def start(self):
        self._running = True
        self._flag.clear()
        self._thread = threading.Thread(target=self._run, name="motion-judge", daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None

    def _set_action(self, decision):
        with self._lock:
            self._action = dict(decision)
            self.decisions.append(dict(decision))
            if len(self.decisions) > 24:
                self.decisions = self.decisions[-24:]
        action = decision.get("action")
        if action in ("retarget", "abort", "commit"):
            self._flag.set()
            print("[loop] {} ({}) {}".format(action, decision.get("source"), decision.get("reason")))

    def _hard_action(self, snapshot):
        if snapshot.get("stage") == "grasp_commit":
            return None
        bottle = snapshot.get("detected_bottle")
        hard = float(self._loop_cfg().get("hard_interrupt_m", 0.03))
        if snapshot.get("bottle_fresh") and bottle:
            drift = float(snapshot.get("errors", {}).get("bottle_drift_m") or 0.0)
            if drift >= hard:
                return {
                    "action": "retarget",
                    "reason": "hard interrupt drift={:.3f}m".format(drift),
                    "source": "rule",
                }
        lost_s = float(self._loop_cfg().get("lost_abort_s", 2.0))
        age = snapshot.get("bottle_age_s")
        if (not bottle or not snapshot.get("bottle_fresh")) and age is not None and float(age) >= lost_s:
            if snapshot.get("stage") == "approach":
                return {
                    "action": "abort",
                    "reason": "hard interrupt lost bottle age={:.2f}s".format(float(age)),
                    "source": "rule",
                }
        return None

    def should_interrupt(self):
        if requested() or self._flag.is_set():
            return True
        try:
            snap = self._snapshot_fn()
        except Exception:
            return False
        hard = self._hard_action(snap)
        if hard:
            self._set_action(hard)
            return True
        return False

    def consume(self):
        self._flag.clear()
        with self._lock:
            decision = dict(self._action)
            self._action = {"action": "continue", "reason": "", "source": ""}
        return decision

    def _run(self):
        interval = float(self._loop_cfg().get("judge_interval_s", 0.8))
        min_drift = float(self._loop_cfg().get("min_drift_m", 0.03))
        while self._running:
            if requested():
                break
            try:
                snap = self._snapshot_fn()
            except Exception:
                time.sleep(0.1)
                continue
            if self._flag.is_set():
                time.sleep(0.05)
                continue
            drift = float((snap.get("errors") or {}).get("bottle_drift_m") or 0.0)
            if drift < min_drift and not snap.get("commit_zone"):
                time.sleep(0.1)
                continue
            decision = self.judge.judge(snap)
            if not self._running:
                break
            if decision.get("action") in ("retarget", "abort", "commit"):
                self._set_action(decision)
            else:
                with self._lock:
                    self.decisions.append(dict(decision))
            time.sleep(interval)
