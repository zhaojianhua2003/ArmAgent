#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""高层技能：接近、抓取、扫视搜索。流程对齐 graspflow planner_flow。"""
import json
import math
import os
import time

from .kinematics import calculate_approach_position, calculate_approach_position_to_hand
from .motion_judge import MotionJudge, MotionLoop


class Skills:
    def __init__(self, robot, kinematics, perception, cfg):
        self.robot = robot
        self.kin = kinematics
        self.perception = perception
        self.cfg = cfg
        self._last_grasp_xyz = None
        self._judge = MotionJudge(cfg)
        self._maybe_restore_grasp()

    def _check_workspace(self, x, y, z, loose=False):
        ws = self.cfg.workspace
        xy = math.sqrt(x * x + y * y)
        xy_max = float(ws.get("xy_max", 0.70))
        if loose:
            ho = self.cfg.handover or {}
            xy_max = max(xy_max, float(ho.get("hand_max_x", 0.75)))
        if xy < float(ws.get("xy_min", 0.15)) or xy > xy_max:
            return False, "target xy={:.3f}m out of workspace [{}, {}]".format(
                xy, ws.get("xy_min"), xy_max
            )
        if z < float(ws.get("z_floor", 0.03)) or z > float(ws.get("z_ceil", 0.45)):
            return False, "target z={:.3f}m out of workspace".format(z)
        return True, ""

    def _plan_to_xyz(
        self,
        x, y, z,
        distance=None,
        clip_z=True,
        loose_ws=False,
        orient=None,
        quick=False,
    ):
        ok, err = self._check_workspace(x, y, z, loose=loose_ws)
        if not ok:
            return {"ok": False, "error": err}

        if distance is not None:
            pos = calculate_approach_position([x, y, z], distance=distance)
        else:
            pos = [x, y, z]
        if clip_z:
            pos[2] = self.kin.clip_grasp_z(pos[2])

        state = self.robot.get_state()
        initial = state.get("joints") if state.get("ok") else None
        orient_xyz = list(orient) if orient is not None else [x, y, z]
        ik = self.kin.solve_ik(
            pos[0], pos[1], pos[2],
            initial_joints=initial,
            orient_xyz=orient_xyz,
            quick=quick,
        )
        if not ik.get("reachable"):
            return {
                "ok": False,
                "error": "IK unreachable pos_err={:.3f} rot_err={:.3f}".format(
                    ik.get("position_error", -1), ik.get("orientation_error", -1)
                ),
                "ik": ik,
                "target_xyz": pos,
            }
        return {"ok": True, "target_xyz": pos, "ik": ik, "joints": ik["joints"]}

    def _move_to_xyz(
        self,
        x, y, z,
        distance=None,
        max_velocity=None,
        clip_z=True,
        loose_ws=False,
        orient=None,
        stop_func=None,
        quick=False,
    ):
        planned = self._plan_to_xyz(
            x, y, z,
            distance=distance,
            clip_z=clip_z,
            loose_ws=loose_ws,
            orient=orient,
            quick=quick,
        )
        if not planned.get("ok"):
            return planned
        moved = self.robot.move_joints(
            planned["joints"], max_velocity=max_velocity, stop_func=stop_func
        )
        moved["target_xyz"] = planned["target_xyz"]
        ik = planned["ik"]
        moved["ik"] = {
            k: ik[k]
            for k in ("reachable", "position_error", "orientation_error", "joints", "relaxed")
            if k in ik
        }
        return moved

    def approach_object(self, x, y, z, distance=None, max_velocity=None):
        if distance is None:
            distance = float(self.cfg.motion.get("approach_distance", 0.12))
        # 0.12m 后退在桌面易拉罐上经常不可达（j5 限位）；逐步缩短直到 IK 成功
        distances = [distance]
        for d in (0.10, 0.08, 0.06, 0.04):
            if d < distance:
                distances.append(d)
        self.robot.open_gripper(wait=False)
        last = None
        for d in distances:
            result = self._move_to_xyz(x, y, z, distance=d, max_velocity=max_velocity)
            if result.get("ok"):
                result["approach_distance"] = d
                result["message"] = "approached object at ({:.3f}, {:.3f}, {:.3f}), back={:.2f}m".format(
                    x, y, z, d
                )
                return result
            last = result
        if last is not None:
            last["tried_distances"] = distances
        return last

    def grasp_object_at(self, x, y, z, max_velocity=None):
        """接近 -> 前探 -> 合爪。没夹住则在失败点附近后退重检再夹，不回 home。"""
        retry_cfg = self.cfg.grasp_retry or {}
        max_attempts = int(retry_cfg.get("max_attempts", 3))
        attempts = []
        target = [float(x), float(y), float(z)]
        last = None
        for i in range(max(1, max_attempts)):
            result = self._grasp_object_at_once(
                target[0], target[1], target[2], max_velocity=max_velocity
            )
            result["attempt"] = i + 1
            attempts.append({
                "attempt": i + 1,
                "ok": result.get("ok"),
                "stage": result.get("stage"),
                "target": list(target),
                "message": result.get("message") or result.get("error"),
            })
            last = result
            if result.get("ok"):
                result["attempts"] = attempts
                return result
            if i + 1 >= max_attempts:
                break
            recovered = self._recover_near_miss(target, max_velocity=max_velocity)
            attempts[-1]["recover"] = {
                "ok": recovered.get("ok"),
                "error": recovered.get("error"),
                "xyz": recovered.get("xyz"),
            }
            if not recovered.get("ok"):
                result["attempts"] = attempts
                result["stage"] = "retry_search"
                result["error"] = recovered.get("error") or result.get("error") or "grasp missed, no bottle nearby"
                return result
            target = recovered["xyz"]
        if last is None:
            last = {"ok": False, "error": "grasp not attempted", "stage": "grasp"}
        last["attempts"] = attempts
        return last

    def _grasp_object_at_once(self, x, y, z, max_velocity=None):
        if (self.cfg.loop or {}).get("enabled", False):
            return self._grasp_object_at_supervised(x, y, z, max_velocity=max_velocity)
        return self._grasp_object_at_open_loop(x, y, z, max_velocity=max_velocity)

    def _recover_near_miss(self, near_xyz, max_velocity=None):
        """没夹住：张开夹爪，在失败点径向后退，就近检测同一瓶。不回 home / watch。"""
        retry_cfg = self.cfg.grasp_retry or {}
        retreat = float(retry_cfg.get("retreat_m", 0.12))
        nearby = float(retry_cfg.get("nearby_m", 0.30))
        wait = float(retry_cfg.get("detect_wait", 2.0))
        settle = float(retry_cfg.get("settle_s", 0.35))

        self.robot.open_gripper(wait=False)
        moved = self._move_to_xyz(
            near_xyz[0], near_xyz[1], near_xyz[2],
            distance=retreat,
            max_velocity=max_velocity,
            quick=True,
        )
        if hasattr(self.perception, "clear_bottles"):
            self.perception.clear_bottles()
        if settle > 0:
            time.sleep(settle)
        det = self.perception.detect_bottles(wait=wait)
        bottle = None
        if hasattr(self.perception, "closest_bottle"):
            bottle = self.perception.closest_bottle(near_xyz, max_age=1.2, max_dist=nearby)
        if bottle is None:
            bottle = self.perception.best_bottle() if hasattr(self.perception, "best_bottle") else None
            if bottle is not None:
                d = math.sqrt(
                    (bottle["x"] - near_xyz[0]) ** 2
                    + (bottle["y"] - near_xyz[1]) ** 2
                    + (bottle["z"] - near_xyz[2]) ** 2
                )
                if d > nearby:
                    bottle = None
        if not bottle:
            return {
                "ok": False,
                "error": "no bottle within {:.2f}m of miss {}".format(
                    nearby, [round(v, 3) for v in near_xyz]
                ),
                "detection": det,
                "retreat": {"ok": moved.get("ok"), "target_xyz": moved.get("target_xyz")},
            }
        print("[grasp-retry] nearby bottle ({:.3f}, {:.3f}, {:.3f})".format(
            bottle["x"], bottle["y"], bottle["z"]
        ))
        return {
            "ok": True,
            "xyz": [float(bottle["x"]), float(bottle["y"]), float(bottle["z"])],
            "bottle": bottle,
            "retreat": {"ok": moved.get("ok"), "target_xyz": moved.get("target_xyz")},
        }

    def _grasp_object_at_open_loop(self, x, y, z, max_velocity=None):
        approach_d = float(self.cfg.motion.get("approach_distance", 0.12))
        grasp_d = float(self.cfg.motion.get("grasp_distance", 0.02))
        vel = max_velocity if max_velocity is not None else float(
            self.cfg.motion.get("default_joint_velocity", 0.5)
        )

        approach = self.approach_object(x, y, z, distance=approach_d, max_velocity=vel)
        if not approach.get("ok"):
            approach["stage"] = "approach"
            return approach

        grasp = self._move_to_xyz(x, y, z, distance=grasp_d, max_velocity=vel)
        if not grasp.get("ok"):
            grasp["stage"] = "grasp_move"
            return grasp

        result = self._close_and_check(grasp, x, y, z)
        result["approach"] = approach.get("target_xyz")
        return result

    def _close_and_check(self, grasp, x, y, z):
        self.robot.close_gripper(wait=False)
        time.sleep(0.6)
        state = self.robot.get_state()
        gripper = float(state.get("gripper", 0.0))
        est = self.estimate_holding(state)
        success = bool(est.get("holding"))
        if success:
            self._persist_grasp(grasp.get("target_xyz") or [x, y, z])
        return {
            "ok": success,
            "message": "grasp success" if success else "grasp failed: {}".format(est.get("reason")),
            "gripper": gripper,
            "holding": est,
            "grasp_xyz": grasp.get("target_xyz"),
            "stage": "done",
        }

    def _pick_approach_distance(self, x, y, z, start_d):
        distances = [start_d]
        for d in (0.10, 0.08, 0.06, 0.04):
            if d < start_d:
                distances.append(d)
        last = None
        for d in distances:
            planned = self._plan_to_xyz(x, y, z, distance=d, quick=True)
            if planned.get("ok"):
                return d, planned
            last = planned
        return None, last

    def _tracked_bottle(self, lock, loop_cfg):
        max_age = float(loop_cfg.get("bottle_max_age_s", 0.8))
        max_dist = float(loop_cfg.get("assoc_max_m", 0.25))
        return self.perception.closest_bottle(lock, max_age=max_age, max_dist=max_dist)

    def _loop_snapshot(self, state):
        loop_cfg = self.cfg.loop or {}
        target = list(state["target"])
        lock = list(state["lock"])
        distance = float(state["distance"])
        stage = state["stage"]
        ee, _ = self._current_xyz()
        bottle = self._tracked_bottle(lock, loop_cfg)
        commanded = calculate_approach_position(target, distance=distance)
        commanded[2] = self.kin.clip_grasp_z(commanded[2])
        bottle_xyz = [bottle["x"], bottle["y"], bottle["z"]] if bottle else None
        bottle_age = None if not bottle else float(bottle.get("age_s", 0.0))
        max_age = float(loop_cfg.get("bottle_max_age_s", 0.8))
        fresh = bool(bottle) and bottle_age is not None and bottle_age <= max_age
        commit_d = float(loop_cfg.get("commit_distance", 0.03))

        def _err(a, b):
            if not a or not b:
                return None
            return round(math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(3))), 4)

        ee_to_cmd = _err(ee, commanded)
        drift = _err(bottle_xyz, target)
        ee_to_bottle = _err(ee, bottle_xyz)
        commit_zone = False
        if ee_to_bottle is not None:
            commit_zone = ee_to_bottle <= commit_d
        elif ee_to_cmd is not None:
            commit_zone = ee_to_cmd <= commit_d and stage == "grasp_commit"

        return {
            "stage": stage,
            "commanded_target_xyz": [round(v, 4) for v in target],
            "commanded_ee_xyz": [round(v, 4) for v in commanded],
            "actual_ee_xyz": [round(v, 4) for v in ee] if ee else None,
            "detected_bottle": (
                {
                    "x": round(bottle["x"], 4),
                    "y": round(bottle["y"], 4),
                    "z": round(bottle["z"], 4),
                    "confidence": round(float(bottle.get("confidence", 0.0)), 3),
                    "age_s": bottle_age,
                }
                if bottle
                else None
            ),
            "bottle_fresh": fresh,
            "bottle_age_s": bottle_age,
            "commit_zone": commit_zone,
            "errors": {
                "ee_to_commanded_m": ee_to_cmd,
                "bottle_drift_m": drift,
                "ee_to_bottle_m": ee_to_bottle,
            },
            "retargets": int(state.get("retargets", 0)),
        }

    def _apply_retarget(self, state, loop_cfg):
        bottle = self._tracked_bottle(state["lock"], loop_cfg)
        if not bottle:
            return None, {"ok": False, "error": "lost tracked bottle", "stage": "lost_track"}
        xyz = [bottle["x"], bottle["y"], bottle["z"]]
        start_d = float(self.cfg.motion.get("approach_distance", 0.12))
        d, planned = self._pick_approach_distance(xyz[0], xyz[1], xyz[2], start_d)
        if d is None:
            return None, planned or {"ok": False, "error": "retarget IK failed", "stage": "approach"}
        state["lock"] = xyz
        state["target"] = xyz
        state["distance"] = d
        state["stage"] = "approach"
        state["retargets"] = int(state.get("retargets", 0)) + 1
        return bottle, None

    def _grasp_object_at_supervised(self, x, y, z, max_velocity=None):
        """接近过程把目标/实际位置交给监督 LLM，打断后对同一瓶重下发。"""
        loop_cfg = self.cfg.loop or {}
        approach_d = float(self.cfg.motion.get("approach_distance", 0.12))
        grasp_d = float(self.cfg.motion.get("grasp_distance", 0.02))
        vel = max_velocity if max_velocity is not None else float(
            self.cfg.motion.get("default_joint_velocity", 0.5)
        )
        max_retargets = int(loop_cfg.get("max_retargets", 8))

        d, planned = self._pick_approach_distance(x, y, z, approach_d)
        if d is None:
            fail = planned or {"ok": False, "error": "approach IK failed"}
            fail["stage"] = "approach"
            return fail

        state = {
            "stage": "approach",
            "target": [float(x), float(y), float(z)],
            "lock": [float(x), float(y), float(z)],
            "distance": d,
            "retargets": 0,
        }
        self.robot.open_gripper(wait=False)
        loop = MotionLoop(self._judge, lambda: self._loop_snapshot(state), self.cfg)
        last_approach = None
        try:
            loop.start()
            while True:
                if int(state.get("retargets", 0)) > max_retargets:
                    return {
                        "ok": False,
                        "error": "too many retargets ({})".format(max_retargets),
                        "stage": "approach",
                        "loop": loop.decisions,
                    }
                tgt = state["target"]
                if state["stage"] == "approach":
                    moved = self._move_to_xyz(
                        tgt[0], tgt[1], tgt[2],
                        distance=state["distance"],
                        max_velocity=vel,
                        stop_func=loop.should_interrupt,
                        quick=True,
                    )
                    last_approach = moved
                    if moved.get("interrupted"):
                        decision = loop.consume()
                        action = decision.get("action")
                        if action == "abort":
                            return {
                                "ok": False,
                                "error": decision.get("reason") or "loop abort",
                                "stage": "approach",
                                "loop": loop.decisions,
                            }
                        if action == "commit":
                            state["stage"] = "grasp_commit"
                            state["distance"] = grasp_d
                            continue
                        if action == "retarget":
                            _, err = self._apply_retarget(state, loop_cfg)
                            if err:
                                err["loop"] = loop.decisions
                                return err
                            continue
                        continue
                    if not moved.get("ok"):
                        moved["stage"] = "approach"
                        moved["loop"] = loop.decisions
                        return moved
                    bottle = self._tracked_bottle(state["lock"], loop_cfg)
                    if bottle:
                        drift = math.sqrt(
                            (bottle["x"] - tgt[0]) ** 2
                            + (bottle["y"] - tgt[1]) ** 2
                            + (bottle["z"] - tgt[2]) ** 2
                        )
                        if drift >= float(loop_cfg.get("hard_interrupt_m", 0.03)):
                            _, err = self._apply_retarget(state, loop_cfg)
                            if err:
                                err["loop"] = loop.decisions
                                return err
                            continue
                    state["stage"] = "grasp_commit"
                    state["distance"] = grasp_d
                    continue

                moved = self._move_to_xyz(
                    tgt[0], tgt[1], tgt[2],
                    distance=grasp_d,
                    max_velocity=vel,
                    stop_func=loop.should_interrupt,
                    quick=True,
                )
                if moved.get("interrupted"):
                    decision = loop.consume()
                    action = decision.get("action")
                    if action == "abort":
                        return {
                            "ok": False,
                            "error": decision.get("reason") or "loop abort during grasp",
                            "stage": "grasp_move",
                            "loop": loop.decisions,
                        }
                    if action == "retarget":
                        # 最后 3cm 不追视觉，恢复合爪
                        continue
                    continue
                if not moved.get("ok"):
                    moved["stage"] = "grasp_move"
                    moved["loop"] = loop.decisions
                    return moved
                result = self._close_and_check(moved, tgt[0], tgt[1], tgt[2])
                result["approach"] = (last_approach or {}).get("target_xyz")
                result["loop"] = loop.decisions
                result["retargets"] = state.get("retargets", 0)
                return result
        finally:
            loop.stop()

    def search_bottle(self, max_velocity=None):
        """当前视野没有瓶子时，按中 / 左 / 右观察位扫视检测。对齐 planner_flow 的 watch_qpos。"""
        search_cfg = self.cfg.search or {}
        poses = list(search_cfg.get("poses") or ["watch", "watch_alt_left", "watch_alt_right"])
        detect_wait = float(search_cfg.get("detect_wait", 2.5))
        settle_s = float(search_cfg.get("settle_s", 0.4))
        vel = max_velocity
        if vel is None:
            vel = float(self.cfg.motion.get("default_joint_velocity", 0.5))

        steps = []
        last_det = None
        for name in poses:
            if name not in self.cfg.named_poses:
                steps.append({"pose": name, "ok": False, "error": "unknown pose"})
                continue
            if hasattr(self.perception, "clear_bottles"):
                self.perception.clear_bottles()
            moved = self.robot.move_to_named_pose(name, max_velocity=vel)
            if not moved.get("ok"):
                steps.append({"pose": name, "ok": False, "move": moved})
                return {
                    "ok": False,
                    "found": False,
                    "error": "search aborted: failed to move to {}".format(name),
                    "pose": name,
                    "steps": steps,
                    "move": moved,
                }
            if settle_s > 0:
                time.sleep(settle_s)
            det = self.perception.detect_bottles(wait=detect_wait)
            last_det = det
            if not det.get("ok") and "no publisher" in (det.get("error") or ""):
                steps.append({"pose": name, "ok": False, "error": det.get("error")})
                return {
                    "ok": False,
                    "found": False,
                    "error": det.get("error"),
                    "pose": name,
                    "steps": steps,
                }
            best = self.perception.best_bottle() if det.get("count", 0) else None
            step = {
                "pose": name,
                "ok": bool(best),
                "count": det.get("count", 0),
                "move": {"ok": True, "message": moved.get("message")},
            }
            if best:
                step["bottle"] = best
            elif det.get("error"):
                step["error"] = det.get("error")
            steps.append(step)
            if best:
                return {
                    "ok": True,
                    "found": True,
                    "message": "found bottle at pose '{}'".format(name),
                    "pose": name,
                    "bottle": best,
                    "tried": [s["pose"] for s in steps],
                    "steps": steps,
                }

        return {
            "ok": False,
            "found": False,
            "error": "no bottle detected after searching {}".format(poses),
            "tried": poses,
            "steps": steps,
            "detection": last_det,
        }

    def grasp_detected_bottle(self, max_velocity=None, search=True):
        best = None
        found_at = None
        extra = {}
        if search:
            found = self.search_bottle(max_velocity=max_velocity)
            extra["search"] = {
                "ok": found.get("ok"),
                "found": found.get("found"),
                "pose": found.get("pose"),
                "tried": found.get("tried"),
            }
            if not found.get("ok"):
                found["stage"] = "search"
                return found
            best = found.get("bottle")
            found_at = found.get("pose")
        else:
            det = self.perception.detect_bottles(wait=5.0)
            best = self.perception.best_bottle()
            extra["detection"] = det
            if not best:
                return {"ok": False, "error": "no bottle detected", "detection": det}

        result = self.grasp_object_at(best["x"], best["y"], best["z"], max_velocity=max_velocity)
        result["bottle"] = best
        if found_at:
            result["found_at"] = found_at
        result.update(extra)
        return result

    def _grasp_state_path(self):
        return (self.cfg.ros or {}).get("grasp_state_path") or "/tmp/arm_agent_grasp.json"

    def _persist_grasp(self, xyz):
        self._last_grasp_xyz = [float(v) for v in list(xyz)[:3]]
        try:
            with open(self._grasp_state_path(), "w", encoding="utf-8") as f:
                json.dump({"xyz": self._last_grasp_xyz, "t": time.time()}, f)
        except Exception:
            pass

    def _clear_persisted_grasp(self):
        self._last_grasp_xyz = None
        path = self._grasp_state_path()
        try:
            if os.path.exists(path):
                os.remove(path)
        except Exception:
            pass

    def _maybe_restore_grasp(self):
        """重启 chat 后用力矩/卡住/文件恢复 holding。"""
        if self._last_grasp_xyz is not None:
            return
        try:
            state = self.robot.get_state()
        except Exception:
            return
        if not state.get("ok"):
            return
        path = self._grasp_state_path()
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                xyz = data.get("xyz")
                if isinstance(xyz, (list, tuple)) and len(xyz) >= 3:
                    self._last_grasp_xyz = [float(xyz[0]), float(xyz[1]), float(xyz[2])]
            except Exception:
                pass
        est = self.estimate_holding(state)
        if est.get("holding"):
            if self._last_grasp_xyz is None:
                ee, _ = self._current_xyz(state)
                self._persist_grasp(ee or [0.0, 0.0, 0.08])
            return
        if self._last_grasp_xyz is not None:
            self._clear_persisted_grasp()

    def _bottle_vs_ee(self, state, wait_bottles=0.0):
        ee, _ = self._current_xyz(state)
        if wait_bottles and wait_bottles > 0 and hasattr(self.perception, "detect_bottles"):
            self.perception.detect_bottles(wait=float(wait_bottles))
        bottles = []
        if hasattr(self.perception, "cached_bottles"):
            bottles = self.perception.cached_bottles(max_age=2.5)
        elif hasattr(self.perception, "best_bottle"):
            b = self.perception.best_bottle()
            if b:
                bottles = [b]
        bottle = None
        dist = None
        if ee and bottles:
            best, best_d = None, 1e9
            for b in bottles:
                d = math.sqrt(
                    (float(b["x"]) - ee[0]) ** 2
                    + (float(b["y"]) - ee[1]) ** 2
                    + (float(b["z"]) - ee[2]) ** 2
                )
                if d < best_d:
                    best, best_d = b, d
            bottle, dist = best, round(best_d, 4)
        elif bottles:
            bottle = max(bottles, key=lambda b: float(b.get("confidence", 0.0)))
        pub = None
        if bottle:
            pub = {
                "x": round(float(bottle["x"]), 4),
                "y": round(float(bottle["y"]), 4),
                "z": round(float(bottle["z"]), 4),
                "confidence": round(float(bottle.get("confidence", 0.0)), 3),
                "age_s": bottle.get("age_s"),
            }
        ee_pub = [round(v, 4) for v in ee] if ee else None
        pubs = []
        for b in bottles:
            pubs.append({
                "x": round(float(b["x"]), 4),
                "y": round(float(b["y"]), 4),
                "z": round(float(b["z"]), 4),
                "confidence": round(float(b.get("confidence", 0.0)), 3),
            })
        return ee_pub, pub, dist, pubs

    def estimate_holding(self, state=None, wait_bottles=0.0):
        """用末端位姿 + 瓶子 3D 判断是否夹着。瓶子离夹爪远=桌上，近=夹着。"""
        if state is None:
            state = self.robot.get_state()
        gcfg = self.cfg.gripper or {}
        empty_closed = float(gcfg.get("empty_closed", 0.012))
        open_pos = float(gcfg.get("open", 0.069)) * 0.92
        effort_min = float(gcfg.get("effort_hold_min", 0.25))
        near_m = float(gcfg.get("hold_near_ee_m", 0.12))
        far_m = float(gcfg.get("hold_far_ee_m", 0.20))
        g = float(state.get("gripper", 0.0) or 0.0) if state else 0.0
        effort = float(state.get("gripper_effort", 0.0) or 0.0) if state else 0.0
        cmd = state.get("gripper_cmd") if state else None
        votes = []
        ee = bottle = dist = None
        bottles = []

        def _pack(holding, confidence, reason):
            return {
                "holding": holding,
                "confidence": confidence,
                "reason": reason,
                "votes": list(votes),
                "gripper": round(g, 4),
                "gripper_effort": round(effort, 4),
                "gripper_cmd": cmd,
                "ee_xyz": ee,
                "bottle_xyz": bottle,
                "ee_to_bottle_m": dist,
                "bottles": bottles,
            }

        if not state or not state.get("ok"):
            return _pack(False, "none", "no robot state")

        ee, bottle, dist, bottles = self._bottle_vs_ee(state, wait_bottles=wait_bottles)

        if dist is not None and dist >= far_m:
            return _pack(
                False, "high",
                "bottle is {:.3f}m from gripper (on table, not held)".format(dist),
            )
        if dist is not None and dist <= near_m and g > empty_closed:
            votes.append("bottle_at_ee")
            return _pack(
                True, "high",
                "bottle is {:.3f}m from gripper (held)".format(dist),
            )

        if g >= open_pos:
            return _pack(False, "high", "gripper fully open")
        if g <= empty_closed:
            return _pack(False, "high", "gripper fully closed (empty)")

        if cmd is not None and float(cmd) <= 0.01:
            votes.append("close_stalled")
        if cmd is not None and float(cmd) >= 0.06:
            votes.append("open_stalled")
        if effort >= effort_min:
            votes.append("effort")

        if votes:
            return _pack(
                True,
                "high" if len(votes) >= 2 else "medium",
                ",".join(votes) + " (no 3D bottle at gripper; likely held/occluded)",
            )
        return _pack(
            False, "low",
            "mid-open, bottle not near gripper, no stall/effort",
        )

    def world_snapshot(self, wait_bottles=2.5):
        """开对话时测一次：关节、夹爪、末端、瓶子位置、是否夹着。"""
        state = self.robot.get_state()
        est = self.estimate_holding(state, wait_bottles=wait_bottles)
        holding = bool(est.get("holding"))
        if holding:
            if self._last_grasp_xyz is None:
                self._persist_grasp(est.get("ee_xyz") or [0.0, 0.0, 0.08])
        else:
            self._clear_persisted_grasp()
        hint = (
            "夹着瓶子。用户要瓶子用 grasp_and_handover（跳过搜索）或 handover_to_hand。"
            if holding else
            "没夹着。瓶子若在桌上，用户要瓶子用 grasp_and_handover 去抓。"
        )
        return {
            "ok": bool(state.get("ok")),
            "connected": state.get("connected"),
            "joints": state.get("joints"),
            "gripper": est.get("gripper"),
            "gripper_effort": est.get("gripper_effort"),
            "ee_xyz": est.get("ee_xyz"),
            "bottles": est.get("bottles") or [],
            "bottle_xyz": est.get("bottle_xyz"),
            "ee_to_bottle_m": est.get("ee_to_bottle_m"),
            "holding_bottle": holding,
            "holding_confidence": est.get("confidence"),
            "holding_reason": est.get("reason"),
            "holding_hint": hint,
        }

    def _gripper_looks_holding(self, gripper, state=None):
        """兼容旧调用：用融合估计，而不是只看开度。"""
        st = dict(state or {})
        st.setdefault("gripper", gripper)
        if "gripper_effort" not in st or "gripper_cmd" not in st:
            live = self.robot.get_state()
            if live.get("ok"):
                st.setdefault("gripper_effort", live.get("gripper_effort", 0.0))
                st.setdefault("gripper_cmd", live.get("gripper_cmd"))
                st.setdefault("joints", live.get("joints"))
                st.setdefault("ok", True)
        return bool(self.estimate_holding(st).get("holding"))

    def _has_bottle(self):
        """夹爪里是否有东西：力矩 / 卡住 / 近处检测，而不是开度区间。"""
        self._maybe_restore_grasp()
        state = self.robot.get_state()
        if not state.get("ok"):
            return False, state
        est = self.estimate_holding(state)
        if not est.get("holding"):
            if self._last_grasp_xyz is not None:
                self._clear_persisted_grasp()
            return False, state
        if self._last_grasp_xyz is None:
            ee, _ = self._current_xyz(state)
            self._persist_grasp(ee or [0.0, 0.0, 0.08])
        return True, state

    def holding_status(self, state=None):
        """给 LLM 看的持物状态。以程序估计为准，不要再猜开度。"""
        if state is None:
            state = self.robot.get_state()
        est = self.estimate_holding(state)
        holding = bool(est.get("holding"))
        if holding and self._last_grasp_xyz is None:
            ee, _ = self._current_xyz(state)
            self._persist_grasp(ee or [0.0, 0.0, 0.08])
        if not holding and self._last_grasp_xyz is not None:
            self._clear_persisted_grasp()
        out = {
            "holding_bottle": holding,
            "holding_confidence": est.get("confidence"),
            "holding_reason": est.get("reason"),
            "holding_votes": est.get("votes"),
            "grasped_this_session": self._last_grasp_xyz is not None,
            "gripper": est.get("gripper"),
            "gripper_effort": est.get("gripper_effort"),
            "gripper_cmd": est.get("gripper_cmd"),
            "gripper_looks_holding": holding,
            "ee_xyz": est.get("ee_xyz"),
            "bottle_xyz": est.get("bottle_xyz"),
            "ee_to_bottle_m": est.get("ee_to_bottle_m"),
            "bottles": est.get("bottles") or [],
        }
        if est.get("bottle_xyz"):
            near_m = float((self.cfg.gripper or {}).get("hold_near_ee_m", 0.12))
            dist = est.get("ee_to_bottle_m")
            out["vision_bottle_near_ee"] = (
                est.get("bottle_xyz") if dist is not None and float(dist) <= near_m else None
            )
        if holding:
            out["holding_hint"] = (
                "程序判断夹爪里有东西（{}，confidence={}）。"
                "不要根据开度反驳。用户要瓶子用 grasp_and_handover 或 handover_to_hand。"
            ).format(est.get("reason"), est.get("confidence"))
        else:
            out["holding_hint"] = (
                "程序判断夹爪是空的（{}）。用户要瓶子用 grasp_and_handover 去桌上搜。"
            ).format(est.get("reason"))
        return out

    def _current_xyz(self, state=None):
        if state is None:
            state = self.robot.get_state()
        if not state.get("ok") or not state.get("joints"):
            return None, state
        fk = self.kin.solve_fk(state["joints"])
        if not fk.get("ok"):
            return None, state
        return list(fk["position"]), state

    def wait_for_hand(self, timeout=None, go_watch=True, max_velocity=None):
        """看不到人手时去 watch_hand 等待。对齐 planner_flow HAND_WAITING。"""
        ho = self.cfg.handover or {}
        timeout = float(timeout if timeout is not None else ho.get("wait_timeout", 30.0))
        pose = ho.get("watch_pose", "watch_hand")
        reset_every = float(ho.get("reset_watch_s", 5.0))
        vel = max_velocity
        if vel is None:
            vel = float(self.cfg.motion.get("default_joint_velocity", 0.5))

        if go_watch:
            moved = self.robot.move_to_named_pose(pose, max_velocity=vel)
            if not moved.get("ok"):
                return {"ok": False, "error": "failed to move to {}".format(pose), "move": moved}

        if hasattr(self.perception, "clear_hands"):
            self.perception.clear_hands()

        deadline = time.time() + timeout
        last_reset = time.time()
        last_det = None
        while time.time() < deadline:
            holding, state = self._has_bottle()
            if not holding:
                return {
                    "ok": False,
                    "error": "bottle dropped / gripper empty while waiting for hand",
                    "state": {"gripper": state.get("gripper"), "connected": state.get("connected")},
                }
            last_det = self.perception.detect_hands(wait=0.25)
            if not last_det.get("ok") and "no publisher" in (last_det.get("error") or ""):
                return {"ok": False, "error": last_det.get("error"), "detection": last_det}
            hand = self.perception.target_hand()
            if hand:
                return {"ok": True, "hand": hand, "detection": last_det, "waited_s": timeout - (deadline - time.time())}
            if go_watch and (time.time() - last_reset) > reset_every:
                self.robot.move_to_named_pose(pose, max_velocity=vel)
                last_reset = time.time()
            time.sleep(0.15)

        return {
            "ok": False,
            "error": "no hand detected within {}s".format(timeout),
            "detection": last_det,
        }

    def deliver_to_hand(self, x, y, z, lift=None, max_velocity=None, return_watch=True):
        """把当前夹着的瓶子放到人手上。检测一次，接近后直接放下，不再跟踪或复检。"""
        ho = self.cfg.handover or {}
        vel = max_velocity
        if vel is None:
            vel = float(self.cfg.motion.get("default_joint_velocity", 0.5))
        place_vel = float(ho.get("place_velocity", 0.1))
        lift_z = float(ho.get("lift_z", 0.08))
        place_dz = float(ho.get("place_z_offset", 0.04))
        retreat_d = float(ho.get("retreat_distance", 0.10))
        approach_d = float(ho.get("approach_distance", 0.05))
        max_x = float(ho.get("hand_max_x", 0.75))

        holding, state = self._has_bottle()
        if not holding:
            return {
                "ok": False,
                "error": "no bottle in gripper this session; call grasp_and_handover first",
                "stage": "hold_check",
                **self.holding_status(state),
            }

        current, state = self._current_xyz(state)
        if not current:
            return {"ok": False, "error": "cannot read current end pose", "stage": "fk", "state": state}

        if lift is None:
            lift = current[2] < float(ho.get("lift_if_z_below", 0.15))

        if lift:
            up = [current[0], current[1], current[2] + lift_z]
            moved = self._move_to_xyz(up[0], up[1], up[2], clip_z=False, loose_ws=True, max_velocity=vel)
            if not moved.get("ok"):
                moved["stage"] = "lift"
                return moved
            holding, _ = self._has_bottle()
            if not holding:
                return {"ok": False, "error": "bottle dropped during lift", "stage": "lift"}

        # 松手高度 = 人手高度 + 4cm
        hand_xyz = [float(x), float(y), float(z)]
        hand_z = hand_xyz[2]
        z_floor = float(self.cfg.workspace.get("z_floor", 0.03))
        z_ceil = float(self.cfg.workspace.get("z_ceil", 0.45))
        place_z = min(max(hand_z + place_dz, z_floor), z_ceil)
        hover_z = min(max(place_z + 0.04, hand_z + lift_z), z_ceil)

        approach = calculate_approach_position_to_hand(hand_xyz, distance=approach_d, max_x=max_x)
        approach[2] = hover_z
        moved = self._move_to_xyz(
            approach[0], approach[1], approach[2],
            clip_z=False, loose_ws=True, max_velocity=vel, orient=hand_xyz,
        )
        if not moved.get("ok"):
            moved["stage"] = "hand_approach"
            return moved

        place = [approach[0], approach[1], place_z]
        placed = self._move_to_xyz(
            place[0], place[1], place[2],
            clip_z=False, loose_ws=True, max_velocity=place_vel, orient=hand_xyz,
        )
        if not placed.get("ok"):
            placed["stage"] = "place"
            return placed

        self.robot.open_gripper(wait=True)
        time.sleep(0.3)
        self._clear_persisted_grasp()

        retreat = calculate_approach_position(place, distance=retreat_d)
        self._move_to_xyz(
            retreat[0], retreat[1], retreat[2],
            clip_z=False, loose_ws=True, max_velocity=vel,
        )
        if return_watch:
            self.robot.move_to_named_pose("watch", max_velocity=vel)

        return {
            "ok": True,
            "message": "delivered bottle to hand",
            "hand": hand_xyz,
            "approach": approach,
            "place": place,
            "stage": "done",
        }

    def handover_to_hand(self, x=None, y=None, z=None, wait=True, max_velocity=None):
        """已抓住瓶子时递到人手。没给坐标则检测；看不到手则去 watch_hand 等待。"""
        holding, state = self._has_bottle()
        if not holding:
            return {
                "ok": False,
                "error": "no bottle grasped this session; use grasp_and_handover",
                "stage": "hold_check",
                **self.holding_status(state),
            }

        hand = None
        lift = None
        if x is not None and y is not None and z is not None:
            hand = {"x": float(x), "y": float(y), "z": float(z)}
        else:
            det = self.perception.detect_hands(wait=1.0)
            hand = self.perception.target_hand()
            if hand is None and wait:
                waited = self.wait_for_hand(max_velocity=max_velocity)
                if not waited.get("ok"):
                    waited["stage"] = "wait_hand"
                    return waited
                hand = waited["hand"]
                lift = False
            elif hand is None:
                return {
                    "ok": False,
                    "error": "no hand detected",
                    "detection": det,
                    "stage": "wait_hand",
                }

        result = self.deliver_to_hand(
            hand["x"], hand["y"], hand["z"], lift=lift, max_velocity=max_velocity
        )
        result["detected_hand"] = hand
        return result

    def grasp_and_handover(self, max_velocity=None, search=True):
        """抓瓶子再递到人手。已经夹着则跳过搜索。"""
        holding, _ = self._has_bottle()
        if holding:
            handed = self.handover_to_hand(max_velocity=max_velocity)
            handed["grasp"] = {
                "ok": True,
                "skipped_search": True,
                "message": "already holding bottle",
            }
            return handed
        grasped = self.grasp_detected_bottle(max_velocity=max_velocity, search=search)
        if not grasped.get("ok"):
            if not grasped.get("stage"):
                grasped["stage"] = "grasp"
            return grasped
        handed = self.handover_to_hand(max_velocity=max_velocity)
        handed["grasp"] = {
            "ok": True,
            "bottle": grasped.get("bottle"),
            "found_at": grasped.get("found_at"),
        }
        return handed
