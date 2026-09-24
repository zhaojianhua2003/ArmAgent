#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""高层技能：接近、抓取、扫视搜索。流程对齐 graspflow planner_flow。"""
import json
import math
import os
import time

from .cancel import raise_if_cancelled, sleep as cancel_sleep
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

    def _live_gripper(self):
        gcfg = self.cfg.gripper or {}
        out = {
            "max_m": float(gcfg.get("max", 0.07)),
            "open_m": float(gcfg.get("open", 0.069)),
        }
        try:
            state = self.robot.get_state()
            if state.get("ok") and state.get("gripper") is not None:
                out["current_m"] = float(state["gripper"])
        except Exception:
            pass
        return out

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
        clip_z=False,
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
        clip_z=False,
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
        self.robot.open_gripper(wait=False)
        result = self._move_to_xyz(x, y, z, distance=distance, max_velocity=max_velocity, clip_z=False)
        if result.get("ok"):
            result["approach_distance"] = distance
            result["message"] = "approached object at ({:.3f}, {:.3f}, {:.3f}), back={:.2f}m".format(
                x, y, z, distance
            )
        else:
            result["tried_distances"] = [distance]
        return result

    def grasp_object_at(self, x, y, z, max_velocity=None):
        """给定 xyz 几何抓取。YOLO 模式走开环接近+合爪，不再转 VLM。"""
        if not self.cfg.use_vlm():
            return self._grasp_object_at_once(x, y, z, max_velocity=max_velocity)
        return self.grasp_object(
            query=None,
            search=True,
            max_velocity=max_velocity,
            near_xyz=[float(x), float(y), float(z)],
        )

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
        # 不再把 z 夹到 6–12 cm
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
                raise_if_cancelled()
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
                    if moved.get("cancelled"):
                        moved["stage"] = "approach"
                        moved["loop"] = loop.decisions
                        return moved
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
                if moved.get("cancelled"):
                    moved["stage"] = "grasp_move"
                    moved["loop"] = loop.decisions
                    return moved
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
        """扫视找瓶。YOLO 读 /all_detected_objects；VLM 模式才走 detect_scene。"""
        if not self.cfg.use_vlm():
            return self._search_yolo(max_velocity=max_velocity)
        found = self.search_objects(
            query="bottle can cup mug tin 瓶子 罐子 杯子",
            max_velocity=max_velocity,
        )
        if found.get("object"):
            found["bottle"] = found["object"]
        if not found.get("ok"):
            found["error"] = found.get("error") or "no bottle detected after searching"
        return found

    def _search_yolo(self, max_velocity=None):
        """依次到观察位，用 detector_mdepth YOLO 找瓶。"""
        search_cfg = self.cfg.search or {}
        poses = list(search_cfg.get("poses") or ["watch", "watch_alt_left", "watch_alt_right"])
        settle_s = float(search_cfg.get("settle_s", 0.4))
        wait = float(search_cfg.get("detect_wait", 2.5))
        vel = max_velocity
        if vel is None:
            vel = float(self.cfg.motion.get("default_joint_velocity", 0.5))

        steps = []
        last_det = None
        for name in poses:
            raise_if_cancelled()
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
                    "source": "yolo",
                    "stage": "search",
                }
            if settle_s > 0:
                cancel_sleep(settle_s)
            det = self.perception.detect_bottles(wait=wait)
            last_det = det
            bottles = det.get("bottles") or []
            bottle = None
            if bottles:
                bottle = max(bottles, key=lambda b: float(b.get("confidence", 0.0)))
            step = {
                "pose": name,
                "ok": bool(bottle),
                "count": det.get("count", 0),
                "source": "yolo",
                "move": {"ok": True, "message": moved.get("message")},
            }
            if bottle:
                step["bottle"] = bottle
            elif det.get("error"):
                step["error"] = det.get("error")
            steps.append(step)
            if bottle:
                return {
                    "ok": True,
                    "found": True,
                    "message": "YOLO found {} at pose '{}'".format(
                        bottle.get("class_name", "bottle"), name
                    ),
                    "pose": name,
                    "bottle": bottle,
                    "object": bottle,
                    "source": "yolo",
                    "tried": [s["pose"] for s in steps],
                    "steps": steps,
                    "detection": det,
                }
        return {
            "ok": False,
            "found": False,
            "error": "no bottle detected after searching",
            "tried": poses,
            "steps": steps,
            "detection": last_det,
            "source": "yolo",
            "stage": "search",
        }

    def grasp_detected_bottle(self, max_velocity=None, search=True):
        """抓瓶。YOLO：search_bottle + grasp_object_at。VLM：grasp_object。"""
        if not self.cfg.use_vlm():
            found_at = None
            bottle = None
            extra = {"source": "yolo"}
            if search:
                found = self.search_bottle(max_velocity=max_velocity)
                extra["search"] = {
                    "ok": found.get("ok"),
                    "found": found.get("found"),
                    "pose": found.get("pose"),
                    "tried": found.get("tried"),
                }
                if not found.get("ok"):
                    found["stage"] = found.get("stage") or "search"
                    found.update(extra)
                    return found
                bottle = found.get("bottle") or found.get("object")
                found_at = found.get("pose")
            else:
                det = self.perception.detect_bottles()
                extra["detection"] = {
                    "ok": det.get("ok"),
                    "count": det.get("count"),
                    "error": det.get("error"),
                }
                bottles = det.get("bottles") or []
                if bottles:
                    bottle = max(bottles, key=lambda b: float(b.get("confidence", 0.0)))
                elif hasattr(self.perception, "best_bottle"):
                    bottle = self.perception.best_bottle()
                if not bottle:
                    return {
                        "ok": False,
                        "error": det.get("error") or "no bottle detected",
                        "stage": "search",
                        "detection": det,
                        "source": "yolo",
                    }
            result = self.grasp_object_at(
                float(bottle["x"]), float(bottle["y"]), float(bottle["z"]),
                max_velocity=max_velocity,
            )
            result["bottle"] = bottle
            result["object"] = bottle
            if found_at:
                result["found_at"] = found_at
            result.update(extra)
            return result
        result = self.grasp_object(
            query="bottle can cup mug tin 瓶子 罐子 杯子",
            search=search,
            max_velocity=max_velocity,
        )
        if result.get("object"):
            result["bottle"] = result["object"]
        return result

    def search_objects(self, query=None, max_velocity=None, require_reliable=True):
        """扫视观察位。YOLO 模式等同 search_bottle；VLM 才逐位 detect_scene。"""
        if not self.cfg.use_vlm():
            found = self._search_yolo(max_velocity=max_velocity)
            if found.get("bottle") and not found.get("object"):
                found["object"] = found["bottle"]
            if query:
                found["query"] = query
            return found
        search_cfg = self.cfg.search or {}
        poses = list(search_cfg.get("poses") or ["watch", "watch_alt_left", "watch_alt_right"])
        settle_s = float(search_cfg.get("settle_s", 0.4))
        vel = max_velocity
        if vel is None:
            vel = float(self.cfg.motion.get("default_joint_velocity", 0.5))

        steps = []
        last_det = None
        fallback_match = None  # 不可靠但可用的兜底
        fallback_pose = None
        for name in poses:
            raise_if_cancelled()
            if name not in self.cfg.named_poses:
                steps.append({"pose": name, "ok": False, "error": "unknown pose"})
                continue
            if hasattr(self.perception, "clear_objects"):
                self.perception.clear_objects()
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
                cancel_sleep(settle_s)
            det = self.perception.detect_scene()
            last_det = det
            objs = det.get("objects") or []
            matched = None
            if objs:
                if query:
                    matched = self.perception.match_object(query=query, max_age=3.0)
                else:
                    # 优先可靠目标
                    reliable = [o for o in objs if o.get("reliable", True)]
                    matched = (reliable or objs)[0]
            step = {
                "pose": name,
                "ok": bool(matched),
                "count": det.get("count", 0),
                "move": {"ok": True, "message": moved.get("message")},
            }
            if matched:
                step["object"] = matched
                step["reliable"] = bool(matched.get("reliable", True))
                step["clipped_top"] = bool(matched.get("clipped_top"))
            elif det.get("error"):
                step["error"] = det.get("error")
            steps.append(step)
            if not matched:
                continue
            good = matched.get("reliable", True)
            if good or not require_reliable:
                return {
                    "ok": True,
                    "found": True,
                    "message": "found '{}' at pose '{}'".format(
                        matched.get("label") or query or "object", name
                    ),
                    "pose": name,
                    "object": matched,
                    "objects": objs,
                    "tried": [s["pose"] for s in steps],
                    "steps": steps,
                }
            # 不可靠：记兜底，继续换视角
            if fallback_match is None:
                fallback_match, fallback_pose = matched, name
            print(
                "[search] '{}' at '{}' unreliable (reliable=False), try next pose".format(
                    matched.get("label"), name,
                )
            )

        if fallback_match is not None:
            return {
                "ok": True,
                "found": True,
                "message": "found '{}' at pose '{}' (unreliable view)".format(
                    fallback_match.get("label") or query or "object", fallback_pose
                ),
                "pose": fallback_pose,
                "object": fallback_match,
                "unreliable": True,
                "tried": [s["pose"] for s in steps],
                "steps": steps,
            }

        return {
            "ok": False,
            "found": False,
            "error": "no matching object after searching {}".format(poses),
            "query": query,
            "tried": poses,
            "steps": steps,
            "detection": last_det,
        }

    def _pose_from_plan(self, pose):
        return {
            "x": float(pose["x"]),
            "y": float(pose["y"]),
            "z": float(pose["z"]),
            "roll": float(pose.get("roll", 0.0)),
            "pitch": float(pose.get("pitch", 0.0)),
            "yaw": float(pose.get("yaw", 0.0)),
        }

    def _infer_bottle_pose(self, obj, plan=None):
        """推断瓶/罐姿态：upright（竖直）或 lying（躺倒）。非瓶类返回 None。"""
        obj = obj or {}
        label = str(obj.get("label") or obj.get("class_name") or "").lower()
        bottle_words = (
            "bottle", "water", "can", "tin", "jar", "drink",
            "瓶", "水", "罐", "饮料", "可乐", "易拉罐",
        )
        if not any(w in label for w in bottle_words):
            return None

        lying_words = (
            "lying", "horizontal", "sideways", "flat",
            "躺", "侧放", "横放", "倒下", "卧",
        )
        upright_words = (
            "upright", "standing", "vertical",
            "竖直", "竖放", "立着", "直立",
        )
        if any(w in label for w in lying_words):
            return "lying"
        if any(w in label for w in upright_words):
            return "upright"

        bbox = obj.get("bbox_xyxy") or obj.get("bbox")
        try:
            if bbox and len(bbox) >= 4:
                w = float(bbox[2]) - float(bbox[0])
                h = float(bbox[3]) - float(bbox[1])
                if w > 1 and h > 1:
                    if h >= w * 1.15:
                        return "upright"
                    if w >= h * 1.25:
                        return "lying"
        except Exception:
            pass

        try:
            z = float(obj.get("z", (plan or {}).get("grasp", {}).get("z", 0.1)))
        except Exception:
            z = 0.1
        if z >= 0.09:
            return "upright"
        return "lying"

    def _geometric_rpy(self, mode, xyz, yaw_offset=0.0, tilt_rad=0.0, long_axis_xy=None):
        from .kinematics import (
            get_grasp_orientation,
            get_pitched_side_orientation,
            get_topdown_orientation,
            get_pitched_topdown_orientation,
            rotation_to_rpy,
        )

        if (mode or "").lower() in ("top", "topdown", "y_down"):
            if abs(float(tilt_rad or 0.0)) > 1e-4:
                return rotation_to_rpy(get_pitched_topdown_orientation(
                    xyz, tilt_rad, long_axis_xy=long_axis_xy, yaw_offset=yaw_offset,
                ))
            return rotation_to_rpy(get_topdown_orientation(
                xyz, yaw_offset=yaw_offset, long_axis_xy=long_axis_xy,
            ))
        tilt = float(tilt_rad or 0.0)
        if abs(tilt) > 1e-4:
            return rotation_to_rpy(get_pitched_side_orientation(xyz, tilt))
        return rotation_to_rpy(get_grasp_orientation(xyz))

    def _ik_tols(self, kind="approach"):
        motion = self.cfg.motion or {}
        if kind == "grasp":
            return (
                float(motion.get("grasp_pos_tol", 0.003)),
                float(motion.get("grasp_rot_tol", 0.22)),
            )
        return (
            float(motion.get("ik_pos_tol", 0.005)),
            float(motion.get("ik_rot_tol", 0.25)),
        )

    def _keep_mode_hint(self, mode, ik=None):
        mode = mode or "?"
        pos_e = None if not ik else ik.get("position_error")
        rot_e = None if not ik else ik.get("orientation_error")
        if (
            pos_e is not None and rot_e is not None
            and 0.0 <= float(pos_e) <= 0.01 and float(rot_e) > 0.10
        ):
            return (
                "keep mode={}; IK pos is already close, rot_err is wrist j5 limit "
                "at table height. Do not nudge xyz/z. Retry grasp_object with the SAME "
                "mode and the detected xyz."
            ).format(mode)
        return (
            "keep mode={}; ask_vlm(refresh=true) where the object is "
            "(in image / relative to gripper), then retry grasp_object with the SAME mode "
            "and updated xyz. Do not switch side/topdown."
        ).format(mode)

    def _geometric_grasp_plan(self, target, objects=None, prior=None, force_mode=None, mode=None):
        """检测 3D + 指定 mode 生成接近/抓取路点。mode 必须由 LLM/VLM 给出。"""
        from .kinematics import offset_surface_to_axis, calculate_mode_approach

        obj = target or {}
        objects = objects if objects is not None else [obj]
        prior = prior or {}
        motion = self.cfg.motion or {}
        z_floor = float((self.cfg.workspace or {}).get("z_floor", 0.03))
        radius = float(motion.get("object_radius_m", 0.03))
        approach_d = float(motion.get("approach_distance", 0.12))

        x = float(obj.get("x", 0.0))
        y = float(obj.get("y", 0.0))
        z = float(obj.get("z", 0.08))

        mode = str(force_mode or mode or prior.get("mode") or "").lower().strip()
        if mode == "top":
            mode = "topdown"
        if mode not in ("side", "topdown", "y_down"):
            return {
                "ok": False,
                "error": "mode required: pass side or topdown (LLM/VLM decides, no z-threshold rule)",
                "object": obj,
                "objects": objects,
            }
        if mode == "y_down":
            mode = "topdown"
        pose = self._infer_bottle_pose(obj)
        # 部位抓点已经是夹爪目标，不要再按瓶半径外推。整物侧抓仍外推到轴线。
        if mode not in ("top", "topdown") and not obj.get("grasp_part") and not (prior or {}).get("grasp_part"):
            x, y, z = offset_surface_to_axis([x, y, z], radius=radius)
        if mode in ("top", "topdown"):
            z_grasp = max(z_floor + 0.02, z - 0.03)
        else:
            z_grasp = max(z_floor + 0.04, z)

        grasp_xyz = [x, y, z_grasp]
        approach_xyz = calculate_mode_approach(grasp_xyz, mode=mode, distance=approach_d)
        long_axis = obj.get("long_axis_xy") or prior.get("long_axis_xy")
        rpy = self._geometric_rpy(mode, grasp_xyz, long_axis_xy=long_axis)
        if mode in ("top", "topdown"):
            rationale = prior.get("rationale") or "top-down grasp (LLM/VLM mode)"
        else:
            rationale = prior.get("rationale") or "horizontal side grasp (LLM/VLM mode)"

        approach = {
            "x": approach_xyz[0], "y": approach_xyz[1], "z": approach_xyz[2],
            "roll": rpy[0], "pitch": rpy[1], "yaw": rpy[2],
            "mode": mode,
            "long_axis_xy": long_axis,
        }
        grasp = {
            "x": grasp_xyz[0], "y": grasp_xyz[1], "z": grasp_xyz[2],
            "roll": rpy[0], "pitch": rpy[1], "yaw": rpy[2],
            "mode": mode,
            "long_axis_xy": long_axis,
        }
        return {
            "ok": True,
            "object": obj,
            "objects": objects,
            "approach": approach,
            "grasp": grasp,
            "gripper_open": float(prior.get("gripper_open", self.cfg.gripper.get("open", 0.069))),
            "lift_z": float(prior.get("lift_z", 0.08)),
            "rationale": rationale,
            "mode": mode,
            "object_pose": pose,
            "geometric": True,
            "message": "geometric {} plan for '{}'".format(mode, obj.get("label")),
        }

    def _apply_orientation_grasp(self, plan):
        obj = plan.get("object") or {}
        if not obj and plan.get("grasp"):
            obj = {
                "x": plan["grasp"].get("x"),
                "y": plan["grasp"].get("y"),
                "z": plan["grasp"].get("z"),
                "label": (plan.get("object") or {}).get("label"),
            }
        built = self._geometric_grasp_plan(
            obj, plan.get("objects") or [obj], prior=plan, mode=plan.get("mode"),
        )
        if not built.get("ok"):
            return built
        out = dict(plan)
        out.update(built)
        return out

    def _normalize_plan_mode(self, plan):
        """按 LLM/VLM 的 mode 生成几何姿态；抓点 xyz 沿用计划（检测值或 LLM 指定）。"""
        return self._apply_orientation_grasp(dict(plan))

    def _move_to_pose_rpy(
        self,
        pose,
        max_velocity=None,
        loose_ws=False,
        linear=False,
        pos_tol=None,
        rot_tol=None,
        quick=False,
    ):
        """几何姿态 IK。linear=True 时沿直线插值（最后一段抓取）。"""
        from .kinematics import rpy_to_rotation

        p = self._pose_from_plan(pose)
        mode = str(pose.get("mode") or "").lower()
        if mode == "top":
            mode = "topdown"
        geo = self._geometric_rpy(
            mode or "side",
            [p["x"], p["y"], p["z"]],
            yaw_offset=float(pose.get("yaw_offset") or 0.0),
            tilt_rad=float(pose.get("tilt_rad") or 0.0),
            long_axis_xy=pose.get("long_axis_xy"),
        )
        p["roll"], p["pitch"], p["yaw"] = geo
        pose = dict(pose)
        pose.update(p)
        pose["mode"] = mode or pose.get("mode")

        if linear:
            return self._move_linear_to_pose(
                pose, max_velocity=max_velocity, loose_ws=loose_ws,
                pos_tol=pos_tol, rot_tol=rot_tol,
            )

        ok, err = self._check_workspace(p["x"], p["y"], p["z"], loose=loose_ws)
        if not ok:
            return {"ok": False, "error": err, "target": p}

        state = self.robot.get_state()
        initial = state.get("joints") if state.get("ok") else None
        ori = rpy_to_rotation(p["roll"], p["pitch"], p["yaw"])
        ik_mode = mode if mode in ("topdown",) else None
        ik = self.kin.solve_ik(
            p["x"], p["y"], p["z"],
            orientation=ori,
            initial_joints=initial,
            use_grasp_orientation=(mode == "side"),
            orient_xyz=[p["x"], p["y"], p["z"]],
            mode=ik_mode,
            pos_tol=pos_tol,
            rot_tol=rot_tol,
            quick=quick,
        )
        # 桌面侧抓：位置已到、朝向差在 j5 限位。略下俯再解一次。
        given_tilt = abs(float(pose.get("tilt_rad") or 0.0))
        if (
            not ik.get("reachable")
            and mode == "side"
            and given_tilt < 1e-4
            and 0.0 <= float(ik.get("position_error") or 99) <= 0.012
        ):
            for tilt in (-0.18, -0.30):
                geo2 = self._geometric_rpy("side", [p["x"], p["y"], p["z"]], tilt_rad=tilt)
                ik2 = self.kin.solve_ik(
                    p["x"], p["y"], p["z"],
                    orientation=rpy_to_rotation(*geo2),
                    initial_joints=initial,
                    use_grasp_orientation=False,
                    orient_xyz=[p["x"], p["y"], p["z"]],
                    pos_tol=pos_tol,
                    rot_tol=rot_tol,
                    quick=quick,
                )
                if ik2.get("reachable"):
                    p["roll"], p["pitch"], p["yaw"] = geo2
                    p["tilt_rad"] = tilt
                    pose["tilt_rad"] = tilt
                    ik = ik2
                    break
        if not ik.get("reachable"):
            return {
                "ok": False,
                "error": "IK unreachable pos_err={:.3f} rot_err={:.3f} mode={}".format(
                    ik.get("position_error", -1), ik.get("orientation_error", -1), mode or "custom"
                ),
                "ik": ik,
                "target": p,
                "hint": self._keep_mode_hint(mode, ik),
            }
        moved = self.robot.move_joints(ik["joints"], max_velocity=max_velocity)
        moved["target"] = p
        moved["ik"] = {
            k: ik[k]
            for k in ("reachable", "position_error", "orientation_error", "joints", "mode")
            if k in ik
        }
        return moved

    def _move_linear_to_pose(self, pose, max_velocity=None, loose_ws=False, pos_tol=None, rot_tol=None):
        """从当前末端直线插值到目标，每步 IK。"""
        motion = self.cfg.motion or {}
        step = float(motion.get("cartesian_step_m", 0.025))
        lin_vel = float(motion.get("cartesian_joint_velocity", 0.15))
        vel = max_velocity if max_velocity is not None else lin_vel
        vel = min(float(vel), lin_vel)

        ee = self._ee_xyz()
        target = [float(pose["x"]), float(pose["y"]), float(pose["z"])]
        if not ee:
            return self._move_to_pose_rpy(
                pose, max_velocity=vel, loose_ws=loose_ws,
                linear=False, pos_tol=pos_tol, rot_tol=rot_tol, quick=True,
            )
        dist = math.sqrt(sum((target[i] - ee[i]) ** 2 for i in range(3)))
        n = max(1, int(math.ceil(dist / max(step, 1e-3))))
        last = None
        for i in range(1, n + 1):
            a = float(i) / float(n)
            wp = dict(pose)
            wp["x"] = ee[0] + a * (target[0] - ee[0])
            wp["y"] = ee[1] + a * (target[1] - ee[1])
            wp["z"] = ee[2] + a * (target[2] - ee[2])
            last = self._move_to_pose_rpy(
                wp, max_velocity=vel, loose_ws=loose_ws,
                linear=False, pos_tol=pos_tol, rot_tol=rot_tol, quick=True,
            )
            if not last.get("ok"):
                last["cartesian_step"] = i
                last["cartesian_steps"] = n
                return last
        last["cartesian_steps"] = n
        last["cartesian_dist_m"] = round(dist, 4)
        return last

    def _ee_xyz(self):
        state = self.robot.get_state()
        ee, _ = self._current_xyz(state)
        return ee

    def _fallback_plan(self, target, objects, mode=None):
        plan = self._geometric_grasp_plan(target, objects, mode=mode)
        plan["fallback"] = True
        return plan

    def _resolve_grasp_mode(self, target, objects, query=None, mode=None):
        """mode 由对话 LLM 传入。缺省时只用已有 label（upright/lying），不再问 VLM 该怎么抓。"""
        mode = str(mode or "").lower().strip()
        if mode == "top":
            mode = "topdown"
        if mode in ("side", "topdown", "y_down"):
            return {"ok": True, "mode": "topdown" if mode == "y_down" else mode, "source": "llm"}
        pose = self._infer_bottle_pose(target)
        if pose == "upright":
            return {"ok": True, "mode": "side", "source": "label"}
        if pose == "lying":
            return {"ok": True, "mode": "topdown", "source": "label"}
        return {
            "ok": False,
            "error": "need mode=side or topdown from the agent (do not ask VLM how to grasp, and do not switch modes after a miss)",
        }

    def plan_grasp(
        self,
        query=None,
        object_id=None,
        refresh=True,
        mode=None,
        x=None,
        y=None,
        z=None,
    ):
        """检测 3D + LLM/VLM 的 mode，运动学生成路点。"""
        objects = []
        scene = None
        if refresh or not self.perception.cached_objects(max_age=3.0):
            scene = self.perception.detect_scene()
            if not scene.get("ok") and not scene.get("objects"):
                if x is None or y is None or z is None:
                    return {
                        "ok": False,
                        "error": scene.get("error") or "detect_scene failed",
                        "scene": scene,
                        "stage": "detect",
                    }
                objects = []
            else:
                objects = self.perception.cached_objects(max_age=5.0) or scene.get("objects") or []
        else:
            objects = self.perception.cached_objects(max_age=3.0)

        target = self.perception.match_object(query=query, object_id=object_id, max_age=5.0)
        if target is None and objects:
            if object_id is not None or query:
                if x is None or y is None or z is None:
                    return {
                        "ok": False,
                        "error": "no object matching query={!r} id={}".format(query, object_id),
                        "objects": objects,
                        "stage": "match",
                    }
            else:
                target = objects[0]
        if target is None and x is not None and y is not None and z is not None:
            target = {
                "id": object_id if object_id is not None else 0,
                "label": query or "object",
                "x": float(x),
                "y": float(y),
                "z": float(z),
                "grasp_part": True,
            }
        if target is None:
            return {"ok": False, "error": "no objects in scene", "stage": "match"}

        target = dict(target)
        if x is not None and y is not None and z is not None:
            target["x"] = float(x)
            target["y"] = float(y)
            target["z"] = float(z)
            target["grasp_part"] = True

        resolved = self._resolve_grasp_mode(target, objects, query=query, mode=mode)
        if not resolved.get("ok"):
            resolved["stage"] = "mode"
            resolved["object"] = target
            return resolved

        out = self._geometric_grasp_plan(target, objects, mode=resolved["mode"])
        if not out.get("ok"):
            out["stage"] = "plan"
            return out
        out["mode_source"] = resolved.get("source")
        if resolved.get("rationale"):
            out["rationale"] = resolved.get("rationale")
        for key in ("approach", "grasp"):
            pose = out[key]
            ok, err = self._check_workspace(pose["x"], pose["y"], pose["z"])
            if not ok:
                return {
                    "ok": False,
                    "error": "{} out of workspace: {}".format(key, err),
                    "plan": out,
                    "stage": "plan",
                }
        out["scene"] = {"ok": True, "count": len(objects)} if scene is None else {
            "ok": scene.get("ok"),
            "count": scene.get("count"),
        }
        if target.get("z_repaired") or not target.get("reliable", True):
            out["warning"] = target.get("view_hint") or "detection z repaired; 3D may be off"
            out["unreliable_target"] = True
        return out

    def _refine_grasp_at_approach(self, plan, query=None):
        """接近点到位后重测抓取部位 3D，保持原 mode 与几何姿态。"""
        from .vlm import match_object

        vcfg = self.cfg.vision_llm or {}
        if not vcfg.get("refine_at_approach", True):
            return {"ok": False, "skipped": True, "reason": "refine_at_approach disabled"}

        settle = float(vcfg.get("refine_settle_s", 0.35))
        if settle > 0:
            cancel_sleep(settle)

        target = plan.get("object") or {}
        oid = target.get("id")
        label = target.get("label") or target.get("class_name")
        part_hint = target.get("part") or (plan.get("grasp_part") or {}).get("part")
        matched = None
        objects = []
        source = "geo_refine"

        if hasattr(self.perception, "propose_grasp_part"):
            part = self.perception.propose_grasp_part(
                query=query or label,
                object_id=oid,
                refresh=True,
                part_hint=part_hint,
                gripper=self._live_gripper(),
            )
            if part.get("ok") and part.get("found"):
                matched = dict(target)
                matched.update({
                    "x": part["x"], "y": part["y"], "z": part["z"],
                    "bbox_xyxy": part.get("bbox_xyxy"),
                    "grasp_part": True,
                    "part": part.get("part") or part_hint,
                    "part_label": part.get("part_label"),
                    "label": part.get("object_label") or matched.get("label") or label,
                })
                objects = self.perception.cached_objects(max_age=5.0) or [matched]
                source = "grasp_part_refine"

        if matched is None:
            scene = self.perception.detect_scene()
            objects = scene.get("objects") or []
            if not objects:
                return {
                    "ok": False,
                    "error": scene.get("error") or "refine detect_scene found no objects",
                    "scene": {"ok": scene.get("ok"), "count": scene.get("count"), "error": scene.get("error")},
                }
            matched = match_object(
                objects,
                query=query or label,
                object_id=oid if oid is not None else None,
            )
            if matched is None and target and hasattr(self.perception, "closest_object"):
                matched = self.perception.closest_object(
                    [target["x"], target["y"], target["z"]],
                    max_age=3.0,
                    max_dist=0.20,
                )
            if matched is None:
                matched = objects[0]

        rebuilt = self._geometric_grasp_plan(
            matched, objects, prior=plan, mode=plan.get("mode"),
        )
        if not rebuilt.get("ok"):
            return {
                "ok": False,
                "error": rebuilt.get("error") or "geo refine missing mode",
                "source": source,
            }
        rebuilt["mode"] = plan.get("mode") or rebuilt.get("mode")
        rebuilt["grasp"]["mode"] = rebuilt["mode"]
        prior = plan.get("grasp") or {}
        yaw_off = float(
            prior.get("yaw_offset")
            or (plan.get("approach") or {}).get("yaw_offset")
            or 0.0
        )
        tilt = float(
            prior.get("tilt_rad")
            or (plan.get("approach") or {}).get("tilt_rad")
            or 0.0
        )
        rebuilt["grasp"]["yaw_offset"] = yaw_off
        rebuilt["grasp"]["tilt_rad"] = tilt
        long_axis = (
            rebuilt["grasp"].get("long_axis_xy")
            or (matched or {}).get("long_axis_xy")
            or prior.get("long_axis_xy")
        )
        rebuilt["grasp"]["long_axis_xy"] = long_axis
        rpy = self._geometric_rpy(
            rebuilt["mode"],
            [rebuilt["grasp"]["x"], rebuilt["grasp"]["y"], rebuilt["grasp"]["z"]],
            yaw_offset=yaw_off,
            tilt_rad=tilt,
            long_axis_xy=long_axis,
        )
        rebuilt["grasp"]["roll"], rebuilt["grasp"]["pitch"], rebuilt["grasp"]["yaw"] = rpy

        max_shift = float(vcfg.get("refine_max_shift_m", 0.08))
        if prior and "x" in prior:
            dx = rebuilt["grasp"]["x"] - float(prior["x"])
            dy = rebuilt["grasp"]["y"] - float(prior["y"])
            dz = rebuilt["grasp"]["z"] - float(prior["z"])
            shift = (dx * dx + dy * dy + dz * dz) ** 0.5
            if shift > max_shift:
                return {
                    "ok": False,
                    "error": "refine shift {:.3f}m > {:.3f}m, keep prior".format(shift, max_shift),
                    "shift_m": round(shift, 4),
                    "source": source,
                }

        ok, err = self._check_workspace(
            rebuilt["grasp"]["x"], rebuilt["grasp"]["y"], rebuilt["grasp"]["z"]
        )
        if not ok:
            return {"ok": False, "error": "geo refine OOW: {}".format(err), "source": source}
        return {
            "ok": True,
            "grasp": rebuilt["grasp"],
            "object": matched,
            "rationale": (
                "refine grasp part 3D"
                if source == "grasp_part_refine"
                else "geo refine from re-detect 3D"
            ),
            "mode": rebuilt["mode"],
            "source": source,
            "scene_count": len(objects),
        }

    def _relax_topdown_approach(self, plan):
        """顶抓接近 IK 失败：内收/降高/换腕偏航/略倾斜，仍从上往下，不改侧抓。"""
        approach = dict(plan.get("approach") or {})
        grasp = dict(plan.get("grasp") or {})
        try:
            ax = float(approach["x"])
            ay = float(approach["y"])
            az = float(approach["z"])
        except Exception:
            return []
        gz = float(grasp.get("z", az - 0.12))
        xy = math.sqrt(ax * ax + ay * ay)
        variants = []

        def add(x, y, z, yaw_offset=0.0, tilt_rad=0.0, tag=""):
            v = dict(approach)
            v.update({
                "x": float(x), "y": float(y), "z": float(z),
                "mode": "topdown",
                "yaw_offset": float(yaw_offset),
                "tilt_rad": float(tilt_rad),
                "variant": tag,
            })
            variants.append(v)

        add(ax, ay, gz + 0.08, 0.0, 0.0, "lower_8cm")
        if xy > 0.22:
            s = max(0.18, xy - 0.05) / xy
            add(ax * s, ay * s, az, 0.0, 0.0, "in_5cm")
            add(ax * s, ay * s, gz + 0.08, 0.0, 0.0, "in_5cm_lower")
            s2 = max(0.18, xy - 0.08) / xy
            add(ax * s2, ay * s2, gz + 0.10, 0.0, 0.0, "in_8cm")
        for yaw in (math.pi / 2.0, -math.pi / 2.0):
            add(ax, ay, az, yaw, 0.0, "yaw")
            if xy > 0.22:
                s = max(0.18, xy - 0.05) / xy
                add(ax * s, ay * s, gz + 0.08, yaw, 0.0, "in_yaw")
        for tilt in (0.35, 0.55):
            add(ax, ay, az, 0.0, tilt, "tilt_{:.0f}deg".format(tilt * 180.0 / math.pi))
            if xy > 0.22:
                s = max(0.18, xy - 0.06) / xy
                add(ax * s, ay * s, gz + 0.08, 0.0, tilt, "in_tilt")
        return variants

    def _relax_side_approach(self, plan):
        """侧抓接近 IK 失败：抬高接近点、夹爪略抬头。不改成顶抓。"""
        approach = dict(plan.get("approach") or {})
        try:
            ax = float(approach["x"])
            ay = float(approach["y"])
            az = float(approach["z"])
        except Exception:
            return []
        variants = []

        def add(x, y, z, tilt_rad=0.0, tag=""):
            v = dict(approach)
            v.update({
                "x": float(x), "y": float(y), "z": float(z),
                "mode": "side",
                "tilt_rad": float(tilt_rad),
                "variant": tag,
            })
            variants.append(v)

        add(ax, ay, az + 0.05, 0.0, "up_5cm")
        add(ax, ay, az + 0.08, -0.18, "up_8cm_pitch")
        for tilt in (-0.18, -0.30):
            add(ax, ay, az, tilt, "pitch_{:.0f}deg".format(tilt * 180.0 / math.pi))
        xy = math.sqrt(ax * ax + ay * ay)
        if xy > 0.25:
            s = max(0.20, xy - 0.04) / xy
            add(ax * s, ay * s, az + 0.05, -0.18, "closer_up")
        return variants

    def _execute_vlm_plan(self, plan, max_velocity=None, query=None):
        """approach（关节）→ 重测 3D → grasp（直线）→ close → lift。"""
        plan = self._normalize_plan_mode(plan)
        if not plan.get("ok"):
            plan["stage"] = "plan"
            return plan
        vel = max_velocity
        if vel is None:
            vel = float(self.cfg.motion.get("default_joint_velocity", 0.5))
        open_w = float(plan.get("gripper_open", 0.06))
        open_w = max(0.0, min(float(self.cfg.gripper.get("max", 0.07)), open_w))
        pos_a, rot_a = self._ik_tols("approach")
        pos_g, rot_g = self._ik_tols("grasp")

        self.robot.set_gripper(open_w, wait=False)
        time.sleep(0.25)

        approach = self._move_to_pose_rpy(
            plan["approach"], max_velocity=vel, pos_tol=pos_a, rot_tol=rot_a,
        )
        if not approach.get("ok") and (plan.get("mode") or "") in ("top", "topdown"):
            for variant in self._relax_topdown_approach(plan):
                print("[grasp] retry topdown approach {}".format(variant.get("variant")))
                trial = self._move_to_pose_rpy(
                    variant, max_velocity=vel, pos_tol=pos_a, rot_tol=rot_a,
                )
                if trial.get("ok"):
                    approach = trial
                    plan = dict(plan)
                    plan["approach"] = variant
                    grasp_pose = dict(plan.get("grasp") or {})
                    grasp_pose["mode"] = "topdown"
                    grasp_pose["yaw_offset"] = variant.get("yaw_offset", 0.0)
                    grasp_pose["tilt_rad"] = variant.get("tilt_rad", 0.0)
                    plan["grasp"] = grasp_pose
                    plan["mode"] = "topdown"
                    break
                approach = trial
        if not approach.get("ok") and (plan.get("mode") or "") == "side":
            for variant in self._relax_side_approach(plan):
                print("[grasp] retry side approach {}".format(variant.get("variant")))
                trial = self._move_to_pose_rpy(
                    variant, max_velocity=vel, pos_tol=pos_a, rot_tol=rot_a,
                )
                if trial.get("ok"):
                    approach = trial
                    plan = dict(plan)
                    plan["approach"] = variant
                    grasp_pose = dict(plan.get("grasp") or {})
                    grasp_pose["mode"] = "side"
                    grasp_pose["tilt_rad"] = variant.get("tilt_rad", 0.0)
                    plan["grasp"] = grasp_pose
                    break
                approach = trial
        if not approach.get("ok"):
            approach["stage"] = "approach"
            approach["hint"] = self._keep_mode_hint(plan.get("mode"), approach.get("ik"))
            return approach

        approach_tilt = (approach.get("target") or {}).get("tilt_rad")
        if approach_tilt:
            plan = dict(plan)
            plan["approach"] = dict(plan.get("approach") or {})
            plan["grasp"] = dict(plan.get("grasp") or {})
            plan["approach"]["tilt_rad"] = approach_tilt
            plan["grasp"]["tilt_rad"] = approach_tilt

        prior_grasp = dict(plan.get("grasp") or {})
        refine = self._refine_grasp_at_approach(plan, query=query)
        if refine.get("ok"):
            plan = dict(plan)
            plan["grasp"] = refine["grasp"]
            if refine.get("object"):
                plan["object"] = refine["object"]
            if refine.get("mode"):
                plan["mode"] = refine["mode"]
                plan["grasp"]["mode"] = refine["mode"]
            if approach_tilt:
                plan["grasp"]["tilt_rad"] = approach_tilt
            print(
                "[grasp] refined at approach via {}: "
                "grasp=({:.3f},{:.3f},{:.3f}) {}".format(
                    refine.get("source"),
                    plan["grasp"]["x"], plan["grasp"]["y"], plan["grasp"]["z"],
                    refine.get("rationale") or "",
                )
            )
        else:
            print(
                "[grasp] refine skipped/failed, using prior grasp: {}".format(
                    refine.get("error") or refine.get("reason") or refine
                )
            )

        grasp = self._move_to_pose_rpy(
            plan["grasp"],
            max_velocity=vel,
            linear=True,
            pos_tol=pos_g,
            rot_tol=rot_g,
        )
        if not grasp.get("ok"):
            grasp["stage"] = "grasp_move"
            grasp["approach"] = approach.get("target")
            grasp["refine"] = {
                "ok": refine.get("ok"),
                "error": refine.get("error"),
                "source": refine.get("source"),
            }
            grasp["hint"] = self._keep_mode_hint(plan.get("mode"), grasp.get("ik"))
            return grasp

        self.robot.close_gripper(wait=False)
        time.sleep(0.6)
        state = self.robot.get_state()
        est = self.estimate_holding(state)
        success = bool(est.get("holding"))
        lift_moved = None
        if success:
            g = plan["grasp"]
            lift_z = float(plan.get("lift_z", 0.08))
            lift_pose = dict(g)
            lift_pose["z"] = float(g["z"]) + max(0.0, lift_z)
            z_ceil = float((self.cfg.workspace or {}).get("z_ceil", 0.45))
            lift_pose["z"] = min(lift_pose["z"], z_ceil)
            self._persist_grasp([g["x"], g["y"], g["z"]])
            lift_moved = self._move_to_pose_rpy(
                lift_pose, max_velocity=vel, pos_tol=pos_a, rot_tol=rot_a,
            )
            if not lift_moved.get("ok"):
                lift_moved = {"ok": False, "error": lift_moved.get("error"), "skipped": False}

        out = {
            "ok": success,
            "message": "grasp success" if success else "grasp failed: {}".format(est.get("reason")),
            "holding": est,
            "approach": approach.get("target"),
            "grasp_xyz": grasp.get("target"),
            "prior_grasp": prior_grasp,
            "refine": {
                "ok": refine.get("ok"),
                "source": refine.get("source"),
                "rationale": refine.get("rationale"),
                "error": refine.get("error"),
                "object": refine.get("object"),
            },
            "lift": lift_moved,
            "stage": "done",
            "object": plan.get("object"),
            "rationale": plan.get("rationale"),
            "mode": plan.get("mode"),
        }
        if not success:
            out["hint"] = self._keep_mode_hint(plan.get("mode"), out.get("ik"))
        return out

    def grasp_object(
        self,
        query=None,
        object_id=None,
        search=True,
        max_velocity=None,
        near_xyz=None,
        mode=None,
        x=None,
        y=None,
        z=None,
    ):
        """检测 3D → 抓取。YOLO 模式：几何 grasp_object_at，不调 VLM。"""
        if not self.cfg.use_vlm():
            extra = {"source": "yolo"}
            if near_xyz is not None:
                extra["redirected_from"] = "grasp_object_at"
                extra["near_xyz"] = [float(v) for v in near_xyz[:3]]
            xyz_given = x is not None and y is not None and z is not None
            if xyz_given:
                result = self.grasp_object_at(x, y, z, max_velocity=max_velocity)
            elif near_xyz is not None:
                result = self.grasp_object_at(
                    near_xyz[0], near_xyz[1], near_xyz[2], max_velocity=max_velocity
                )
            else:
                result = self.grasp_detected_bottle(
                    max_velocity=max_velocity, search=search
                )
            result.update(extra)
            return result
        vcfg = self.cfg.vision_llm or {}
        max_attempts = int(vcfg.get("max_grasp_attempts", 2))
        attempts = []
        found_at = None
        extra = {}
        if near_xyz is not None:
            extra["redirected_from"] = "grasp_object_at"
            extra["near_xyz"] = [float(v) for v in near_xyz[:3]]
        if mode:
            extra["requested_mode"] = str(mode)

        xyz_given = x is not None and y is not None and z is not None
        if (not xyz_given) and hasattr(self.perception, "propose_grasp_part"):
            part = self.perception.propose_grasp_part(
                query=query, object_id=object_id, refresh=True,
                gripper=self._live_gripper(),
            )
            extra["grasp_part"] = {
                "ok": part.get("ok"),
                "found": part.get("found"),
                "part": part.get("part"),
                "part_label": part.get("part_label"),
                "bbox_xyxy": part.get("bbox_xyxy"),
                "x": part.get("x"),
                "y": part.get("y"),
                "z": part.get("z"),
                "why": part.get("why"),
                "thickness_est_m": part.get("thickness_est_m"),
                "fit": part.get("fit"),
                "gripper": part.get("gripper"),
                "error": part.get("error") or part.get("reason"),
            }
            if part.get("ok") and part.get("found"):
                x, y, z = part["x"], part["y"], part["z"]
                xyz_given = True
                if part.get("object_id") is not None:
                    object_id = part.get("object_id")
            elif search and not (part.get("ok") and part.get("found")):
                found = self.search_objects(query=query, max_velocity=max_velocity)
                extra["search"] = {
                    "ok": found.get("ok"),
                    "found": found.get("found"),
                    "pose": found.get("pose"),
                    "tried": found.get("tried"),
                }
                if found.get("ok"):
                    matched_found = found.get("object")
                    found_at = found.get("pose")
                    object_id = matched_found.get("id") if matched_found else object_id
                    part = self.perception.propose_grasp_part(
                        query=query, object_id=object_id, refresh=True,
                        gripper=self._live_gripper(),
                    )
                    extra["grasp_part"] = {
                        "ok": part.get("ok"),
                        "found": part.get("found"),
                        "part": part.get("part"),
                        "part_label": part.get("part_label"),
                        "bbox_xyxy": part.get("bbox_xyxy"),
                        "x": part.get("x"),
                        "y": part.get("y"),
                        "z": part.get("z"),
                        "why": part.get("why"),
                        "thickness_est_m": part.get("thickness_est_m"),
                        "fit": part.get("fit"),
                        "gripper": part.get("gripper"),
                        "error": part.get("error") or part.get("reason"),
                    }
                    if part.get("ok") and part.get("found"):
                        x, y, z = part["x"], part["y"], part["z"]
                        xyz_given = True
                elif not found.get("ok"):
                    found["stage"] = "search"
                    found.update(extra)
                    return found

        objects = self.perception.cached_objects(max_age=2.5) if hasattr(self.perception, "cached_objects") else []
        matched = None
        if near_xyz is not None and hasattr(self.perception, "closest_object"):
            matched = self.perception.closest_object(near_xyz, max_age=3.0, max_dist=0.25)
            if matched:
                object_id = matched.get("id")
        if objects and matched is None:
            matched = self.perception.match_object(query=query, object_id=object_id, max_age=2.5)

        # xy 出工作空间才换观察位；部位 xyz 已给定则不再扫视
        need_better_view = bool((not xyz_given) and matched and matched.get("reliable") is False)
        if need_better_view:
            print(
                "[grasp] target xy unreliable, searching better view (z_repaired={})".format(
                    matched.get("z_repaired")
                )
            )
            matched = None
            search = True

        already_searched = "search" in extra
        if (not xyz_given) and (not already_searched) and matched is None and search:
            found = self.search_objects(query=query, max_velocity=max_velocity)
            extra["search"] = {
                "ok": found.get("ok"),
                "found": found.get("found"),
                "pose": found.get("pose"),
                "tried": found.get("tried"),
            }
            if not found.get("ok"):
                found["stage"] = "search"
                return found
            matched = found.get("object")
            found_at = found.get("pose")
            object_id = matched.get("id") if matched else object_id
        elif (not xyz_given) and matched is None:
            scene = self.perception.detect_scene()
            extra["scene"] = {"ok": scene.get("ok"), "count": scene.get("count")}
            if near_xyz is not None and hasattr(self.perception, "closest_object"):
                matched = self.perception.closest_object(near_xyz, max_age=3.0, max_dist=0.35)
            if matched is None:
                matched = self.perception.match_object(query=query, object_id=object_id, max_age=3.0)
            if matched is None:
                return {
                    "ok": False,
                    "error": "no object matching query={!r}".format(query),
                    "scene": scene,
                    "stage": "detect",
                }
            object_id = matched.get("id")

        last = None
        for i in range(max(1, max_attempts)):
            raise_if_cancelled()
            refresh = i > 0 or not self.perception.cached_objects(max_age=2.0)
            plan = self.plan_grasp(
                query=query,
                object_id=object_id,
                refresh=refresh,
                mode=mode,
                x=x,
                y=y,
                z=z,
            )
            plan_summary = {
                "attempt": i + 1,
                "ok": plan.get("ok"),
                "error": plan.get("error"),
                "rationale": plan.get("rationale"),
                "mode": plan.get("mode"),
                "fallback": plan.get("fallback"),
            }
            if not plan.get("ok"):
                attempts.append(plan_summary)
                last = plan
                continue
            if extra.get("grasp_part"):
                plan["grasp_part"] = extra["grasp_part"]
                if plan.get("object"):
                    plan["object"] = dict(plan["object"])
                    plan["object"]["grasp_part"] = True
                    plan["object"]["part"] = extra["grasp_part"].get("part")
                    plan["object"]["part_label"] = extra["grasp_part"].get("part_label")
            if plan.get("object"):
                object_id = plan["object"].get("id", object_id)
            executed = self._execute_vlm_plan(plan, max_velocity=max_velocity, query=query)
            plan_summary["execute_ok"] = executed.get("ok")
            plan_summary["stage"] = executed.get("stage")
            attempts.append(plan_summary)
            last = executed
            last["plan"] = {
                "approach": plan.get("approach"),
                "grasp": plan.get("grasp"),
                "gripper_open": plan.get("gripper_open"),
                "lift_z": plan.get("lift_z"),
                "rationale": plan.get("rationale"),
                "mode": plan.get("mode"),
                "fallback": plan.get("fallback"),
            }
            last["object"] = plan.get("object") or matched
            last["attempts"] = attempts
            if found_at:
                last["found_at"] = found_at
            last.update(extra)
            if executed.get("ok"):
                return last
            if i + 1 < max_attempts and plan.get("approach"):
                self.robot.open_gripper(wait=False)
                self._move_to_pose_rpy(plan["approach"], max_velocity=max_velocity)
                if hasattr(self.perception, "clear_objects"):
                    self.perception.clear_objects()

        if last is None:
            last = {"ok": False, "error": "grasp not attempted", "stage": "grasp"}
        last["attempts"] = attempts
        last.update(extra)
        if not last.get("ok") and not last.get("hint"):
            last["hint"] = self._keep_mode_hint(
                last.get("mode") or extra.get("requested_mode") or mode,
                last.get("ik"),
            )
        return last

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
        if wait_bottles and wait_bottles > 0:
            if self.cfg.use_vlm() and hasattr(self.perception, "detect_scene"):
                self.perception.detect_scene(wait=float(wait_bottles))
            elif hasattr(self.perception, "detect_bottles"):
                self.perception.detect_bottles(wait=float(wait_bottles))
        bottles = []
        if self.cfg.use_vlm() and hasattr(self.perception, "cached_objects"):
            bottles = self.perception.cached_objects(max_age=2.5)
        if not bottles and hasattr(self.perception, "cached_bottles"):
            bottles = self.perception.cached_bottles(max_age=2.5)
        elif not bottles and hasattr(self.perception, "best_bottle"):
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
                "label": bottle.get("label") or bottle.get("class_name"),
            }
        ee_pub = [round(v, 4) for v in ee] if ee else None
        pubs = []
        for b in bottles:
            pubs.append({
                "x": round(float(b["x"]), 4),
                "y": round(float(b["y"]), 4),
                "z": round(float(b["z"]), 4),
                "confidence": round(float(b.get("confidence", 0.0)), 3),
                "label": b.get("label") or b.get("class_name"),
                "id": b.get("id"),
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

        # 指令全开但开度没到位：常见于中途取消/插值未完成，不能当成夹着
        if cmd is not None and float(cmd) <= 0.01 and g > empty_closed:
            votes.append("close_stalled")
        if effort >= effort_min:
            votes.append("effort")

        if votes:
            return _pack(
                True,
                "high" if ("bottle_at_ee" in votes or len(votes) >= 2) else "medium",
                ",".join(votes) + " (no 3D bottle at gripper; likely held/occluded)",
            )
        if cmd is not None and float(cmd) >= 0.06 and g < open_pos:
            return _pack(
                False, "high",
                "open cmd not reached (gripper {:.3f} vs cmd {}, empty)".format(g, cmd),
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
        if holding:
            hint = (
                "夹着物体。用户要递过来用 grasp_and_handover（跳过搜索）或 handover_to_hand。"
            )
        elif self.cfg.use_vlm():
            hint = (
                "没夹着。桌上有物体时用 propose_grasp_part / grasp_object；要瓶子也可用 grasp_and_handover。"
            )
        else:
            hint = (
                "没夹着。用 detect_bottles 或 search_bottle 找瓶，再 grasp_detected_bottle。"
                "禁止 detect_scene / propose_grasp_part / ask_vlm。"
            )
        return {
            "ok": bool(state.get("ok")),
            "connected": state.get("connected"),
            "joints": state.get("joints"),
            "gripper": est.get("gripper"),
            "gripper_effort": est.get("gripper_effort"),
            "ee_xyz": est.get("ee_xyz"),
            "bottles": est.get("bottles") or [],
            "objects": est.get("bottles") or [],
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
                "若用户说没夹着，以用户为准去桌上抓。"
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
            raise_if_cancelled()
            if not moved.get("ok"):
                return {"ok": False, "error": "failed to move to {}".format(pose), "move": moved}

        if hasattr(self.perception, "clear_hands"):
            self.perception.clear_hands()

        deadline = time.time() + timeout
        last_reset = time.time()
        last_det = None
        while time.time() < deadline:
            raise_if_cancelled()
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
            cancel_sleep(0.15)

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
