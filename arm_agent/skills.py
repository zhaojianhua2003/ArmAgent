#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""高层技能：接近、抓取、扫视搜索。流程对齐 graspflow planner_flow。"""
import math
import time

from .kinematics import calculate_approach_position, calculate_approach_position_to_hand


class Skills:
    def __init__(self, robot, kinematics, perception, cfg):
        self.robot = robot
        self.kin = kinematics
        self.perception = perception
        self.cfg = cfg
        self._last_grasp_xyz = None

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

    def _move_to_xyz(
        self,
        x, y, z,
        distance=None,
        max_velocity=None,
        clip_z=True,
        loose_ws=False,
        orient=None,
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
        # 姿态按物体径向算，不要用后退后的接近点（planner_flow 同样用 target_position）
        ik = self.kin.solve_ik(
            pos[0], pos[1], pos[2],
            initial_joints=initial,
            orient_xyz=orient_xyz,
        )
        if not ik.get("reachable"):
            return {
                "ok": False,
                "error": "IK unreachable pos_err={:.3f} rot_err={:.3f}".format(
                    ik.get("position_error", -1), ik.get("orientation_error", -1)
                ),
                "ik": ik,
            }
        moved = self.robot.move_joints(ik["joints"], max_velocity=max_velocity)
        moved["target_xyz"] = pos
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
        """接近 -> 前探 -> 闭合夹爪 -> 检查是否抓住。"""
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

        self.robot.close_gripper(wait=False)
        time.sleep(0.6)
        state = self.robot.get_state()
        gripper = float(state.get("gripper", 0.0))
        gmin = float(self.cfg.gripper.get("grasp_success_min", 0.015))
        success = gripper > gmin
        if success:
            self._last_grasp_xyz = list(grasp.get("target_xyz") or [x, y, z])
        return {
            "ok": success,
            "message": "grasp success" if success else "grasp failed (gripper too closed, maybe empty)",
            "gripper": gripper,
            "approach": approach.get("target_xyz"),
            "grasp_xyz": grasp.get("target_xyz"),
            "stage": "done",
        }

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

    def _gripper_looks_holding(self, gripper):
        gmin = float(self.cfg.gripper.get("grasp_success_min", 0.015))
        gmax = float(self.cfg.gripper.get("hold_max", 0.055))
        return gmin < float(gripper) <= gmax

    def _has_bottle(self):
        """本次会话成功抓过，且夹爪开度仍像夹着东西。半开夹爪本身不能当已抓到瓶子。"""
        state = self.robot.get_state()
        if not state.get("ok"):
            return False, state
        if self._last_grasp_xyz is None:
            return False, state
        g = float(state.get("gripper", 0.0))
        return self._gripper_looks_holding(g), state

    def holding_status(self, state=None):
        """给 LLM 看的持瓶状态：没抓过就明确说空。"""
        if state is None:
            state = self.robot.get_state()
        g = float(state.get("gripper", 0.0)) if state else 0.0
        grasped = self._last_grasp_xyz is not None
        holding = bool(grasped and self._gripper_looks_holding(g))
        out = {
            "holding_bottle": holding,
            "grasped_this_session": grasped,
            "gripper": g,
        }
        if not grasped:
            out["holding_hint"] = (
                "本次尚未抓取。夹爪半开不等于手里有瓶子。"
                "用户要瓶子请用 grasp_and_handover，不要 handover_to_hand。"
            )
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
        self._last_grasp_xyz = None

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
        """抓瓶子再递到人手。对齐 planner_flow DETECTING → GRASPING → HAND_* → DELIVERING。"""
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
