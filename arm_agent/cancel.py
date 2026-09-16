#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Ctrl+C 取消当前 Agent 任务，不把 rospy 节点一起关掉。"""
import os
import signal
import threading
import time

_flag = threading.Event()
_presses = 0
_installed = False


class Cancelled(BaseException):
    """用户按了 Ctrl+C。故意不是 Exception，避免被 tools.call 吃掉后 LLM 继续跑。"""


def requested():
    return _flag.is_set()


def raise_if_cancelled():
    if _flag.is_set():
        raise Cancelled("cancelled by Ctrl+C")


def clear():
    global _presses
    _flag.clear()
    _presses = 0


def request():
    _flag.set()


def sleep(seconds):
    """可被 Ctrl+C 打断的 sleep。"""
    end = time.time() + max(0.0, float(seconds))
    while True:
        raise_if_cancelled()
        left = end - time.time()
        if left <= 0:
            return
        time.sleep(min(0.1, left))


def _handler(signum, frame):
    global _presses
    _presses += 1
    _flag.set()
    if _presses >= 2:
        print("\nExiting.")
        os._exit(130)
    raise KeyboardInterrupt


def install():
    """接管 SIGINT：第一次取消当前任务，卡住时再按一次直接退出。"""
    global _installed
    signal.signal(signal.SIGINT, _handler)
    _installed = True
    return True
