#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""命令行入口：list-tools / chat / call。"""
import argparse
import json
import sys


def cmd_list_tools(_args):
    from arm_agent.tools import TOOL_SPECS

    print("ArmAgent 工具目录（供 LLM function calling）\n")
    for spec in TOOL_SPECS:
        fn = spec["function"]
        params = fn.get("parameters", {}).get("properties", {})
        req = fn.get("parameters", {}).get("required", [])
        print("## {}".format(fn["name"]))
        print(fn["description"])
        if params:
            for k, v in params.items():
                mark = "*" if k in req else " "
                print("  [{}] {}: {}  {}".format(mark, k, v.get("type"), v.get("description", "")))
        print("")
    print("共 {} 个工具".format(len(TOOL_SPECS)))


def cmd_chat(args):
    from arm_agent.runtime import create_runtime
    from arm_agent.agent import ArmAgent
    from arm_agent.cancel import Cancelled, clear, install

    try:
        import readline  # noqa: F401  GNU readline：退格按显示列宽，中文 prompt 会让开头删不掉
    except ImportError:
        pass

    install()
    try:
        rt = create_runtime(config_path=args.config, mock=args.mock)
        print("Reading robot state and bottle positions...")
        world = rt.skills.world_snapshot(wait_bottles=2.5)
    except (KeyboardInterrupt, Cancelled):
        print("\nCancelled.")
        return
    print("holding_bottle={}  ee_to_bottle_m={}  reason={}".format(
        world.get("holding_bottle"),
        world.get("ee_to_bottle_m"),
        world.get("holding_reason"),
    ))
    agent = ArmAgent(rt, world=world)
    mode = "MOCK" if args.mock else "REAL"
    print("ArmAgent [{}]. Type a task, quit to exit.".format(mode))
    print("Ctrl+C cancels the current task; Ctrl+C at the prompt exits.")
    while True:
        clear()
        try:
            # ASCII prompt：中文「你>」在 readline 里宽度算错，开头几个字符删不掉
            text = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text:
            continue
        if text.lower() in ("q", "quit", "exit"):
            break
        try:
            reply = agent.step_user(text)
        except (KeyboardInterrupt, Cancelled):
            print("\nCancelled. Ctrl+C again to exit.")
            continue
        except Exception as e:
            print("\nAgent error: {}".format(e))
            continue
        print("\nAgent> {}".format(reply))


def cmd_call(args):
    from arm_agent.runtime import create_runtime
    from arm_agent.tools import ToolDispatcher

    rt = create_runtime(config_path=args.config, mock=args.mock)
    disp = ToolDispatcher(rt)
    kwargs = json.loads(args.args or "{}")
    result = disp.call(args.name, kwargs)
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))


def cmd_view_cameras(args):
    from arm_agent.view_cameras import run

    window = None
    if args.window:
        window = True
    elif args.no_window:
        window = False
    run(host=args.host, port=args.port, window=window)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Piper ArmAgent")
    parser.add_argument("--config", default=None, help="config.yaml 路径")
    parser.add_argument("--mock", action="store_true", help="不连 ROS，用假数据调试工具")
    sub = parser.add_subparsers(dest="cmd")

    p_list = sub.add_parser("list-tools", help="打印 LLM 工具目录")
    p_list.set_defaults(func=cmd_list_tools)

    p_chat = sub.add_parser("chat", help="和 Agent 对话（需 LLM API Key）")
    p_chat.set_defaults(func=cmd_chat)

    p_call = sub.add_parser("call", help="直接调用一个工具")
    p_call.add_argument("name")
    p_call.add_argument("--args", default="{}", help='JSON 参数，例如 \'{"name":"watch"}\'')
    p_call.set_defaults(func=cmd_call)

    p_view = sub.add_parser("view-cameras", help="浏览器看两路相机和 YOLO 画框")
    p_view.add_argument("--host", default="0.0.0.0")
    p_view.add_argument("--port", type=int, default=8765)
    p_view.add_argument("--window", action="store_true", help="强制开 OpenCV 窗口")
    p_view.add_argument("--no-window", action="store_true", help="只开浏览器流")
    p_view.set_defaults(func=cmd_view_cameras)

    args = parser.parse_args(argv)
    if not args.cmd:
        parser.print_help()
        return 1
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
