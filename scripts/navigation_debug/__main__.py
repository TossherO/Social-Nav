"""Triage one recorded RViz goal or Agent task without starting navigation."""
import argparse
import json
from pathlib import Path
import sys

from .agent_logs import analyze_agent
from .bag_probe import probe_bag
from .recordings import list_recordings, number, read_object, recorded_path, resolve_input
from .runtime_logs import analyze_run
from .safety_frame import fields, safety_frame


def goal_report(index):
    value = read_object(index)
    meta = value["metadata"]
    goal = meta["goal"]
    scene = meta.get("scene_evidence") or {}
    starts = [(meta.get("initial_localization") or {}).get("stamp_s"),
              (meta.get("selected_pose") or {}).get("stamp_s"),
              (scene.get("first") or {}).get("control_stamp_s")]
    ends = [(meta.get("stop_evidence") or {}).get("stamp_s"),
            (meta.get("final_navigation") or {}).get("stamp_s"),
            (scene.get("last") or {}).get("control_stamp_s")]
    start = min((n for n in starts if number(n)), default=None)
    end = max((n for n in ends if number(n)), default=None)
    return dict(index=str(index), recording_status=value.get("status"), external=value.get("external"),
                target=fields(goal, ("task_id", "request_id", "goal_revision", "frame_id", "goal", "source")),
                **fields(meta, ("scope", "goal_dispatched", "goal_accepted", "end_reason", "map_snapshot_id",
                                "stop_evidence_status", "map", "static_map", "archive_status")),
                source_span_s=[start, end], scenes=scene.get("count"))


def capture_report(rec):
    data = read_object(rec.capture)
    present = bool(rec.bag and rec.bag.is_file())
    size = rec.bag.stat().st_size if present else None
    return dict(file=str(rec.capture) if rec.capture and rec.capture.is_file() else None,
                bag=str(rec.bag) if rec.bag else None, bag_available=present, bytes_now=size,
                size_matches_report=(size == data["size_bytes"] if present and number(data.get("size_bytes")) else None),
                **fields(data, ("status", "complete", "bag_closed_and_index_readable",
                                "recording_warnings", "bag_info", "validation_scope")))


def available_runs(rec):
    runs = []
    if rec.run:
        runs.append(rec.run)
    if rec.demo:
        for key, name in read_object(rec.demo).items():
            if key == "source_observation" or key.endswith("_runtime"):
                p = recorded_path(rec.demo.parent, name)
                if p:
                    runs.append(p if p.name == "run" else p / "run")
    return [{"path": str(p), "available": p.is_dir()} for p in dict.fromkeys(runs)]


def diagnose(rec, args):
    report = dict(kind=rec.kind, entry=str(rec.entry), gaps=[])
    if rec.warning:
        report["gaps"].append(rec.warning)
    if rec.kind != "runtime":
        capture = report["capture"] = capture_report(rec)
        if not capture["bag_available"]:
            report["gaps"].append("传感器 bag 缺失，可继续检查现存会话日志。")
        if capture["size_matches_report"] is False:
            report["gaps"].append("当前 bag 字节数与采集报告冲突，历史校验结果不能证明当前文件完整。")
    goal = None
    if rec.kind == "goal":
        goal = report["goal"] = goal_report(rec.entry)
    probe = args.bag_index or args.bag_offset is not None
    if probe or (rec.kind == "bag" and
                 (not capture.get("bag_info") or capture["size_matches_report"] is False)):
        if rec.kind == "runtime":
            raise ValueError("请给出 bag 或录包索引，单独的 run 没有指定传感器录包")
        if rec.bag and rec.bag.is_file():
            lo, hi = args.bag_offset or (None, None)
            report["bag_probe"] = probe_bag(rec.bag, start=lo, end=hi, topics=tuple(args.topic),
                                            relative=args.bag_offset is not None)
        if probe:
            return report
    if rec.kind == "bag":
        report["gaps"].append("只有传感器录包，未关联到选点索引或 Agent 会话。")
    if rec.kind == "agent":
        if rec.agent and (rec.agent / "session.sqlite").is_file():
            report["agent"] = analyze_agent(rec.agent, recording=rec.marker or rec.capture or rec.bag, limit=args.limit)
        else:
            report["gaps"].append("缺少 Agent session.sqlite。")
    runs = available_runs(rec)
    if runs:
        report["runtime_sources"] = runs
    run = rec.run
    if args.run:
        run = args.run.expanduser().resolve(strict=True)
        if (run / "run").is_dir():
            run = run / "run"
        if not (run.is_dir() and (run / "control.jsonl").is_file()):
            raise ValueError("--run 应指向保存 control.jsonl 的运行目录或其父会话")
        if rec.run and rec.run.is_dir() and not run.samefile(rec.run):
            raise ValueError("--run 与录制索引中的已有运行目录冲突")
        if rec.kind != "goal" and not args.source_window:
            raise ValueError("请用 --source-window 指明这段录制对应的运行时源时间，或单独检查该 run")
    if run is None or not run.is_dir():
        if rec.kind in ("goal", "agent"):
            report["gaps"].append("未分析导航运行日志。可用 --run 和 --source-window 指定对应楼层及源时间段。")
        if args.safety_sequence is not None or args.source_window:
            raise ValueError("没有对应的 run，无法检查指定的安全帧或运行时源时间段")
        return report
    request_id = revision = None
    start, end = args.source_window or (None, None)
    if goal:
        request_id = goal["target"].get("request_id")
        revision = goal["target"].get("goal_revision")
        lo, hi = goal["source_span_s"]
        if goal.get("goal_dispatched") is False or (not request_id and revision is None):
            report["gaps"].append("目标未下发或缺少目标身份，未将同会话的控制记录归给本段。")
            return report
        # Only use complete observed bounds as a source-time window. Without
        # both ends, request identity can still select provable target events.
        if lo is not None and hi is not None:
            start = max(start, lo) if start is not None else lo
            end = min(end, hi) if end is not None else hi
        if start is not None and end is not None and start > end:
            raise ValueError("源时间窗与该目标记录的时间范围没有交集")
    selection = dict(start=start, end=end, request_id=request_id, revision=revision)
    if args.safety_sequence is not None:
        report["safety_frame"] = safety_frame(run, args.safety_sequence, **selection)
    else:
        report["runtime"] = analyze_run(run, limit=args.limit, **selection)
    return report


def render(report):
    if "recordings" in report or "selection_required" in report:
        if "selection_required" in report:
            return "包含多段录制，请选一条索引重新运行。\n" + "\n".join(report["selection_required"])
        return "\n".join(f"{r['recorded_at']}  {r['status']}  {r['path']}" for r in report["recordings"]) or "未找到录制。"
    lines = [f"{report['kind']}  {report['entry']}"]
    capture = report.get("capture", {})
    if capture:
        info = capture.get("bag_info") or {}
        duration = info.get("duration_s")
        lines.append(f"录包  {capture.get('status', '无采集报告')}  文件可用={capture['bag_available']}  "
                     f"时长={round(duration, 2) if number(duration) else '未知'} s  消息={info.get('messages', '未知')}")
    if "goal" in report:
        goal = report["goal"]
        lines.append(f"选点  修订 {goal['target'].get('goal_revision')}  {goal['target'].get('goal')}  "
                     f"结束={goal.get('end_reason')}  停稳证据={goal.get('stop_evidence_status')}  源时间={goal['source_span_s']}")
    if "runtime" in report:
        run = report["runtime"]
        for name, stage in run["stages"].items():
            counts = "、".join(f"{k}={v}" for k, v in stage["category_counts"].items())
            lines.append(f"{name}  {stage['selected_rows']} 条  {counts}")
            for group in stage["groups"][:2]:
                first = group["first"]
                seq = f"  sequence={first['sequence_id']}" if "sequence_id" in first else ""
                lines.append(f"  {group['reason'] or group['category']} × {group['count']}  "
                             f"{group['scope']}  {stage['file']}:{first['line']}{seq}")
            for span in stage.get("zero_wire_segments", [])[:2]:
                lines.append(f"  连续写零 {span['duration_s']:.3f} s，共 {span['writes']} 次  "
                             f"{stage['file']}:{span['first']['line']}–{span['last']['line']}")
        if run["gaps"]:
            lines.append("运行记录缺项（详见 --json）  " + "、".join(dict.fromkeys(g["kind"] for g in run["gaps"])))
    if "agent" in report:
        agent = report["agent"]
        lines.append(f"Agent  {agent['session']}  录制匹配={agent['recording_selection']['status']}")
        for task in agent["tasks"]:
            lines.append(f"  修订 {task['revision']}  {task['scope']}  任务={task['status']}  "
                         f"子任务=" + "、".join(str(g.get("status")) for g in task["goals"]))
            for name, signals in task["signals"].items():
                if signals["recent"]:
                    last = signals["recent"][-1]
                    lines.append(f"  {name} × {signals['count']}  events.seq={last.get('seq')}  "
                                 f"{last.get('kind')} {last.get('reason') or last.get('tool') or ''}")
        for issue in agent["issues"]:
            lines.append(f"  {issue['code']}")
    for name in ("safety_frame", "bag_probe", "runtime_sources"):
        if name in report:
            lines.append(json.dumps(report[name], ensure_ascii=False))
    lines.extend(report["gaps"])
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description="离线定位一次选点导航或 Agent 录包中的异常。")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("input", nargs="?", help="bag、分段索引、Agent 会话、演示或运行目录")
    inputs.add_argument("--latest", choices=("goal", "agent"), help="最近一条已保存的录制索引")
    inputs.add_argument("--list", choices=("goal", "agent"), help="按时间列出录制索引")
    parser.add_argument("--run", type=Path, help="与本段录制对应的导航运行目录")
    parser.add_argument("--source-window", type=float, nargs=2, metavar=("START", "END"),
                        help="运行时日志的绝对源时间秒，仅筛选导航日志")
    probes = parser.add_mutually_exclusive_group()
    probes.add_argument("--bag-index", action="store_true", help="只读取 ROS1 bag 索引")
    probes.add_argument("--bag-offset", type=float, nargs=2, metavar=("START", "END"),
                        help="只查相对首条 bag 记录的时间段（秒，最长 30 秒）")
    probes.add_argument("--safety-sequence", type=int, help="只追溯指定安全帧及其控制包、冻结地图和写串口记录")
    parser.add_argument("--topic", action="append", default=[], help="--bag-offset 的话题，可重复")
    parser.add_argument("--limit", type=int, default=6, help="每类展示的证据组数，1～50")
    parser.add_argument("--json", action="store_true", help="输出可供 Codex 读取的结构化报告")
    args = parser.parse_args(argv)
    if not 1 <= args.limit <= 50:
        parser.error("--limit 须为 1～50")
    if args.topic and not args.bag_offset:
        parser.error("--topic 需与 --bag-offset 同用")
    if args.safety_sequence is not None and args.safety_sequence < 0:
        parser.error("--safety-sequence 须为非负数")
    if (args.bag_index or args.bag_offset) and (args.source_window or args.run):
        parser.error("bag 记录时间检查与导航源时间筛选须分开运行")
    for window in (args.source_window, args.bag_offset):
        if window and (not all(number(v) for v in window) or window[0] > window[1]):
            parser.error("窗口须为两个升序的有限秒数")
    if args.bag_offset and (args.bag_offset[0] < 0 or args.bag_offset[1]-args.bag_offset[0] > 30):
        parser.error("bag 偏移须非负，窗口最长 30 秒")
    try:
        if args.list or args.latest:
            rows = list_recordings(args.list or args.latest)
            if args.latest:
                saved = next((r for r in rows if r["status"] == "saved"), None)
                if not saved:
                    raise ValueError("未找到状态为 saved 的录制索引")
                args.input = saved["path"]
        if args.list:
            report = {"recordings": rows[:args.limit]}
        else:
            rec = resolve_input(args.input)
            report = rec if isinstance(rec, dict) else diagnose(rec, args)
    except (ValueError, OSError) as exc:
        parser.exit(2, f"录包诊断失败：{exc}\n")
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) if args.json else render(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
