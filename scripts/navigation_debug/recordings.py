"""Resolve an explicitly selected recording and its sidecars without opening a bag."""
from dataclasses import dataclass
from datetime import datetime
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def read_object(path):
    if path is None or not path.is_file():
        return {}
    with path.open(encoding="utf-8") as stream:
        data = json.load(stream)
    if not isinstance(data, dict):
        raise ValueError(f"需要 JSON 对象：{path}")
    return data


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def recorded_path(base, name):
    if isinstance(name, str) and name.strip():
        return (base / name).resolve()
    return None


def local_file(directory, recorded):
    """Recorders store absolute paths; a relocated sidecar belongs with its local files."""
    if isinstance(recorded, str) and Path(recorded).name:
        local = directory / Path(recorded).name
        if local.is_file():
            return local
    return None


@dataclass
class Recording:
    kind: str
    entry: Path
    bag: Path = None
    capture: Path = None
    run: Path = None
    agent: Path = None
    marker: Path = None
    demo: Path = None
    warning: str = None


def direct(index):
    value = read_object(index)
    meta = value.get("metadata") or {}
    if not isinstance(meta, dict) or not isinstance(meta.get("goal"), dict):
        raise ValueError(f"缺少选点请求：{index}")
    segment = index.parent
    bag = local_file(segment, value.get("name") or value.get("bag"))
    capture = segment / "capture.json"
    agent = None
    if value.get("external"):
        shared = meta.get("shared_capture") or {}
        bag = recorded_path(segment, shared.get("bag"))
        capture = recorded_path(segment, shared.get("capture_report"))
        agent = recorded_path(segment, shared.get("agent_output"))
    run = segment.parent.parent / "run" if segment.parent.name == "goal_bags" else None
    if run is None or not run.is_dir():
        run = recorded_path(segment, meta.get("runtime"))
    return Recording("goal", index, bag=bag, capture=capture, run=run, agent=agent)


def demo_record(demo):
    data = read_object(demo)
    base = demo.parent
    db = recorded_path(base, data.get("agent_session"))
    if not db or db.name != "session.sqlite":
        raise ValueError(f"演示缺少 Agent 会话路径：{demo}")
    return Recording("agent", demo, agent=db.parent, demo=demo,
                     bag=recorded_path(base, data.get("bag")),
                     capture=recorded_path(base, data.get("capture_report")))


def agent_record(marker):
    data = read_object(marker)
    bag = recorded_path(marker.parent, data.get("bag"))
    report = recorded_path(marker.parent, data.get("capture_report"))
    demo = marker.parent.parent / "demo.json"
    if demo.is_file():
        sample = demo_record(demo)
        # A demo can contain several revisions. Use its relocated bag only if
        # the original report identifies this specific recording.
        original = read_object(sample.capture).get("bag")
        if sample.agent == marker.parent and bag and (bag == sample.bag or
                (original and recorded_path(sample.capture.parent, original) == bag)):
            sample.marker = marker
            return sample
    return Recording("agent", marker, agent=marker.parent, marker=marker, bag=bag, capture=report)


def capture_record(bag, capture):
    """Attach Agent/goal context only when the capture identifies the supplied bag."""
    value = read_object(capture)
    if bag and value.get("bag") and Path(value["bag"]).name != bag.name:
        return Recording("bag", bag, bag=bag)
    if bag and type(value.get("size_bytes")) is int and bag.stat().st_size != value["size_bytes"]:
        return Recording("bag", bag, bag=bag, capture=capture)
    base = capture.parent
    index = base / "index.json"
    if not index.is_file():
        index = recorded_path(base, value.get("navigation_index"))
    if index and index.is_file():
        rec = direct(index)
        # A separately copied capture may retain an absolute index pointer.
        # Match the two recorded digests before using that external reference.
        same_local = index.parent == base and rec.bag == bag
        ref = value.get("sha256")
        same_export = (recorded_path(base, value.get("navigation_index")) == index and
                       isinstance(ref, str) and ref and read_object(index).get("sha256") == ref)
        if same_local or same_export:
            rec.bag, rec.capture = bag, capture
            return rec
    demo = base.parent / "demo.json"
    if demo.is_file():
        rec = demo_record(demo)
        if rec.capture == capture and rec.bag == bag:
            return rec
    note = value.get("note")
    if isinstance(note, str) and note.startswith("Agent session: "):
        agent = recorded_path(base, note[len("Agent session: "):])
        if agent and (agent / "session.sqlite").is_file():
            return Recording("agent", capture, bag=bag, capture=capture, agent=agent)
    return Recording("bag", bag or capture, bag=bag, capture=capture if value else None)


def options(paths):
    return {"selection_required": [str(p) for p in sorted(paths)]}


def resolve_input(path):
    path = Path(path).expanduser().resolve(strict=True)
    if path.is_file():
        if path.name == "index.json":
            return direct(path)
        if path.name == "demo.json":
            return demo_record(path)
        if path.match("bag_recording_*.json"):
            return agent_record(path)
        if path.name == "session.sqlite":
            return resolve_input(path.parent)
        if path.name == "capture.json":
            return capture_record(local_file(path.parent, read_object(path).get("bag")), path)
        if path.suffix == ".bag":
            try:
                return capture_record(path, path.parent / "capture.json")
            except (ValueError, OSError) as exc:
                return Recording("bag", path, bag=path, warning=f"录制索引或采集报告不可用：{exc}")
        raise ValueError(f"无法识别的输入文件：{path}")
    for name in ("demo.json", "index.json"):
        if (path / name).is_file():
            return resolve_input(path / name)
    if (path / "session.sqlite").is_file():
        markers = sorted(path.glob("bag_recording_*.json"))
        if len(markers) > 1:
            return options(markers)
        if markers:
            return agent_record(markers[0])
        return Recording("agent", path, agent=path)
    if (path / "capture.json").is_file():
        return resolve_input(path / "capture.json")
    segments = list(path.glob("*/index.json" if path.name == "goal_bags" else "goal_bags/*/index.json"))
    if len(segments) == 1:
        return direct(segments[0])
    if segments:
        return options(segments)
    run = path if path.name == "run" else path / "run"
    if run.is_dir():
        return Recording("runtime", run, run=run)
    bags = sorted(path.glob("*.bag"))
    if len(bags) == 1:
        return resolve_input(bags[0])
    if bags:
        return options(bags)
    raise ValueError(f"目录中未找到导航录包、会话或分段索引：{path}")


def list_recordings(kind, outputs=ROOT / "outputs"):
    if kind == "goal":
        files = [p for scope in ("live_execution", "live_observation")
                 for p in (outputs / "navigation" / scope).glob("*/goal_bags/*/index.json")]
    else:
        files = list((outputs / "decision/agent").glob("*/bag_recording_*.json"))
        files.extend((outputs / "field_demos").glob("*/agent/bag_recording_*.json"))
    rows = []
    for path in set(p.resolve() for p in files):
        try:
            data = read_object(path)
            stamp = data.get("finished_at") or data.get("updated_at") or data.get("created_at")
            t = datetime.fromisoformat(stamp.replace("Z", "+00:00")).timestamp() if stamp else path.stat().st_mtime
        except (OSError, ValueError, TypeError, AttributeError):
            continue
        meta = data.get("metadata")
        rows.append((t, str(path), {"path": str(path), "status": data.get("status"),
                                    "recorded_at": stamp, "end_reason": meta.get("end_reason") if isinstance(meta, dict) else None}))
    return [row for _, _, row in sorted(rows, reverse=True)]
