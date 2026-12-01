"""Read Agent task and capture evidence without opening images or model transcripts."""

from __future__ import annotations

from collections import Counter
from contextlib import closing
from pathlib import Path
import json
import math
import re
import shutil
import sqlite3
import tempfile


TERMINAL = {"succeeded", "partial", "failed", "cancelled"}
VALID_RECORDING = {"preparing", "recording", "finalizing", "finished", "saved", "needs_review", "failed"}
RECORDING_NAME = re.compile(r"bag_recording_(\d+)\.json")
TOKEN = re.compile(r"[\w.:-]{1,160}", re.ASCII)
WAIT_EVENTS = {
    "await_fresh_observation", "await_navigation_after_acceptance", "awaiting_final_stop",
    "conditional_review_superseded", "discard_observation_after_context_change",
    "observation_expired_before_request", "spatial_view_expired_before_request", "spatial_view_expired",
    "task_context_lost", "task_connection_lost", "task_association_recovered",
}
ATTENTION_EVENTS = {
    "tool_arguments_rejected", "model_protocol_rejected", "model_action_missing",
    "model_retry_scheduled", "model_failed", "model_result_discarded",
    "route_repeated_refusal", "navigation_repeated_refusal", "navigation_blocked",
    "route_attempt_retired", "navigation_stop_unconfirmed", "elevator_observation_start_failed",
}
PROGRESS_EVENTS = {
    "manual_arrival_confirmation", "manual_route_progress", "manual_floor_rebound",
    "navigation_ack", "navigation_cancel_confirmed", "navigation_completed", "navigation_unblocked",
    "elevator_observation_started", "destination_localization_available",
    "task_stop_requested", "task_stop_confirmed", "final_stop_confirmed", "subtask_skipped",
    "agent_run_finished", "user_event", "visual_review", "monitor_review",
}
EVENTS = WAIT_EVENTS | ATTENTION_EVENTS | PROGRESS_EVENTS | {
    "task_created", "tool_result", "model_action_applied", "registered_task_imported",
    "agent_bag_recording", "manual_route_trace_samples",
}


def _object(value):
    return value if isinstance(value, dict) else {}


def _token(value):
    return value if isinstance(value, str) and TOKEN.fullmatch(value) else None


def _revision(value):
    return value if type(value) is int and value > 0 else None


def _tokens(source, keys):
    return {key: value for key in keys if (value := _token(source.get(key))) is not None}


def _read_json(path, issues):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Expected JSON object")
        return data
    except (OSError, ValueError) as error:
        issues.append(dict(code="json_unreadable", file=str(path), error_type=type(error).__name__))
        return {}


def _signature(paths):
    signature = []
    for path in paths:
        try:
            stat = path.stat()
            signature.append((stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
        except FileNotFoundError:
            signature.append(None)
    return signature


def _query_session(path, *, immutable):
    uri = path.as_uri() + ("?mode=ro&immutable=1" if immutable else "?mode=rw")
    with closing(sqlite3.connect(uri, uri=True, timeout=1.0)) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("BEGIN")
        tables = {name for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "events" not in tables:
            return [], {}, [dict(code="events_schema_missing")]
        required = {"seq", "wall_s", "kind", "value"}
        if not required <= {row[1] for row in db.execute("PRAGMA table_info(events)")}:
            return [], {}, [dict(code="events_schema_missing")]
        issues, rows, state = [], [], {}
        if "state" in tables and {"id", "value"} <= {row[1] for row in db.execute("PRAGMA table_info(state)")}:
            row = db.execute("SELECT value FROM state WHERE id=1").fetchone()
            if row is not None:
                try:
                    state = _object(json.loads(row[0]))
                except (TypeError, ValueError):
                    issues.append(dict(code="state_invalid"))
        else:
            issues.append(dict(code="state_schema_missing"))
        ordered = sorted(EVENTS)
        placeholders = ",".join("?" for _ in ordered)
        query = f"SELECT seq,wall_s,kind,value FROM events WHERE kind IN ({placeholders}) ORDER BY seq"
        for seq, wall_s, kind, raw in db.execute(query, ordered):
            try:
                value = json.loads(raw)
                if not isinstance(value, dict):
                    raise ValueError("Expected event object")
            except (TypeError, ValueError):
                issues.append(dict(code="event_invalid", seq=seq, kind=kind))
                continue
            evidence = dict(seq=seq, kind=kind)
            if isinstance(wall_s, (float, int)) and math.isfinite(wall_s):
                evidence["wall_s"] = wall_s
            rows.append((evidence, value))
        return rows, state, issues


def _read_session(path):
    """Keep SQLite recovery and WAL shared memory writes in a temporary directory."""
    sources = [path, Path(str(path) + "-wal"), Path(str(path) + "-journal")]
    for _ in range(3):
        before = _signature(sources)
        if before[0] is None:
            return [], {}, [dict(code="session_missing")]
        try:
            if not any(before[1:]):
                result = _query_session(path, immutable=True)
                if before == _signature(sources):
                    return result
            else:
                with tempfile.TemporaryDirectory(prefix="social-nav-agent-read-") as temporary:
                    copy = Path(temporary) / path.name
                    for source, signature in zip(sources, before):
                        if signature is not None:
                            shutil.copyfile(source, copy.parent / source.name)
                    if before == _signature(sources):
                        return _query_session(copy, immutable=False)
        except (OSError, sqlite3.Error) as error:
            if before == _signature(sources):
                return [], {}, [dict(code="session_unreadable", error_type=type(error).__name__)]
    return [], {}, [dict(code="session_changed_during_read")]


def _recordings(directory, rows, issues):
    captures = {}
    for event, data in rows:
        if event["kind"] != "agent_bag_recording" or not (revision := _revision(data.get("revision"))):
            continue
        item = captures.setdefault(revision, dict(revision=revision, events=[]))
        status = _token(data.get("status"))
        if status in VALID_RECORDING:
            item["event_status"] = status
        evidence = dict(event, **_tokens(data, ("status", "error")))
        if type(data.get("exit_code")) is int:
            evidence["exit_code"] = data["exit_code"]
        item["events"].append(evidence)
        for key in ("bag", "capture_report"):
            if isinstance(data.get(key), str) and data[key]:
                item[key] = data[key]
    for path in sorted(directory.glob("bag_recording_*.json")):
        match = RECORDING_NAME.fullmatch(path.name)
        if not match or not path.is_file():
            continue
        revision = int(match[1])
        item = captures.setdefault(revision, dict(revision=revision, events=[]))
        info = _read_json(path, issues)
        item["status_file"] = str(path)
        status = _token(info.get("status"))
        if status in VALID_RECORDING:
            item["file_status"] = status
        if error := _token(info.get("error")):
            item["file_error"] = error
        for key in ("bag", "capture_report"):
            if isinstance(info.get(key), str) and info[key]:
                previous = item.setdefault(key, info[key])
                if previous != info[key]:
                    item[key + "_conflict"] = True
                    issues.append(dict(code="recording_path_conflict", revision=revision, field=key, file=str(path)))
    for item in captures.values():
        file_status, event_status = item.get("file_status"), item.get("event_status")
        # The recorder can finish closing the bag after the Agent exits.
        file_finished = file_status in ("saved", "failed", "needs_review")
        item["status"] = file_status if file_finished and event_status != "failed" else event_status or file_status
    return captures


def _path(base, value):
    return (base / value).resolve() if isinstance(value, str) and value else None


def _select_recordings(directory, recording, captures, issues):
    if recording is None:
        return dict(status="all")
    target = Path(recording).resolve()
    candidates = {target}
    report = target / "capture.json" if target.is_dir() else target.parent / "capture.json"
    if target == report or (report.is_file() and (target.is_dir() or target.suffix == ".bag")):
        info = _read_json(report, issues)
        original = _path(report.parent, info.get("bag"))
        # A relocated capture report is authoritative for its own bag, not
        # for other .bag files later placed next to it.
        if original and (target == report or target.is_dir() or target.name == original.name):
            candidates.add(original)
            candidates.add(report)
    selected = []
    for revision, item in captures.items():
        paths = {_path(directory, item.get("status_file"))}
        for key in ("bag", "capture_report"):
            if not item.get(key + "_conflict"):
                paths.add(_path(directory, item.get(key)))
        if candidates & paths or (target.is_dir() and any(path and path.parent == target for path in paths)):
            selected.append(revision)
    status = "matched" if len(selected) == 1 else "ambiguous" if selected else "unmatched"
    return dict(status=status, input=str(target), revisions=sorted(selected))


def _call(kind, data):
    if kind in ("tool_result", "model_action_applied"):
        return _object(data.get("call")), _object(data.get("value" if kind == "tool_result" else "result"))
    return {}, {}


def _event_context(data):
    return _object(data.get("context")) or _object(data.get("transition")) or data


def _merge_calls(rows):
    """The session result and model audit can describe the same invocation."""
    merged = []
    pending = None
    for event, data in rows:
        kind = event["kind"]
        call, result = _call(kind, data)
        if kind == "model_action_applied" and pending:
            index, earlier_call, earlier_result = pending
            if call == earlier_call and _tokens(result, ("status", "reason", "task_status")) == _tokens(
                earlier_result, ("status", "reason", "task_status")
            ):
                first, first_data = merged[index]
                merged[index] = (dict(first, model_event_seq=event["seq"]), dict(
                    first_data, context=data.get("context")
                ))
                pending = None
                continue
        if kind in ("tool_result", "model_action_applied", "task_created", "registered_task_imported"):
            pending = (len(merged), call, result) if kind == "tool_result" else None
        merged.append((event, data))
    return merged


def _goals(value):
    if not isinstance(value, list):
        return {}
    goals = {}
    for entry in value:
        entry = _object(entry)
        requirement = _object(entry.get("requirement")) or entry
        goal_id = _token(requirement.get("goal_id"))
        if goal_id:
            goals[goal_id] = dict(goal_id=goal_id, **_tokens(requirement, ("stage", "stage_type", "floor_id")),
                                  status=_token(entry.get("status")) or "registered")
    return goals


def _segment_tasks(rows, final_state):
    tasks = []
    task = None
    replacement = None
    replacement_ready = None
    for event, data in _merge_calls(rows):
        kind = event["kind"]
        if kind == "agent_bag_recording":
            if task and task["revision"] is None and data.get("status") in ("preparing", "recording"):
                task["revision"] = _revision(data.get("revision"))
            continue
        context = _event_context(data)
        task_id, revision = _token(context.get("task_id")), _revision(context.get("revision"))
        call, result = _call(kind, data)
        tool = _token(call.get("tool"))
        registered = kind == "registered_task_imported" or tool == "record_task" and result.get("status") == "recorded"
        # Discarded model work describes the request that was discarded. It
        # can refer to the previous revision and cannot open a new segment.
        stale = kind == "model_result_discarded"
        identity_changed = task and not stale and (
            task_id and task["task_id"] and task_id != task["task_id"]
            or revision and task["revision"] and revision != task["revision"]
        )
        if kind == "user_event" and data.get("name") == "replace":
            replacement = event
            replacement_ready = None
        if kind == "task_stop_confirmed" and replacement:
            replacement_ready = event
        boundary = (replacement_ready or replacement) if replacement and (identity_changed or registered) else None
        if task is None or kind == "task_created" or identity_changed or registered and task["registration"] or boundary:
            carried = []
            if boundary and task:
                while task["rows"] and task["rows"][-1][0]["seq"] >= boundary["seq"]:
                    carried.append(task["rows"].pop())
            inherited = task and kind != "task_created"
            task = dict(task_id=task_id or (task["task_id"] if inherited else None),
                        revision=revision or (task["revision"] if inherited and not boundary else None),
                        start=boundary or event, registration=None, goals={}, rows=list(reversed(carried)))
            tasks.append(task)
            replacement = None
            replacement_ready = None
        if not stale:
            task["task_id"] = task_id or task["task_id"]
            task["revision"] = revision or task["revision"]
        if registered:
            task["registration"] = event
            task["goals"] = _goals(data.get("goals") if kind == "registered_task_imported" else result.get("goals"))
        task["rows"].append((event, data))
    final_revision = final_state.get("revision")
    if replacement and tasks and final_revision and final_revision != tasks[-1]["revision"]:
        start = replacement_ready or replacement
        carried = []
        while tasks[-1]["rows"] and tasks[-1]["rows"][-1][0]["seq"] >= start["seq"]:
            carried.append(tasks[-1]["rows"].pop())
        tasks.append(dict(task_id=None, revision=None, start=start, registration=None,
                          goals={}, rows=list(reversed(carried))))
    if not tasks and final_state:
        tasks.append(dict(task_id=None, revision=None, start=None, registration=None, goals={}, rows=[]))
    if tasks:
        last = tasks[-1]
        for field in ("task_id", "revision"):
            if last[field] is None:
                last[field] = final_state.get(field)
    return tasks


def _summarize_task(task, state, limit):
    signals = {"attention": [], "waiting": [], "progress": []}
    goals = task["goals"]
    status = evidence = None
    attempts = Counter()
    tool_statuses = Counter()
    scope = _token(state.get("scope"))
    for event, data in task["rows"]:
        kind = event["kind"]
        call, result = _call(kind, data)
        arguments = _object(call.get("arguments"))
        context = _event_context(data)
        fields = ("status", "reason", "error_type", "name", "event", "action", "scope", "trigger")
        detail = dict(event, **_tokens(data, fields), **_tokens(context, ("from_floor", "to_floor")))
        detail.update(_tokens(result, (*fields, "task_status")))
        for key in ("automatically_retried", "execution_completed", "stop_confirmed"):
            value = result.get(key, data.get(key))
            if type(value) is bool:
                detail[key] = value
        for key in ("delay_s", "retry_after_s"):
            value = data.get(key)
            if type(value) in (int, float) and math.isfinite(value):
                detail[key] = value
        tool = _token(call.get("tool")) or _token(data.get("tool"))
        goal = next((goal for obj in (result, arguments, data, context) if (goal := _token(obj.get("goal_id")))), None)
        if tool:
            detail["tool"] = tool
        if goal:
            detail["goal_id"] = goal
        if _token(data.get("result")):
            detail["review_result"] = data["result"]
        if type(data.get("count")) is int:
            detail["count"] = data["count"]
        samples = data.get("completed" if kind == "navigation_completed" else "waypoint_visits")
        sample = _object(samples[-1]) if isinstance(samples, list) and samples else {}
        if source := _token(sample.get("source")) or _token(data.get("source")):
            detail["source"] = source
        handle = _object(result.get("handle") or data.get("handle") or sample.get("handle"))
        if call_id := _token(handle.get("call_id")):
            detail["call_id"] = call_id
        if type(sample.get("stopped")) is bool:
            detail["stopped"] = sample["stopped"]
        blockage = _object(data.get("blockage"))
        if type(blockage.get("route_index")) is int:
            detail["blocked_route_index"] = blockage["route_index"]
        if reason := _token(result.get("task_status")):
            status, evidence = reason, event
        elif tool in ("finish_task", "fail_task") and _token(result.get("status")) in TERMINAL:
            status, evidence = result["status"], event
        if goal in goals and (tool == "complete_subtask" and result.get("status") == "completed" or kind == "subtask_skipped"):
            goals[goal]["status"] = "skipped" if kind == "subtask_skipped" else "completed"
            goals[goal]["evidence"] = event
        if goals and kind == "final_stop_confirmed":
            status = "partial" if any(x["status"] == "skipped" for x in goals.values()) else "succeeded"
            evidence = event
        if kind == "manual_route_trace_samples":
            scope = scope or "manual"
        if tool and (result_status := _token(result.get("status"))):
            tool_statuses[(tool, result_status)] += 1
            scope = scope or _token(result.get("scope"))
        if tool in ("navigate", "navigate_route", "start_local_task") and result.get("status") == "accepted":
            attempts[goal] += 1
            detail["accepted_attempt"] = attempts[goal]
            signals["progress"].append(detail)
        elif kind in ATTENTION_EVENTS or result.get("status") in ("refused", "unavailable", "unproven", "error", "failed"):
            signals["attention"].append(detail)
        elif kind in WAIT_EVENTS or tool in ("wait_for_event", "ask_user") or detail.get("status", "").startswith("waiting"):
            signals["waiting"].append(detail)
        elif kind in PROGRESS_EVENTS or tool in ("complete_subtask", "cancel_navigation", "finish_task", "fail_task"):
            signals["progress"].append(detail)

    if state:
        saved_status = _token(state.get("status"))
        if saved_status:
            evidence = evidence if saved_status == status else {"table": "state", "id": 1}
            status = saved_status
        for goal_id, saved in _goals(state.get("task_goals")).items():
            if goal_id in goals and goals[goal_id]["status"] == saved["status"] and "evidence" in goals[goal_id]:
                saved["evidence"] = goals[goal_id]["evidence"]
            else:
                saved["evidence"] = {"table": "state", "id": 1}
            goals[goal_id] = saved
    return dict(
        task_id=task["task_id"], revision=task["revision"], start=task["start"], registration=task["registration"],
        scope=scope, operator_driven=True if scope == "manual" else False if scope in ("simulation", "live", "shadow") else None,
        status=status, status_evidence=evidence, completed=None if status is None else status == "succeeded",
        terminal=None if status is None else status in TERMINAL, goals=list(goals.values()),
        end=task["rows"][-1][0] if task["rows"] else None,
        tool_status_counts=[dict(tool=tool, status=outcome, count=count)
                            for (tool, outcome), count in sorted(tool_statuses.items())],
        accepted_attempts=[dict(goal_id=goal, count=count) for goal, count in attempts.items()],
        signals={key: dict(count=len(values), recent=values[max(0, len(values) - limit):])
                 for key, values in signals.items()},
    )


def analyze_agent(agent_dir: Path, *, recording: Path | None = None, limit: int = 12) -> dict:
    """Return bounded event evidence for each plan in the selected Agent recording."""
    if type(limit) is not int or limit < 0:
        raise ValueError("limit must be a non-negative integer")
    source = Path(agent_dir).resolve()
    session = source if source.suffix == ".sqlite" else source / "session.sqlite"
    directory = session.parent
    rows, state, issues = _read_session(session)
    for issue in issues:
        issue.setdefault("file", str(session))
    state = {key: state[key] for key in ("task_id", "revision", "status", "scope", "task_goals") if key in state}
    state["task_id"] = _token(state.get("task_id"))
    state["revision"] = _revision(state.get("revision"))
    captures = _recordings(directory, rows, issues)
    selection = _select_recordings(directory, recording, captures, issues)
    tasks = _segment_tasks(rows, state if state.get("status") or state.get("revision") else {})
    summaries = []
    selected = selection.get("revisions", [])
    for index, task in enumerate(tasks):
        if recording is not None and (selection["status"] != "matched" or task["revision"] not in selected):
            continue
        latest_state = state if index == len(tasks) - 1 and all(
            not state.get(key) or state[key] == task[key] for key in ("task_id", "revision")
        ) else {}
        summaries.append(_summarize_task(task, latest_state, limit))
    if recording is not None and selection["status"] == "matched" and not summaries:
        issues.append(dict(code="recording_task_not_linked", revision=selected[0]))
    if recording is not None and len(summaries) > 1:
        issues.append(dict(code="recording_spans_multiple_task_segments", revision=selected[0]))
    records = [
        dict(item, events=item["events"][max(0, len(item["events"]) - limit):], event_count=len(item["events"]))
        for revision, item in sorted(captures.items()) if recording is None or revision in selected
    ]
    return dict(status="available" if summaries else "unavailable", session=str(session), recording_selection=selection,
                recordings=records, tasks=summaries, issues=issues[:limit], issue_count=len(issues))
