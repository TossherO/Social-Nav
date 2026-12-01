"""Locate the original records and archived map for one independent safety check."""
import json
import re


def matching(path, pattern):
    if not path.is_file():
        return
    with path.open("rb") as stream:
        line = 0
        while raw := stream.readline((1 << 20) + 1):
            line += 1
            if len(raw) > 1 << 20:
                while raw and not raw.endswith(b"\n"):
                    raw = stream.readline(1 << 20)
                continue
            if pattern.search(raw):
                try:
                    data = json.loads(raw)
                except (ValueError, RecursionError):
                    continue
                if isinstance(data, dict):
                    yield line, data


def fields(record, keys):
    return {key: record[key] for key in keys if key in record}


def safety_frame(run, sequence, *, request_id=None, revision=None, start=None, end=None):
    """Never substitute a nearby control packet, grid, or wire write."""
    safety = run / "safety.jsonl"
    report = {"sequence_id": sequence, "run": str(run), "wire_write_count": 0, "wire_writes": []}
    id_pattern = rb'\s*:\s*' + str(sequence).encode() + rb'(?=\s*[,}])'
    matches = [(line, row) for line, row in matching(safety, re.compile(b'"sequence_id"' + id_pattern))
               if row.get("sequence_id") == sequence]
    if len(matches) != 1:
        return dict(report, status="sequence_absent_or_ambiguous", matches=len(matches))
    line, row = matches[0]
    stamp = row.get("stamp_s")
    request = row.get("request") or {}
    if ((start is not None and (stamp is None or stamp < start)) or
            (end is not None and (stamp is None or stamp > end))):
        return dict(report, status="outside_selection")
    control = run / "control.jsonl"
    packet = row.get("proposal_binding")
    control_hit = None
    if isinstance(packet, str) and packet:
        same_packet = [(n, item) for n, item in matching(control, re.compile(re.escape(json.dumps(packet).encode())))
                       if item.get("packet_binding") == packet and item.get("clock_domain") == row.get("clock_domain")]
        if len(same_packet) == 1:
            n, item = same_packet[0]
            other = item.get("request") or {}
            keys = ("request_id", "task_id", "goal_revision")
            if any(key in other and key in request and other[key] != request[key] for key in keys):
                return dict(report, status="conflicting_goal_identity")
            request = {**other, **request}
            control_hit = dict(file=str(control), line=n, **fields(item, ("stamp_s", "sequence_id", "reason")))
    if ((request_id is not None and request.get("request_id") != request_id) or
            (revision is not None and request.get("goal_revision") != revision)):
        return dict(report, status="outside_selection")
    if control_hit:
        report["control"] = control_hit
    report.update(status="found", decision=dict(file=str(safety), line=line, **fields(row,
        ("stamp_s", "clock_domain", "state", "reason", "proposed_velocity", "velocity",
         "controller_reason", "proposal_binding", "grid_layer_binding", "grid_snapshot_id"))))
    report["decision"]["check"] = fields(row.get("check") or {},
        ("status", "valid_distance_m", "failed_segment", "failed_pose", "failure_location", "last_valid_pose"))
    binding = row.get("grid_layer_binding")
    snapshot = row.get("grid_snapshot_id")
    grids = run / "planning/safety_grids.jsonl"
    if isinstance(binding, str) and binding and snapshot:
        for n, item in matching(grids, re.compile(re.escape(json.dumps(binding).encode()))):
            if (item.get("grid_layer_binding") != binding or item.get("grid_snapshot_id") != snapshot or
                    (row.get("as_of") is not None and row["as_of"] != item.get("as_of"))):
                continue
            scene = item.get("saved_scene")
            if not isinstance(scene, str) or not re.fullmatch(r"[0-9a-f]{64}", scene):
                continue
            layers = grids.parent / "scenes" / scene / "layers.npz"
            report["grid"] = dict(file=str(grids), line=n, as_of=item.get("as_of"),
                                  layers=str(layers), available=layers.is_file())
            break
    wire = run / "chassis/events.jsonl"
    for n, item in matching(wire, re.compile(b'"safety_sequence"' + id_pattern)):
        if item.get("kind") == "wire_target" and item.get("safety_sequence") == sequence:
            report["wire_write_count"] += 1
            if len(report["wire_writes"]) < 3:
                report["wire_writes"].append(dict(file=str(wire), line=n, **fields(item,
                     ("mono", "wire_sequence", "units", "command_reason", "velocity_mps_rps"))))
    report["gaps"] = [name for name in ("control", "grid") if name not in report]
    if "grid" in report and not report["grid"]["available"]:
        report["gaps"].append("archived_layers_missing")
    if not report["wire_write_count"]:
        report["gaps"].append("no_linked_wire_write")
    return report
