"""Offline diagnosis of Agent sessions, recorded commands and bag data."""

import io
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from scripts.navigation_debug.__main__ import main
from scripts.navigation_debug.agent_logs import analyze_agent
from scripts.navigation_debug.recordings import resolve_input
from scripts.navigation_debug.safety_frame import safety_frame


def create_session(path):
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE events (seq INTEGER PRIMARY KEY, wall_s REAL, kind TEXT, value TEXT)")
    db.execute("CREATE TABLE state (id INTEGER PRIMARY KEY, value TEXT)")
    return db


def event(db, kind, **value):
    return db.execute("INSERT INTO events (wall_s, kind, value) VALUES (?, ?, ?)",
                      (10.0, kind, json.dumps(value))).lastrowid


def tool(db, tool_name, value, *, modeled=False, **arguments):
    call = dict(tool=tool_name, arguments=arguments)
    seq = event(db, "tool_result", call=call, value=value)
    if modeled:
        event(db, "model_action_applied", call=call, result=value, context=dict(task_id="task-a", revision=1))
    return seq


def save_state(db, **value):
    db.execute("INSERT OR REPLACE INTO state VALUES (1, ?)", (json.dumps(value),))
    db.commit()


class AgentDebugTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.session = self.directory / "session.sqlite"

    def test_saved_capture_and_agent_completion_have_distinct_evidence(self):
        destination = self.directory / "capture"
        destination.mkdir()
        bag = destination / "navigation.bag"
        bag.touch()
        original = "/old/recording/navigation.bag"
        (destination / "capture.json").write_text(json.dumps(dict(bag=original)), encoding="utf-8")
        capture_status = self.directory / "bag_recording_1.json"
        capture_status.write_text(json.dumps(dict(status="saved", bag=original)), encoding="utf-8")
        with closing(create_session(self.session)) as db:
            event(db, "task_created")
            registration = tool(db, "record_task", dict(status="recorded", goals=[dict(goal_id="g1")]),
                                modeled=True)
            event(db, "agent_bag_recording", revision=1, status="recording", bag=original)
            event(db, "api_request", request={"prompt": "private-prompt"})
            tool(db, "navigate", dict(status="accepted", scope="manual"), modeled=True, goal_id="g1")
            refused = event(db, "tool_arguments_rejected", status="refused", tool="check_candidate",
                            reason="invalid_tool_arguments", detail="private-argument-detail")
            event(db, "model_retry_scheduled", delay_s=1.5, trigger="timer")
            tool(db, "wait_for_event", dict(status="waiting", event="observation"), modeled=True)
            tool(db, "navigate", dict(status="accepted", scope="manual"), modeled=True, goal_id="g1")
            finalizing = event(db, "agent_bag_recording", revision=1, status="finalizing", bag=original)
            save_state(db, status="waiting_navigation", revision=1, task_id="task-a", scope="manual",
                       conversation=["private-conversation"], instruction="private-instruction")

        report = analyze_agent(self.directory, recording=bag)
        self.assertEqual(report["recording_selection"]["revisions"], [1])
        capture, = report["recordings"]
        task, = report["tasks"]
        self.assertEqual(capture["status"], "saved")
        self.assertEqual(capture["events"][-1]["seq"], finalizing)
        self.assertEqual(capture["status_file"], str(capture_status))
        self.assertFalse(task["completed"])
        self.assertTrue(task["operator_driven"])
        self.assertEqual(task["registration"]["seq"], registration)
        self.assertEqual(task["registration"]["model_event_seq"], registration + 1)
        self.assertEqual(task["accepted_attempts"], [dict(goal_id="g1", count=2)])
        self.assertEqual(task["signals"]["attention"]["recent"][0]["seq"], refused)
        self.assertEqual(task["signals"]["attention"]["recent"][1]["delay_s"], 1.5)
        self.assertEqual(task["signals"]["waiting"]["count"], 1)
        self.assertNotIn("private-", json.dumps(report))

        other_bag = destination / "other.bag"
        other_bag.touch()
        self.assertEqual(analyze_agent(self.directory, recording=other_bag)["tasks"], [])

    def test_reads_committed_wal_without_creating_original_shared_memory(self):
        with closing(create_session(self.session)) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA wal_autocheckpoint=0")
            event(db, "task_created")
            tool(db, "record_task", dict(status="recorded", goals=[dict(goal_id="g1")]))
            save_state(db, status="succeeded", revision=1)
            wal = Path(str(self.session) + "-wal")
            archive = self.directory / "archive"
            archive.mkdir()
            archived = archive / self.session.name
            archived_wal = archive / wal.name
            archived.write_bytes(self.session.read_bytes())
            archived_wal.write_bytes(wal.read_bytes())
            original = {path.name: path.read_bytes() for path in archive.iterdir()}
            report = analyze_agent(archive)
            self.assertEqual(report["tasks"][0]["status"], "succeeded")
            self.assertEqual(report["tasks"][0]["registration"]["seq"], 2)
            self.assertEqual({path.name: path.read_bytes() for path in archive.iterdir()}, original)


class DebugEntryTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def write(self, file, data):
        file.parent.mkdir(exist_ok=True, parents=True)
        file.write_text(json.dumps(data) + "\n")
        return file

    def cli(self, *argv):
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(main([*map(str, argv), "--json"]), 0)
        return json.loads(out.getvalue())

    def test_renamed_goal_bag_uses_local_index_and_exact_goal(self):
        segment = self.root / "copy/goal_bags/part"
        old = self.root / "old/part"
        (self.root / "copy/run").mkdir(parents=True)
        index = self.write(segment / "index.json", dict(status="saved", name="reverse.bag", bag=str(old/"reverse.bag"),
            metadata=dict(goal=dict(goal_revision=3, request_id="r3"), runtime=str(self.root/"old/run"),
                          initial_localization={"stamp_s": 100.0}, stop_evidence={"stamp_s": 105.0})))
        bag = segment / "reverse.bag"
        bag.touch()
        self.write(segment/"capture.json", dict(bag=str(old/bag.name), status="saved", size_bytes=0,
                                               bag_info=dict(messages=0)))
        with patch("scripts.navigation_debug.__main__.analyze_run", return_value={}) as run:
            self.assertEqual(self.cli(bag, "--source-window", 95, 104)["entry"], str(index))
            run.assert_called_once_with(self.root/"copy/run", start=100., end=104., revision=3,
                                        request_id="r3", limit=6)
        other = segment / "unrelated.bag"
        other.touch()
        self.assertEqual(resolve_input(other).kind, "bag")
        bag.unlink()
        self.assertIsNone(resolve_input(index).bag)

    def test_single_safety_decision_matches_exact_grid_and_wire(self):
        scene = "a"*64
        self.write(self.root/"safety.jsonl", dict(sequence_id=10, stamp_s=100, request={"request_id":"r1"},
                    proposal_binding="packet", grid_layer_binding="layer", grid_snapshot_id="grid"))
        self.write(self.root/"control.jsonl", dict(sequence_id=7, packet_binding="packet"))
        grid = self.write(self.root/"planning/safety_grids.jsonl", dict(
            grid_layer_binding="layer", grid_snapshot_id="other", saved_scene="b"*64))
        with grid.open("a") as f:
            print(json.dumps(dict(grid_layer_binding="layer", grid_snapshot_id="grid", saved_scene=scene)), file=f)
        layers = grid.parent/"scenes"/scene/"layers.npz"
        layers.parent.mkdir(parents=True)
        layers.touch()
        self.write(self.root/"chassis/events.jsonl", dict(kind="wire_target", safety_sequence=10, units=[0,0,1]))
        got = safety_frame(self.root, 10, request_id="r1", start=100, end=101)
        self.assertEqual(got["wire_write_count"], 1)
        self.assertEqual(got["grid"]["line"], 2)
        self.assertEqual(got["grid"]["layers"], str(layers))
        self.assertEqual(got["control"]["sequence_id"], 7)
        self.assertEqual(safety_frame(self.root, 10, request_id="r2")["status"], "outside_selection")
        self.assertEqual(safety_frame(self.root, 11)["status"], "sequence_absent_or_ambiguous")
