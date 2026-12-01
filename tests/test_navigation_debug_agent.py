import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from scripts.navigation_debug.agent_logs import analyze_agent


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

    def test_revisions_and_separate_registrations_do_not_share_outcomes(self):
        old_bag, new_bag = self.directory / "old.bag", self.directory / "new.bag"
        for revision, bag in enumerate((old_bag, new_bag), 1):
            (self.directory / f"bag_recording_{revision}.json").write_text(
                json.dumps(dict(status="saved", bag=str(bag))), encoding="utf-8"
            )
        with closing(create_session(self.session)) as db:
            event(db, "task_created")
            tool(db, "record_task", dict(status="recorded", goals=[dict(goal_id="old")]), modeled=True)
            event(db, "agent_bag_recording", status="recording", revision=1, bag=str(old_bag))
            tool(db, "complete_subtask", dict(status="completed", task_status="succeeded", goal_id="old"))
            event(db, "user_event", name="replace", text="private-replacement")
            event(db, "registered_task_imported", task_id="task-a", revision=2, goals=[dict(goal_id="new")])
            event(db, "agent_bag_recording", status="finalizing", revision=1, bag=str(old_bag))
            event(db, "agent_bag_recording", status="recording", revision=2, bag=str(new_bag))
            event(db, "model_result_discarded", context=dict(task_id="task-a", revision=1),
                  reason="cancelled_or_superseded")
            tool(db, "navigate", dict(status="refused", reason="old_attempt"), goal_id="new")
            tool(db, "record_task", dict(status="recorded", goals=[dict(goal_id="another")]))
            tool(db, "complete_subtask", dict(status="completed", task_status="succeeded", goal_id="another"))
            save_state(db, status="succeeded", revision=2, task_id="task-a", scope="manual")

        old_task, = analyze_agent(self.directory, recording=old_bag)["tasks"]
        self.assertEqual(old_task["revision"], 1)
        self.assertTrue(old_task["completed"])
        self.assertEqual([x["goal_id"] for x in old_task["goals"]], ["old"])
        report = analyze_agent(self.directory, recording=new_bag)
        first, second = report["tasks"]
        self.assertEqual([x["revision"] for x in report["tasks"]], [2, 2])
        self.assertEqual([x["goal_id"] for x in first["goals"]], ["new"])
        self.assertIsNone(first["completed"])
        self.assertEqual(first["signals"]["attention"]["count"], 2)
        self.assertEqual(second["signals"]["attention"]["count"], 0)
        self.assertTrue(second["completed"])
        self.assertEqual(second["goals"][0]["goal_id"], "another")
        self.assertEqual(report["issues"][0]["code"], "recording_spans_multiple_task_segments")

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

    def test_replacement_boundary_during_active_navigation_uses_stop_confirmation(self):
        with closing(create_session(self.session)) as db:
            event(db, "task_created")
            tool(db, "record_task", dict(status="recorded", goals=[dict(goal_id="old")]), modeled=True)
            event(db, "user_event", name="replace")
            cancellation = event(db, "navigation_cancel_confirmed")
            boundary = event(db, "task_stop_confirmed")
            event(db, "registered_task_imported", task_id="task-a", revision=2, goals=[dict(goal_id="new")])
            save_state(db, task_id="task-a", revision=2, status="ready")
        old_task, new_task = analyze_agent(self.directory)["tasks"]
        self.assertEqual(old_task["end"]["seq"], cancellation)
        self.assertEqual(new_task["start"]["seq"], boundary)

    def test_missing_schema_and_missing_database_report_unavailability(self):
        missing = analyze_agent(self.directory)
        self.assertEqual(missing["issues"][0]["code"], "session_missing")
        self.assertFalse(self.session.exists())
        with closing(sqlite3.connect(self.session)) as db:
            db.execute("CREATE TABLE events (message TEXT)")
        report = analyze_agent(self.directory)
        self.assertEqual(report["status"], "unavailable")
        self.assertEqual(report["issues"][0]["code"], "events_schema_missing")

    def test_done_agent_task_does_not_imply_finalized_capture(self):
        with closing(create_session(self.session)) as db:
            event(db, "task_created")
            tool(db, "record_task", dict(status="recorded", goals=[dict(goal_id="g1")]))
            event(db, "agent_bag_recording", status="recording", revision=1)
            completed = tool(db, "complete_subtask", dict(status="completed", goal_id="g1", task_status="succeeded"))
            event(db, "agent_bag_recording", status="finalizing", revision=1)
            db.commit()
        report = analyze_agent(self.directory, limit=0)
        self.assertEqual(report["recordings"][0]["status"], "finalizing")
        self.assertEqual(report["recordings"][0]["events"], [])
        task, = report["tasks"]
        self.assertTrue(task["completed"])
        self.assertEqual(task["status_evidence"]["seq"], completed)
        self.assertEqual(task["signals"]["progress"]["recent"], [])


if __name__ == "__main__":
    unittest.main()
