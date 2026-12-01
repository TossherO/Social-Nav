import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.navigation_debug.__main__ import main
from scripts.navigation_debug.recordings import resolve_input
from scripts.navigation_debug.safety_frame import safety_frame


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

    def test_session_with_multiple_goals_or_agent_revisions_requires_selection(self):
        for name in ("a", "b"):
            self.write(self.root/"session/goal_bags"/name/"index.json", {})
        self.assertEqual(len(self.cli(self.root/"session")["selection_required"]), 2)
        (self.root/"session.sqlite").touch()
        for name in ("1", "8"):
            self.write(self.root/f"bag_recording_{name}.json", {})
        self.assertEqual(len(self.cli(self.root/"session.sqlite")["selection_required"]), 2)

    def test_relocated_manual_demo_from_bag_uses_local_db_and_capture(self):
        self.write(self.root/"demo.json", dict(agent_session="agent/session.sqlite",
                        bag="capture/navigation.bag", capture_report="capture/capture.json"))
        report = self.write(self.root/"capture/capture.json", dict(bag="/old/agent_bag/navigation.bag"))
        (self.root/"agent").mkdir()
        (self.root/"agent/session.sqlite").touch()
        bag = self.root/"capture/navigation.bag"
        bag.touch()
        with patch("scripts.navigation_debug.__main__.analyze_agent", return_value={}) as analyze:
            self.assertEqual(self.cli(bag)["kind"], "agent")
            analyze.assert_called_once_with(self.root/"agent", recording=report, limit=6)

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

    def test_probe_only_reads_explicit_bag_and_skips_log_analysis(self):
        bag = self.root/"sample.bag"
        bag.touch()
        with patch("scripts.navigation_debug.__main__.probe_bag", return_value={"status":"ok"}) as probe:
            got = self.cli(bag, "--bag-offset", 1, 3, "--topic", "/scan")
            self.assertEqual(got["bag_probe"]["status"], "ok")
            probe.assert_called_once_with(bag, start=1, end=3, topics=("/scan",), relative=True)

    def test_conflicting_or_broken_capture_does_not_claim_goal_or_agent_context(self):
        bag = self.root/"navigation.bag"
        bag.write_bytes(b"copied")
        capture = self.write(self.root/"capture.json", dict(bag=str(bag), size_bytes=999, bag_info={"messages": 19}))
        self.write(self.root/"index.json", dict(name=bag.name, metadata={"goal":{"goal_revision":2}}))
        with patch("scripts.navigation_debug.__main__.probe_bag", return_value={"status":"unreadable_bag"}):
            report = self.cli(bag)
            self.assertEqual(report["kind"], "bag")
            self.assertFalse(report["capture"]["size_matches_report"])
            self.assertEqual(report["bag_probe"]["status"], "unreadable_bag")
            capture.write_text("unfinished")
            report = self.cli(bag, "--bag-index")
            self.assertEqual(report["kind"], "bag")
            self.assertTrue(report["gaps"])
