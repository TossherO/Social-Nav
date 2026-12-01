import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from perception.environment.context import fingerprint
from runtime.planning_record import PlanningRecorder
from scripts.field_video.reference import load_references


class FieldVideoReferenceTests(unittest.TestCase):
    def setUp(self):
        self.route = dict(t=10., floor="floor2", points=[(3., 4.), (5., 6.)], selected_pose=(5., 6., 1.),
                          waypoint_index=0, handle=dict(task_id="task", call_id="call", goal_revision=2))
        self.association = dict(valid=True, map_id="map2", map_frame="map", map_revision=0,
                                association_session="association", association_generation=0)
        self.pose = dict(t=10., floor="floor2", x=0., y=0., yaw=0., local_identity=["session", 0, "odom"],
                         map_binding=self.association)
        self.data = dict(capture_start=9., routes=[self.route], poses=[self.pose],
                         maps={"floor2": dict(frame_id="map", map_id="map2", snapshot_id="static",
                                              layers_sha256="layers")})

    def test_offline_reference_uses_current_leg_only_and_clears_on_blockage(self):
        next_leg = dict(self.route, t=13., waypoint_index=1)
        self.data["routes"] += [dict(self.route, t=11., blocked=True), next_leg, dict(t=15., floor="floor2", points=[])]
        self.data["poses"].append(dict(self.pose, t=13., x=3., y=4.))
        with tempfile.TemporaryDirectory() as demo, patch("scripts.field_video.reference.StaticReference.plan") as plan, \
                patch.dict("os.environ", {"SOCIAL_NAV_PYTHON": ""}):
            plan.side_effect = [[(0., 0.), (3., 4.)], [(3., 4.), (5., 6.)]]
            references, failures = load_references(Path(demo), self.data, 16.)

        self.assertEqual([(ref["t"], ref["until"], ref["source"]) for ref in references],
                         [(10., 11., "offline"), (13., 15., "offline")])
        self.assertEqual([call.args[0]["waypoint_index"] for call in plan.call_args_list], [0, 1])
        self.assertFalse(failures)

    def test_archived_reference_requires_matching_goal_and_is_cleared_by_next_cycle(self):
        for goal in ([3., 4.], [5., 6.]):
            with self.subTest(goal=goal), tempfile.TemporaryDirectory() as demo, \
                    patch.dict("os.environ", {"SOCIAL_NAV_PYTHON": ""}):
                request = dict(request_id="call:0", task_id="manual-preview:task:call", goal_revision=200,
                               goal=goal, mode="mapped", frame_id="map", target_reference="base_link",
                               map_snapshot_id="static")
                source = dict(clock_domain="runtime_live", as_of=10.02, association=self.association,
                              local_session="session", local_generation=0,
                              static_map=dict(snapshot_id="static", layers_sha256="layers"))
                result = dict(status="path_found", current_path_valid=True, frame_id="map",
                              input_binding=source, request=request, path=[[0., 0., 0.], [*goal, 0.]])
                result["result_binding"] = fingerprint(result)
                envelope = dict(result=result, as_of=10.02, clock_domain="runtime_live", context_binding="context")
                binding = envelope["binding"] = fingerprint(envelope)
                planning = Path(demo) / "run/planning"
                replies = planning / "replies"
                replies.mkdir(parents=True)
                (replies / "1.json").write_text(json.dumps(dict(result=envelope)))
                cycles = [dict(stamp_s=10.1, dt=.1, reference_binding=binding),
                          dict(stamp_s=10.15, dt=.05, reference_binding=None)]
                (planning / "cycles.jsonl").write_text("\n".join(map(json.dumps, cycles)))
                references, failures = load_references(Path(demo), self.data, 12.)
                self.assertFalse(failures)
                if goal == [3., 4.]:
                    self.assertEqual(references, [dict(t=10.1, until=10.15, floor="floor2",
                                                       points=[(0., 0.), (3., 4.)], source="archived")])
                else:
                    self.assertEqual(references, [])

    def test_legacy_and_stable_route_archives_show_only_matching_leg_segments(self):
        self.data["routes"].append(dict(self.route, t=10.3, issued_t=10., waypoint_index=1))
        self.data["poses"].append(dict(self.pose, t=10.3, x=3., y=4.))
        legacy = dict(request_id="call:1", task_id="manual-preview:task:call", goal_revision=201,
                      goal=[5., 6.], mode="mapped", frame_id="map", target_reference="base_link",
                      map_snapshot_id="static")
        stable = dict(legacy, request_id="call:0", goal_revision=200, route_index=0, goal_behavior="stop",
                      route_waypoints=[[3., 4.], [5., 6.]],
                      route_context=dict(clock_domain="runtime_live", local_identity=self.pose["local_identity"],
                                         map_binding=self.association))
        with tempfile.TemporaryDirectory() as demo, patch.dict("os.environ", {"SOCIAL_NAV_PYTHON": ""}):
            planning = Path(demo) / "run/planning"

            def envelope(request, stamp, path, **metadata):
                source = dict(clock_domain="runtime_live", as_of=stamp, association=self.association,
                              local_session="session", local_generation=0,
                              static_map=dict(snapshot_id="static", layers_sha256="layers"))
                result = dict(status="path_found", current_path_valid=True, frame_id="map",
                              input_binding=source, request=request, path=[[*point, 0.] for point in path], **metadata)
                result["result_binding"] = fingerprint(result)
                record = dict(result=result, as_of=stamp, clock_domain="runtime_live", context_binding="context")
                record["binding"] = fingerprint(record)
                return record

            prefix = envelope(stable, 10.02, [(0., 0.), (2., 3.)], rolling_route_index=0, rolling_plan_index=0,
                              rolling_endpoint=[2., 3.], rolling_reaches_waypoint=False, rolling_final=False)
            joined_path = [(2., 3.), (3., 4.), (4., 5.), (5., 6.)]
            lookahead = envelope(stable, 10.17, joined_path, rolling_route_index=0, rolling_plan_index=1,
                                 rolling_endpoint=[5., 6.], rolling_reaches_waypoint=True, rolling_final=False,
                                 rolling_splice=dict(shared_pose_count=2))
            promoted = envelope(stable, 10.17, joined_path, rolling_route_index=1, rolling_plan_index=1,
                                rolling_endpoint=[5., 6.], rolling_reaches_waypoint=True, rolling_final=True)
            stale_route = envelope(dict(stable, route_waypoints=[[2., 4.], [5., 6.]]), 10.32, joined_path,
                                   rolling_route_index=1, rolling_plan_index=1, rolling_endpoint=[5., 6.],
                                   rolling_reaches_waypoint=True, rolling_final=True)
            recorded_legacy = envelope(legacy, 10.4, [(3., 4.), (5., 6.)])
            ticks = [(10.1, prefix), (10.2, lookahead), (10.31, lookahead), (10.35, promoted),
                     (10.4, stale_route), (10.45, recorded_legacy), (10.5, None)]
            recorder = PlanningRecorder(planning)
            try:
                for seq, (stamp, record) in enumerate(ticks):
                    packet = dict(stamp_s=stamp, sequence_id=seq, packet_binding=str(seq))
                    control_reference = record if record is recorded_legacy else None
                    manual_preview = record if control_reference is None else None
                    self.assertTrue(recorder.submit(packet, None, None, control_reference, None, None, None,
                                                    dt=.05, timing={}, preview_reference=manual_preview))
            finally:
                report = recorder.close()
            self.assertTrue(report["complete"], report)
            cycles = [json.loads(line) for line in (planning / "cycles.jsonl").read_text().splitlines()]
            self.assertIsNone(cycles[0]["reference_binding"])
            self.assertEqual(cycles[0]["manual_preview_reference_binding"], prefix["binding"])
            self.assertNotIn("manual_preview_reference_binding", cycles[-2])
            self.assertEqual(cycles[-2]["reference_binding"], recorded_legacy["binding"])
            references, failures = load_references(Path(demo), self.data, 11.)

        self.assertEqual(failures, [])
        self.assertEqual([(ref["t"], ref.get("rolling", False), ref["points"]) for ref in references], [
            (10.1, True, [(0., 0.), (2., 3.)]), (10.2, True, joined_path[:2]),
            (10.35, True, joined_path[1:]), (10.45, False, [(3., 4.), (5., 6.)])])
