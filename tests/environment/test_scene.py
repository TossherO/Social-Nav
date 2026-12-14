"""Assembly, recording and reuse of scene observations."""

import json
import tempfile
import threading
import unittest
from pathlib import Path

import numpy as np

from perception.environment.layers import load_config
from perception.environment.scans import AsyncScanJournal, ScanJournal, read_scans, sealed_scan_summary
from perception.environment.scene import assemble_scene, latest_past
from perception.mapping_localization.coverage import PriorCoverage
from perception.mapping_localization.experiment import compare_events

from tests.fixtures.scenes import match, person, pose, rgb, snapshot


class SceneTests(unittest.TestCase):
    def setUp(self):
        self.settings=load_config()['scene']

    def assemble(self, **kwargs):
        return assemble_scene(snapshot(),clock_domain='synthetic',settings=self.settings,**kwargs)

    def test_latest_past_does_not_choose_future_or_hide_a_recent_failure(self):
        good=person(9.8);bad=dict(person(9.9),health='invalid')
        self.assertIs(latest_past([good,bad,person(10.1)],10.),bad)
        result=self.assemble(rgb=rgb(),people=bad).record
        self.assertEqual(result['health'],'degraded')
        self.assertEqual(result['people']['reason'],'people_localization_unavailable')
        self.assertNotIn('data',result['people'])

    def test_valid_empty_people_remain_distinct_from_missing_and_unknown_geometry(self):
        scene=self.assemble(rgb=rgb(),people=person()).record
        self.assertEqual(scene['health'],'valid')
        self.assertEqual(scene['people']['data']['generation'],7)
        self.assertEqual(scene['generation'],0)
        self.assertEqual(scene['people']['data']['tracks'],[])
        self.assertFalse(scene['navigation_reachability_verified'])
        self.assertEqual(self.assemble(rgb=rgb()).record['people']['status'],'missing')

    def test_actual_ros_wire_uint8_arrays_roundtrip_to_bound_layers(self):
        import io
        try:
            from social_nav_environment.msg import EnvironmentGrid
        except ImportError:
            self.skipTest('Generated ROS messages unavailable; source ros1_env.sh')
        from perception.environment.scene import snapshot_from_message
        message=EnvironmentGrid()
        current=snapshot();meta=current.metadata
        message.snapshot_id=meta['snapshot_id'];message.session_id=meta['session_id'];message.generation=0
        message.header.frame_id='odom';message.header.stamp.secs=10
        message.info.height,message.info.width=meta['shape'];message.info.resolution=meta['resolution']
        message.info.origin.position.x,message.info.origin.position.y=meta['origin_xy']
        message.metadata_json=json.dumps(meta)
        for name in ('occupancy','ground_z','ground_support','observed','last_observed','coverage',
                     'obstacle_min_z','obstacle_max_z','clearance','unknown_distance','frontier'):
            values=current.layers.get(name,np.zeros(meta['shape']))
            if name in ('ground_support','observed','frontier'):
                values=values.astype(np.uint8)
            setattr(message,name,values.ravel().tolist())
        buffer=io.BytesIO();message.serialize(buffer)
        received=EnvironmentGrid().deserialize(buffer.getvalue())
        self.assertIsInstance(received.observed,bytes)
        restored=snapshot_from_message(received)
        np.testing.assert_array_equal(restored.layers['occupancy'],current.layers['occupancy'])
        self.assertEqual(restored.layers['observed'].dtype,bool)

    def test_future_stale_clocks_and_local_lifecycles_are_not_merged(self):
        for change,reason in [(dict(stamp_s=10.1),'future_or_stale_people'),
                              (dict(stamp_s=8.),'future_or_stale_people'),
                              (dict(clock_domain='other'),'people_clock_mismatch'),
                              (dict(localization_binding=dict(session_id='other',generation=0,frame_id='odom')),
                               'people_localization_lifecycle_mismatch'),
                              (dict(pose_stamp_s=10.),'people_pose_time_invalid')]:
            scene=self.assemble(rgb=rgb(),people=dict(person(),**change)).record
            self.assertEqual(scene['people']['reason'],reason)
        for stamp in (10.1,9.):
            self.assertEqual(self.assemble(rgb=rgb(stamp)).record['rgb']['status'],'missing')

    def test_invalid_local_geometry_clears_people_even_with_previous_valid_input(self):
        current=snapshot();current.metadata.update(geometry_status='LOCAL_INVALID',world_from_lidar=None)
        scene=assemble_scene(current,clock_domain='synthetic',settings=self.settings,rgb=rgb(),people=person())
        self.assertEqual(scene.record['health'],'invalid')
        self.assertNotIn('data',scene.record['people'])


class MixedCoverageTests(unittest.TestCase):
    def coverage(self):
        return PriorCoverage(dict(frame_id='map',map_asset_fingerprint='asset',source='synthetic_interface',
            regions_xy=[[[20,-2],[22,-2],[22,2],[20,2]],[[24,-2],[30,-2],[30,2],[24,2]]]),asset_fingerprint='asset')

    def test_loss_and_reentry_require_fresh_matches_and_independent_association_generation(self):
        events=[]
        for index,x in enumerate([1,1.1,1.2,2.5,2.6,4,4.1,4.2,4.3]):
            stamp=round(1+index*.1,2)
            front=pose(stamp);front['position']=[x,0,0]
            measured=match(stamp);measured.update(position=[x,0,0],map_position=[20+x,0,0])
            events.extend([dict(kind='frontend',row=front),dict(kind='match',row=measured)])
        result=compare_events(events,coverage=self.coverage(),source='roll_fast_lio',max_map_age=.4,confirm_matches=2)
        self.assertTrue(result['local_pose_and_lifecycle_unchanged'])
        rows=result['records']
        self.assertEqual(rows[2]['masked'],'PRIOR_ASSOCIATED')
        self.assertEqual(rows[3]['coverage'],'OUTSIDE_COVERAGE')
        self.assertEqual(rows[6]['masked'],'ASSOCIATING')
        self.assertEqual(rows[7]['masked'],'PRIOR_ASSOCIATED')
        self.assertEqual(rows[7]['association_generation'],1)
        self.assertTrue(all(r['health']==0 and r['session_id']=='front' and r['generation']==0 for r in rows))

    def test_coverage_does_not_claim_free_space_and_rejects_asset_frame_mismatch(self):
        coverage=self.coverage()
        self.assertTrue(coverage.contains([21,0,0],'map'))
        self.assertFalse(coverage.contains([23,0,0],'map'))
        with self.assertRaises(ValueError):coverage.contains([21,0,0],'odom')
        with self.assertRaises(ValueError):PriorCoverage(coverage.record,asset_fingerprint='changed')


class RecordingTests(unittest.TestCase):

    def test_archive_freezes_inputs_and_drains_before_sealing(self):
        entered,release=threading.Event(),threading.Event()
        class SlowJournal(ScanJournal):
            def append(self,*args):
                entered.set();release.wait(2);return super().append(*args)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'scans.sqlite'
            journal=AsyncScanJournal(path,load_config()['scan_recording'],{},writer_factory=SlowJournal)
            points=np.array([[1.,0,.5]],np.float32);metadata=dict(rays_used=False,ray_origin_model='hits_only')
            try:
                self.assertTrue(journal.submit(points,np.eye(4),10**9,metadata))
                self.assertTrue(entered.wait(1));points[:]=99;metadata['rays_used']=True
                self.assertEqual(journal.summary()['pending'],1)
            finally:release.set();journal.close()
            records=list(read_scans(path))
            np.testing.assert_array_equal(records[0][1]['points'],[[1.,0,.5]])
            self.assertFalse(records[0][0]['rays_used'])
            self.assertEqual(journal.summary()['state'],'sealed')
            self.assertEqual(sealed_scan_summary(path)['records'],1)
            self.assertFalse(journal.submit(points,np.eye(4),2*10**9,metadata))

    def test_overflow_is_nonblocking_explicit_and_never_sealed(self):
        entered,release=threading.Event(),threading.Event()
        class SlowJournal(ScanJournal):
            def append(self,*args):
                entered.set();release.wait(2);return super().append(*args)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'scans.sqlite'
            journal=AsyncScanJournal(path,dict(load_config()['scan_recording'],queue_size=1),{},writer_factory=SlowJournal)
            args=(np.ones((1,3),np.float32),np.eye(4),10**9,dict(rays_used=False))
            try:
                self.assertTrue(journal.submit(*args));self.assertTrue(entered.wait(1))
                self.assertFalse(journal.submit(args[0],args[1],2*10**9,args[3]))
                self.assertEqual(journal.summary()['state'],'failed')
            finally:
                release.set()
                with self.assertRaisesRegex(RuntimeError,'archive failed'):journal.close()
            with self.assertRaisesRegex(ValueError,'sealed'):sealed_scan_summary(path)

    def test_writer_failure_is_explicit_and_unsealed(self):
        class BrokenJournal(ScanJournal):
            def append(self,*args):raise OSError('simulated disk failure')
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'scans.sqlite'
            journal=AsyncScanJournal(path,load_config()['scan_recording'],{},writer_factory=BrokenJournal)
            journal.submit(np.ones((1,3),np.float32),np.eye(4),10**9,dict(rays_used=False))
            with self.assertRaisesRegex(RuntimeError,'simulated disk failure'):journal.close()
            with self.assertRaises(ValueError):list(read_scans(path))
