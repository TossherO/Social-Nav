"""Shared buffer leases and read-only scene transport."""
import dataclasses
import unittest
import numpy as np
from interfaces.shared import SharedArrayPool,BufferFull
from perception.environment.shared_scene import ScenePool,read_scene,read_safety_scene
from tests.navigation_fixtures import bundle

class BufferTests(unittest.TestCase):
    def test_goal_bag_can_recover_the_exact_grid_used_by_safety(self):
        import json
        import tempfile
        from pathlib import Path
        from navigation.planning.online import planning_scene
        from perception.environment.layers import load_config
        from perception.environment.scene import SceneInputs
        from runtime.planning_record import PlanningRecorder
        from runtime.session import InteractiveSession

        scene=bundle()
        selected=planning_scene(scene.geometry,clock_domain='runtime_live',settings=load_config()['scene'])
        with tempfile.TemporaryDirectory() as directory:
            run=Path(directory)
            archive=PlanningRecorder(run/'planning')
            session=InteractiveSession(live=True,safety=None,output=run,planning_recorder=archive)
            try:
                session.note_safety_scene(scene)
                self.assertIsNone(session.status()['goal_recording'])
                session.handle('record_goal_evidence',{'enabled':True})
                packet=dict(sequence_id=2,clock_domain='runtime_live',stamp_s=10.,request=None)
                session.publish_goal_recording(packet,None,None,None,None,{'health':0},stamp_mono=1.)
                self.assertEqual(session.status()['goal_recording']['sequence_id'],2)
                session.handle('record_goal_evidence',{'enabled':False})
                self.assertIsNone(session.status()['goal_recording'])
            finally:
                session.close()
                stats=archive.close()
            self.assertTrue(stats['complete'],stats)
            index=json.loads((run/'planning/safety_grids.jsonl').read_text())
            self.assertNotEqual(selected.record['input_fingerprint'],index['saved_scene'])
            self.assertEqual(selected.record['geometry']['layer_binding'],index['grid_layer_binding'])
            restored=SceneInputs.load(run/'planning/scenes'/index['saved_scene'])
            self.assertEqual(restored.record['geometry'],scene.record['geometry'])

    def test_interrupted_pool_handoff_releases_the_received_descriptor(self):
        import os
        import socket
        import tempfile
        from unittest.mock import patch
        from runtime.transport import Connection
        left, right = socket.socketpair()
        with left, right, tempfile.TemporaryFile() as shared_file:
            sender, receiver = Connection(left), Connection(right)
            sender.send_fd(shared_file.fileno())
            fd = receiver.recv_fd()
            left.close()
            with patch.object(receiver, 'recv_fd', return_value=fd), self.assertRaises(EOFError):
                receiver.recv_array_reader()
            with self.assertRaises(OSError):
                os.fstat(fd)

    def test_leases_read_only_and_epoch_reuse(self):
        pool=SharedArrayPool(1,1024);reader=pool.reader()
        ref=pool.publish({'xyz':np.arange(18,dtype=np.float32).reshape(6,3)},readers=['gpu','safety'])
        values=reader.arrays(ref)
        np.testing.assert_array_equal(values['xyz'],np.arange(18).reshape(6,3))
        with self.assertRaises(ValueError):values['xyz'][0,0]=9
        with self.assertRaises(BufferFull):pool.publish({'a':np.ones(3)},readers=['gpu'])
        pool.release(ref,'gpu')
        with self.assertRaises(BufferFull):pool.publish({'a':np.ones(3)},readers=['gpu'])
        pool.release(ref,'safety');values.clear()
        newer=pool.publish({'a':np.ones(3)},readers=['gpu'])
        with self.assertRaises(ValueError):reader.arrays(ref)
        with self.assertRaises(ValueError):pool.release(ref,'gpu')
        pool.release(newer,'gpu');reader.close();pool.close()

    def test_capacity_and_mutated_descriptor_rejected(self):
        pool=SharedArrayPool(1,256);reader=pool.reader()
        with self.assertRaises(BufferFull):pool.publish({'big':np.ones(200)},readers=['x'])
        ref=pool.publish({'x':np.ones(4)},readers=['x'])
        bad=dataclasses.replace(ref,content_sha256='wrong')
        with self.assertRaises(ValueError):reader.arrays(bad)
        with self.assertRaises(RuntimeError):pool.close()
        pool.release(ref,'x');reader.close();pool.close()


class SharedSceneTests(unittest.TestCase):
    def test_native_map_evidence_survives_shared_scene_and_recording(self):
        import tempfile
        from perception.environment.layers import load_config
        from perception.environment.scene import SceneInputs, assemble_scene
        from perception.environment.navigation import navigation_geometry
        from tests.navigation_fixtures import mapped_scan, surveyed_asset

        asset = surveyed_asset()
        config = dict(load_config(), window_m=2.)
        grid = mapped_scan(asset, points=[[2.5,2.5,-.3]], config=config)
        native = grid.layers['map_evidence']
        self.assertNotEqual(native.shape, grid.layers['occupancy'].shape)
        self.assertTrue(native.any())
        scene = assemble_scene(grid, clock_domain='synthetic', settings=config['scene'])
        pool = ScenePool(1, 1024*1024)
        reader = pool.pool.reader()
        description = pool.publish(scene, 'reference')
        try:
            with tempfile.TemporaryDirectory() as directory:
                shared = read_scene(reader, description)
                shared.save(directory)
                del shared
                recorded = SceneInputs.load(directory)
                self.assertEqual(recorded.record, scene.record)
                self.assertEqual(recorded.geometry.metadata['map_evidence_window'], grid.metadata['map_evidence_window'])
                np.testing.assert_array_equal(recorded.geometry.layers['map_evidence'], native)
                navigation_geometry(recorded, asset=asset, check_asset=True)
        finally:
            pool.release(description, 'reference')
            reader.close()
            pool.close()

    def test_safety_rejects_changed_shared_bytes_and_keeps_verified_scene(self):
        from perception.environment.scene import people_observation
        from tests.test_navigation_prediction import tracked_scene,track

        scene=tracked_scene([track()]);pool=ScenePool(1,1024*1024);reader=pool.pool.reader()
        description=pool.publish(scene,'safety')
        leased=description
        try:
            restored,people=read_safety_scene(reader,description)
            self.assertEqual(people,people_observation(scene))
            changed=dict(description,record=dict(description['record'],people={'status':'missing'}))
            with self.assertRaisesRegex(ValueError,'Scene metadata changed'):
                read_safety_scene(reader,changed)
            layer=restored.geometry.layers['occupancy']
            with self.assertRaises(ValueError):layer.setflags(write=True)
            ref=description['frame']
            occupancy=dict(ref.arrays)['geometry/occupancy']
            offset=ref.slot*pool.pool.slot_bytes+occupancy.offset
            pool.pool.mapping[offset]^=1
            with self.assertRaisesRegex(ValueError,'Shared frame contents changed'):
                read_safety_scene(reader,description)
            pool.release(description,'safety');leased=None
            leased=pool.publish(bundle(np.full(layer.shape,100,dtype=layer.dtype)),'safety')
            self.assertEqual(leased['frame'].slot,ref.slot)
            self.assertGreater(leased['frame'].epoch,ref.epoch)
            with self.assertRaisesRegex(ValueError,'Stale, foreign or unsealed'):
                read_safety_scene(reader,description)
            # A consumer can retain the accepted scene after the same slot is reused.
            restored.verify()
            np.testing.assert_array_equal(layer,scene.geometry.layers['occupancy'])
        finally:
            if leased is not None:pool.release(leased,'safety')
            reader.close();pool.close()

    def test_embedded_people_restore_bound_clock_and_health_without_losing_tracks(self):
        from perception.environment.scene import assemble_scene,people_observation
        from perception.environment.layers import load_config
        from tests.test_navigation_prediction import tracked_scene,track
        scene=tracked_scene([track()]);people=people_observation(scene)
        restored=assemble_scene(scene.geometry,clock_domain=scene.record['clock_domain'],people=people,settings=load_config()['scene'])
        self.assertEqual(restored.record['people'],scene.record['people'])
        with self.assertRaises(ValueError):
            scene.record['people']['status']='missing';people_observation(scene)

    def test_bound_scene_arrays_are_read_only_and_not_serialized(self):
        scene=bundle();pool=ScenePool(1,1024*1024);reader=pool.pool.reader()
        description=pool.publish(scene,'reference')
        restored=read_scene(reader,description)
        self.assertEqual(restored.record['input_fingerprint'],scene.record['input_fingerprint'])
        self.assertFalse(restored.geometry.layers['occupancy'].flags.writeable)
        self.assertNotIn('scene',description)
        with self.assertRaises(ValueError):restored.geometry.layers['occupancy'][0,0]=100
        del restored
        pool.release(description,'reference');reader.close();pool.close()

