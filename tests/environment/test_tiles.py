"""Streaming map tiles and exporting multiple maps."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from perception.environment.fusion import fuse_scans, fuse_scans_tiled
from perception.environment.layers import GridSnapshot, load_config
from perception.environment.maps import static_geometry
from perception.environment.poses import PoseBuffer, PoseTimeline
from perception.environment.scans import ScanJournal, read_scans, sealed_scan_summary

from tests.fixtures.mapping import registered_map_inputs, write_parent_map
from tests.fixtures.scenes import observation


class TiledFusionTests(unittest.TestCase):

    def test_global_and_tiled_evidence_match_with_people_and_adaptive_split(self):
        config = load_config()
        axis = np.arange(-2.5, 2.5, .1)
        x, y = np.meshgrid(axis, axis)
        ground = np.c_[x.ravel(), y.ravel(), np.full(x.size, -1.)]
        person = np.array([[1.45, -.05, -.5], [1.5, 0, 0], [1.55, .05, .3]])
        wall = np.c_[np.full(30, 2.), np.linspace(-1, 1, 30), np.linspace(-.8, .7, 30)]
        points = np.r_[ground, person, wall].astype(np.float32)
        candidate = static_geometry(points, [[0, 0, 0]], config, map_id='map', frame='map', stamp=1.)
        times = (1., 1.6, 2.2, 2.8)
        rows = [dict(stamp_s=t, stamp_ns=int(t*1e9), position=[0, 0, 0],
                     quaternion_xyzw=[0, 0, 0, 1], session_id='local', generation=0, frame_id='odom', health=0) for t in times]
        timeline = PoseTimeline(rows, config['poses'], [[1., 0, 0, 0, 0, 0, 0, 0, 0]])

        class People:
            reference = dict(people_sha256='synthetic')
            manifest = dict(clock_domain='synthetic')
            def at(self, stamp): return observation(stamp)

        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'scans.sqlite'
            writer = ScanJournal(path, config['scan_recording'], {})
            meta = dict(session_id='local', generation=0, frame_id='odom', rays_used=True,
                        ray_origin_model='pose_interpolated_origins')
            for stamp in times:
                writer.append(points, np.eye(4), int(stamp*1e9), meta, np.zeros_like(points))
            writer.close()
            # The voxel limit forces both a multi-tile split and a failed
            # single-tile attempt, without fragmenting the map down to cells.
            for mode, people in (('none', None), ('geometric', None), ('geometric', People())):
                kwargs = dict(filter_mode=mode, people=people, candidate_points=points)
                reference = fuse_scans(candidate, path, timeline, config, {}, **kwargs)
                for tile_size in ((2., 20.) if mode == 'geometric' else (2.,)):
                    with self.subTest(mode=mode, people=people is not None, tile_size=tile_size):
                        settings = dict(config['static'], tile_size_m=tile_size)
                        if mode == 'geometric':
                            settings['max_voxels'] = 1800
                        result = fuse_scans_tiled(candidate, path, timeline, dict(config, static=settings), {}, **kwargs)
                        fusion = result.metadata['fusion']
                        self.assertEqual(fusion['initial_tiles'] == 1, tile_size == 20.)
                        if mode == 'geometric':
                            self.assertGreater(fusion['adaptive_splits'], 0)
                        for key, layer in reference.layers.items():
                            np.testing.assert_allclose(result.layers[key], layer, rtol=0, atol=1e-6, err_msg=key)
                        for key in ('evidence_scans', 'unbound_scans', 'ray_scans'):
                            self.assertEqual(result.metadata[key], reference.metadata[key])
                        if mode == 'geometric':
                            for key in ('counts', 'geometric_rejected_endpoints'):
                                self.assertEqual(result.metadata['dynamic_filter'][key], reference.metadata['dynamic_filter'][key])


def row(ns, *, health=0, session='local', generation=0):
    return dict(stamp_ns=ns, stamp_s=ns/1e9, position=[0,0,0], quaternion_xyzw=[0,0,0,1],
                session_id=session, generation=generation, frame_id='odom', child_frame_id='rslidar', health=health)


class StreamingTests(unittest.TestCase):

    def test_journal_keeps_exact_origins_and_refuses_unsealed_or_over_budget_data(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'scans.sqlite'
            settings=dict(max_records=1,max_bytes=100000)
            writer=ScanJournal(path,settings,dict(source='test'))
            meta=dict(session_id='local',generation=0,frame_id='odom',rays_used=True,ray_origin_model='pose_interpolated_origins')
            points=np.array([[1,0,.5],[2,0,1]],np.float32)
            origins=np.array([[0,0,0],[.1,0,0]],np.float32)
            writer.append(points,np.eye(4),10**9,meta,origins,[-.5,99.5])
            with self.assertRaises(ValueError):list(read_scans(path))
            with self.assertRaises(ValueError):writer.append(points,np.eye(4),2*10**9,meta,origins,[0,100])
            writer.close()
            self.assertEqual(sealed_scan_summary(path)['records'],1)
            record,data=next(read_scans(path))
            self.assertEqual(record['stamp_ns'],10**9)
            np.testing.assert_array_equal(data['origins'],origins)
            np.testing.assert_array_equal(data['offset_ms'],[-.5,99.5])

    def test_live_pose_history_is_causal_breaks_on_failure_and_retires_old_sessions(self):
        poses=PoseBuffer(load_config()['poses'])
        poses.add(row(10**9));poses.add(row(1100000000,health=2));poses.add(row(1200000000))
        self.assertEqual(poses.at(1050000000)['segment'],1)
        self.assertIsNone(poses.at(1150000000))
        self.assertEqual(poses.at(1250000000)['segment'],2)
        self.assertIsNone(poses.at(2*10**9))
        poses.add(row(2*10**9,session='new'))
        self.assertFalse(poses.add(row(2100000000)))
        self.assertIsNone(poses.at(1250000000))


class MultiSurveyTests(unittest.TestCase):

    def test_full_export_adopts_supported_ground_and_protects_final_features(self):
        from perception.environment.multi_export import export_registered_multi_environment
        from perception.environment.storage import StaticEnvironmentMap
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); old=write_parent_map(root)
            shape=(3,3); ground=np.zeros(shape,np.float32); support=np.ones(shape,bool)
            ground[2,1:]=np.nan; support[2,1:]=False
            layers=dict(occupancy=np.full(shape,-1,np.int8),observed=np.zeros(shape,bool),
                last_observed=np.full(shape,np.nan),coverage=np.zeros(shape,np.float32),
                obstacle_min_z=np.full(shape,np.nan,np.float32),obstacle_max_z=np.full(shape,np.nan,np.float32),
                endpoint_count=np.zeros(shape,np.int32),ground_z=ground,ground_support=support,
                clearance=np.full(shape,np.nan,np.float32),unknown_distance=np.zeros(shape,np.float32),
                frontier=np.zeros(shape,bool))
            for cell in ((0,0),(0,1),(2,0)):
                layers['occupancy'][cell]=100;layers['observed'][cell]=True
                layers['obstacle_min_z'][cell]=.4;layers['obstacle_max_z'][cell]=.6
            meta=dict(snapshot_id='candidate',map_id='test',frame_id='map',shape=list(shape),origin_xy=[0.,0.],
                      resolution=.1,stamp_s=1.,entity_type='map',map_type='static_environment_map')
            candidate=GridSnapshot(meta,layers)
            def source(evidence, reference, *unused):
                start=10. if evidence=='old' else 20.
                fingerprint={'id':evidence}
                return dict(path=Path(evidence),timeline=SimpleNamespace(times=np.array([start,start+1]),
                    sensor_positions=np.array([[0.,0.,1.]])), bag=Path(evidence+'.bag'),
                    evidence=Path(evidence+'-evidence'),reference=Path(evidence+'-reference'),
                    source=dict(bag_fingerprint=fingerprint,scans_fingerprint=fingerprint,
                    evidence_run_fingerprint=fingerprint,evidence_records_fingerprint=fingerprint,
                    reference_run_fingerprint=fingerprint,reference_records_fingerprint=fingerprint,
                    evidence_run={'path':evidence}))
            def ground_scan(candidate, path, *unused, **kwargs):
                floor=ground.copy(); valid=support.copy()
                if str(path)=='new':floor[2,2]=.03; valid[2,2]=True
                return GridSnapshot(dict(candidate.metadata,ground_scan_diagnostics={}),
                                    dict(ground_z=floor,ground_support=valid))
            def fusion(seed, path, *unused, **kwargs):
                self.assertTrue(kwargs['require_repeated_evidence'])
                self.assertEqual(len(kwargs['candidate_points']),0)
                np.testing.assert_array_equal(seed.layers['occupancy'],-1)
                result={k: v.copy() for k,v in seed.layers.items()}
                result['last_observed']=np.full(shape,np.nan);result['coverage']=np.zeros(shape,np.float32)
                old=str(path)=='old'
                for cell in ((0,0),(0,1),(1,1),(2,0)):
                    result['occupancy'][cell]=100 if (old and cell==(1,1)) else 0
                    result['observed'][cell]=True;result['last_observed'][cell]=10. if old else 20.
                    result['coverage'][cell]=.5 if cell==(2,0) else 1.
                if old:
                    result['obstacle_min_z'][1,1]=.4;result['obstacle_max_z'][1,1]=.6
                return GridSnapshot(dict(fusion={},evidence_scans=4,unbound_scans=0,ray_scans=4),result)
            feature_times=np.full(shape,np.nan);feature_times[0,0]=25.;feature_times[2,0]=5.
            with patch('perception.environment.multi_export._registered_source',side_effect=source), \
                    patch('perception.environment.multi_export.static_geometry',return_value=candidate), \
                    patch('perception.environment.multi_export._map_feature_times',return_value=feature_times), \
                    patch('perception.environment.multi_export.file_fingerprint',side_effect=lambda path:{'id':'old' if 'old' in str(path) else 'new'}), \
                    patch('perception.environment.incremental.scan_ground',side_effect=ground_scan), \
                    patch('perception.environment.incremental.fuse_scans_tiled',side_effect=fusion):
                export_registered_multi_environment(old,['new','old'],['nr','or'],root/'out',config=load_config())
            result=StaticEnvironmentMap(root/'out')
            merged=result.snapshot.layers
            self.assertEqual(merged['occupancy'][1,1],0)
            self.assertEqual(merged['survey_index'][1,1],1)
            self.assertEqual(merged['last_observed'][1,1],20.)
            for cell in ((0,0),(0,1),(2,0)):
                self.assertEqual(merged['occupancy'][cell],100)
                self.assertTrue(np.isnan(merged['last_observed'][cell]))
            self.assertTrue(merged['ground_support'][2,2])
            self.assertAlmostEqual(merged['ground_z'][2,2],.03)
            self.assertFalse(merged['ground_support'][2,1])
            self.assertEqual([s['evidence_run']['path'] for s in result.manifest['source']['surveys']],['old','new'])

    def test_real_paired_survey_export_keeps_time_and_source_bindings(self):
        from perception.environment.multi_export import export_registered_multi_environment
        from perception.mapping_localization.results import file_fingerprint,map_fingerprint
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); first=root/'first';second=root/'second';first.mkdir();second.mkdir()
            old,mapping1,reference1=registered_map_inputs(first)
            _,mapping2,reference2=registered_map_inputs(second)
            bag=second/'input.bag';bag.write_bytes(b'different bag')
            for folder in (mapping2,reference2):
                path=folder/'localization.jsonl'
                records=[json.loads(line) for line in path.read_text().splitlines()]
                for row in records:
                    row['stamp_s']+=100.;row['stamp_ns']+=100_000_000_000
                path.write_text(''.join(json.dumps(row)+'\n' for row in records))
            original=mapping2/'environment/scans.sqlite'; data=list(read_scans(original))
            original.unlink();writer=ScanJournal(original,load_config()['scan_recording'],{})
            for record,arrays in data:
                stamp=record.pop('stamp_ns')+100_000_000_000
                writer.append(arrays['points'],arrays['local_from_lidar'],stamp,record,
                              arrays.get('origins'),arrays.get('offset_ms'))
            writer.close()
            for folder in (mapping2,reference2):
                path=folder/'run.json';record=json.loads(path.read_text())
                record['playback']['bag_fingerprint']=file_fingerprint(bag)
                if folder==reference2:record['playback']['map_fingerprint']=map_fingerprint(old)
                else:record['environment_scans_fingerprint']=file_fingerprint(original)
                path.write_text(json.dumps(record))
            result=export_registered_multi_environment(old,[mapping2,mapping1],[reference2,reference1],root/'out')
            sessions=result['source']['surveys']
            self.assertEqual([s['recorded_scans'] for s in sessions],[6,6])
            self.assertEqual([s['observation_interval_s'][0] for s in sessions],[200.,300.])
            self.assertTrue((root/'out/layers.npz').is_file())
