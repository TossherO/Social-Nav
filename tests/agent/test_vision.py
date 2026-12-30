"""Map overlays, saved images, camera geometry and line of sight."""

import base64
import copy
import io
import json
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from decision.agent.core.model import input_estimate
from decision.agent.core.trajectory import Trajectory
from decision.agent.tools.places import Catalog
from decision.agent.tools.sensors import sensor_context
from decision.agent.tools.spatial import (
    ReferenceMap, SpatialView, map_font, semantic_label_layout, static_sightline,
)
from navigation.planning.footprint import VehicleGeometry
from perception.environment.layers import GridSnapshot

from tests.fixtures.agent import reply
from tests.fixtures.sessions import VisualContextCase


class VisualContextTests(VisualContextCase):

    def test_static_prefix_contains_all_fixed_annotations_and_survives_task_and_pose_changes(self):
        first = self.request()
        reference = first['messages'][1]
        metadata = json.loads(reference['content'][0]['text'])['reference']
        self.assertEqual(max(metadata['image_size']),2048)
        self.assertGreater(metadata['image_size'][0],metadata['image_size'][1])
        self.assertTrue(metadata['annotations']['regions'])
        self.assertIn('front_window',[p['place_id'] for p in metadata['annotations']['points']])
        self.assertEqual([p['place_id'] for p in metadata['annotations']['points']],list(self.session.catalog.places))
        self.assertIsNone(next(p for p in metadata['annotations']['points'] if p['place_id']=='mission_start')['pose'])
        data = base64.b64decode(reference['content'][1]['image_url']['url'].split(',',1)[1])
        self.assertEqual(list(Image.open(io.BytesIO(data)).size),metadata['image_size'])
        self.nav.state.update(stamp_s=11.,pose=[4.5,4.,.2])
        self.session.event('replace','去另一个位置')
        second = self.request()
        self.assertEqual(reference,second['messages'][1])
        self.assertNotEqual(first['messages'][-1],second['messages'][-1])
        self.assertEqual(first['messages'][2]['content'],'先到电梯口再到大厅')

    def test_raster_samples_match_metric_cells_including_rotated_overlay_and_outside(self):
        from decision.agent.tools.spatial import sample_cells, se2
        data = np.array([[-1, 0, 100], [100, -1, 0]], np.int8)
        grid = GridSnapshot(dict(origin_xy=[1.,-1.],resolution=.5,shape=[2,3]),dict(occupancy=data))
        x = np.array([1.25, 1.75, 2.25])
        y = np.array([-.75, -.25])
        values, valid = sample_cells(grid,x[None,:],y[:,None])
        np.testing.assert_array_equal(values,data)
        self.assertTrue(valid.all())
        # Local +x maps to global +y, local +y to global -x.
        values, valid = sample_cells(grid,(y+1)[None,:],(2.5-x)[:,None],se2([2.5,-1.,np.pi/2]))
        np.testing.assert_array_equal(values,data.T)
        self.assertTrue(valid.all())
        values, valid = sample_cells(grid,np.array([1.,2.,2.5,.99]),np.array([-1.,-.75,-.5,-.5]))
        np.testing.assert_array_equal(valid,[True,True,False,False])
        np.testing.assert_array_equal(values[valid],[-1,100])

    def test_current_three_images_and_reference_map_are_separate_and_source_bound(self):
        body = self.request()
        self.assertEqual(sum(p['type']=='image_url' for p in body['messages'][-1]['content']),3)
        self.assertEqual(sum(p['type']=='image_url' for m in body['messages'] if isinstance(m.get('content'),list)
                             for p in m['content']),4)
        view = self.session.spatial_view.record
        self.assertEqual(view['image_roles'],['trajectory_global_overview','target_or_robot_static_crop'])
        self.assertEqual(view['source_stamp_s'],10.)
        self.assertEqual(view['trajectory']['sample_count'],1)
        self.assertEqual(self.store.db.execute("SELECT COUNT(*) FROM events WHERE kind='reference_map_prepared'").fetchone()[0],1)
        state=json.loads(body['messages'][-1]['content'][0]['text'])['state']
        self.assertIn('occupancy',state['visual_inputs']['map_legend'])
        self.assertIn('camera',state['visual_inputs']['map_legend'])
        current_images=[part['image_url']['url'] for part in body['messages'][-1]['content']
                        if part['type']=='image_url']
        self.assertEqual(tuple(base64.b64decode(url.split(',',1)[1]) for url in current_images[1:]),
                         self.session.spatial_view.images)
        for data in self.session.spatial_view.images:
            self.assertEqual(max(Image.open(io.BytesIO(data)).size),1024)

    def test_crop_keeps_annotations_and_live_pose_without_changing_local_request(self):
        cells=np.full((100,100),-1,np.int8);cells[30:50,40:60]=0
        grid=GridSnapshot(dict(self.grid.metadata,shape=[100,100]),dict(occupancy=cells))
        value=dict(scope='simulation',map_condition='complete',frame_id='sim_odom',floor_id='unit',access={},
            places=[dict(place_id='p',name='object',aliases=[],reference='base_link',pose=[8.,8.])],
            regions=[dict(region_id='r',name='area',polygon=[[1,1],[2,1],[1,2]])])
        catalog=Catalog(value);reference=ReferenceMap.build(catalog,grid)
        self.assertTrue(reference.record['display_crop']['annotation_expanded'])
        bounds=reference.record['bounds']
        self.assertLessEqual(bounds[0],1.);self.assertGreaterEqual(bounds[2],8.)
        request=[7.,7.,9.,9.]
        view=SpatialView.build(catalog,dict(global_grid=grid,scene=None,pose=[12.,3.,0.],stamp_s=10.,clock_domain='synthetic'),bounds=request)
        self.assertTrue(view.record['display_crop']['live_positions_expanded'])
        self.assertGreater(view.record['overview_bounds'][2],12.)
        self.assertEqual(view.record['full_bounds'],[0.,0.,10.,10.])
        self.assertEqual(view.record['local_bounds'],request)

    def test_dense_point_and_region_labels_are_separate_with_leaders(self):
        entries=[dict(anchor=p,text=t,color='#a41b3d',point=True) for p,t in [
            ((390,280),'P1 电梯1'),((450,280),'P2 电梯2'),((390,330),'P3 电梯3'),((450,330),'P4 电梯4')]]
        entries.append(dict(anchor=(390,270),text='R1 电梯区',color='#14723b',point=False,
            region_bounds=np.array([390,270,450,350])))
        layout=semantic_label_layout(entries,map_font(20),(0,0,800,600),1.)
        self.assertEqual(len(layout),5)
        for i,a in enumerate(layout):
            self.assertNotEqual(a['anchor'],a['end'])
            for b in layout[i+1:]:
                x,y=a['box'],b['box']
                self.assertFalse(x[0]<y[2] and x[2]>y[0] and x[1]<y[3] and x[3]>y[1])
                def cross(p,q,r):return (q[0]-p[0])*(r[1]-p[1])-(q[1]-p[1])*(r[0]-p[0])
                self.assertFalse(cross(a['anchor'],a['end'],b['anchor'])*cross(a['anchor'],a['end'],b['end'])<0 and
                                 cross(b['anchor'],b['end'],a['anchor'])*cross(b['anchor'],b['end'],a['end'])<0)

    def test_keyframe_requires_consumed_current_rgb_and_preserves_source_after_recall(self):
        self.session.prompt()
        identity = self.session.observation.record['observation_id']
        rejected = self.session.call('save_keyframe',observation_id=identity,reason='没有模型上下文')
        self.assertEqual(rejected['status'],'refused')
        context = self.session.context()
        self.nav.state['stamp_s'] = 14.
        rejected = self.session.call('save_keyframe',_context=context,observation_id='other',reason='其他观察')
        self.assertEqual(rejected['status'],'refused')
        result = self.session.call('save_keyframe',_context=context,observation_id=identity,reason='模型延迟后保存')
        self.assertEqual(result['status'],'saved')
        saved = result['keyframe']
        self.nav.state['stamp_s'] = 15.
        result = self.session.call('read_keyframe',keyframe_id=saved['keyframe_id'])
        self.assertEqual(result['keyframe'],saved)
        self.assertEqual(saved['source_stamp_s'],10.)
        self.assertTrue(saved['historical_only'])
        self.assertFalse(saved['proves_arrival'])
        self.assertIsNone(self.session.skill.record['handle'])

    def test_saved_images_are_bounded_recallable_and_do_not_count_base64_as_history_text(self):
        saved = []
        for stamp in (10.,11.,12.):
            self.nav.state['stamp_s'] = stamp
            saved.append(self.save())
        body = self.request()
        self.assertEqual(len(self.session.prompt()['keyframes']),2)
        self.assertEqual(sum(p['type']=='image_url' for m in body['messages'] if isinstance(m.get('content'),list)
                             for p in m['content']),6)
        self.assertNotIn('data:image',json.dumps(self.session.conversation.messages()))
        self.assertEqual(len(self.session.keyframes.index(1)),3)
        response = reply('read_keyframe',keyframe_id=saved[0]['keyframe_id'])
        result = self.session.call('read_keyframe',**response.action['arguments'])
        self.session.conversation.commit(response,result,keyframe=result['keyframe'])
        self.assertIn(saved[0]['keyframe_id'],self.session.prompt()['keyframes'])
        self.session.conversation.max_exchanges = 1
        self.session.conversation.notice('trim_fixture')
        self.assertEqual(self.session.prompt()['keyframes'],{})
        self.assertEqual(len(self.session.keyframes.index(1)),3)

    def test_tampered_keyframe_and_other_task_revision_are_rejected(self):
        saved = self.save()
        with self.store.db:
            self.store.db.execute('UPDATE keyframes SET image=? WHERE keyframe_id=?',(b'changed',saved['keyframe_id']))
        with self.assertRaises(ValueError):self.session.keyframes.read(saved['keyframe_id'],1)
        self.session.event('replace','新任务')
        self.assertEqual(self.session.call('read_keyframe',keyframe_id=saved['keyframe_id'])['status'],'unavailable')

    def test_budget_accepts_six_real_images_and_rejects_extra_images(self):
        self.save();self.nav.state['stamp_s']=11.;self.save()
        body = self.request()
        self.assertLess(input_estimate(body['messages'],body['tools']),131072)
        oversized = copy.deepcopy(body['messages'])
        oversized[-1]['content'].append(copy.deepcopy(body['messages'][1]['content'][1]))
        with self.assertRaises(ValueError):input_estimate(oversized,body['tools'])


class TrajectoryTests(unittest.TestCase):

    def test_invalid_localization_gaps_and_identity_changes_never_join_segments(self):
        trail = Trajectory(capacity=4)
        state = dict(stamp_s=10.,clock_domain='source',session_id='one',generation=0,frame_id='map',
                     pose=[0.,0.,0.],localization_status='valid',source='measured_fixture')
        trail.update(state,'map')
        state.update(stamp_s=11.,pose=[1.,0.,0.]);trail.update(state,'map')
        state.update(stamp_s=12.,localization_status='invalid');trail.update(state,'map')
        state.update(stamp_s=13.,localization_status='valid',pose=[3.,0.,0.]);trail.update(state,'map')
        state.update(stamp_s=14.,generation=1,pose=[4.,0.,0.]);trail.update(state,'map')
        segments = trail.snapshot(frame_id='map',clock_domain='source',now=13.5)
        self.assertEqual([len(s['samples']) for s in segments],[2,1])
        state.update(stamp_s=20.,pose=[10.,0.,0.]);trail.update(state,'map')
        samples = [p for s in trail.snapshot(frame_id='map',clock_domain='source',now=20.) for p in s['samples']]
        self.assertEqual(len(samples),4)
        self.assertEqual([p['stamp_s'] for p in samples],[11.,13.,14.,20.])
        state.update(stamp_s=21.,map_binding={'map_id':'different'});trail.update(state,'map')
        self.assertEqual(len(trail.segments),1)


class StaticSightlineTests(unittest.TestCase):
    def test_raycast_reports_intervening_occupancy_and_target_cell_separately(self):
        cells = np.zeros((3, 7), np.int8)
        cells[1, [2, 4, 5]] = [-1, 100, 100]
        grid = GridSnapshot(dict(origin_xy=[10., 20.], resolution=.25), dict(occupancy=cells))
        start = [10.125, 20.375]

        result = static_sightline(grid, start, [11.375, 20.375])
        self.assertEqual(result, dict(status='occupied', endpoint_status='occupied',
            nearest_obstruction_distance_m=.875, first_unknown_distance_m=.375))

        result = static_sightline(grid, [10.875, 20.375], [11.125, 20.375])
        self.assertEqual(result, dict(status='clear', endpoint_status='occupied',
            nearest_obstruction_distance_m=None, first_unknown_distance_m=None))

        result = static_sightline(grid, start, [10.875, 20.375])
        self.assertEqual(result, dict(status='unknown', endpoint_status='free',
            nearest_obstruction_distance_m=None, first_unknown_distance_m=.375))


class CandidateSightlineTests(unittest.TestCase):

    def test_explicit_point_uses_camera_origin_and_preserves_candidate_footprints(self):
        fixture = VisualContextCase()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        cells = np.zeros((100, 140), np.int8)
        cells[40, 47] = 100
        grid = GridSnapshot(fixture.grid.metadata, dict(occupancy=cells))
        geometry = VehicleGeometry([[-.05,-.05],[.05,-.05],[.05,.05],[-.05,.05]],
                                   np.eye(4), source='fixture', assumed=False)
        sensors = dict(status='configured', camera=dict(position_m=[.4,-.45,0.],
            view=dict(status='approximate_pinhole', edge_yaw_rad=[.5,-.5])))
        inputs = dict(global_grid=grid, scene=None, pose=[4.,4.5,0.], stamp_s=10.,
                      clock_domain=fixture.nav.clock_domain, geometry=geometry, sensors=sensors)
        fixture.nav.spatial_inputs = lambda: inputs
        session = fixture.session
        session.call('query_map')
        view_id = session.spatial_view.record['view_id']
        args = dict(pose=inputs['pose'], view_id=view_id)

        with patch('decision.agent.core.session.static_sightline', wraps=static_sightline) as raycast:
            ordinary = session.call('check_candidate', **args)
            raycast.assert_not_called()
            self.assertFalse(ordinary['camera_view']['static_sightline_checked'])
            result = session.call('check_candidate', **args, point_ids=['elevator'])
            raycast.assert_called_once()

        self.assertEqual(result['static_footprint'], ordinary['static_footprint'])
        self.assertEqual(result['local_footprint'], ordinary['local_footprint'])
        camera = result['camera_view']
        np.testing.assert_allclose(camera['camera_xy_m'], [4.4,4.05])
        self.assertTrue(camera['static_sightline_checked'])
        self.assertFalse(camera['actual_visibility_verified'])
        point, = camera['points']
        self.assertTrue(point['in_horizontal_fov'])
        self.assertEqual(point['static_sightline']['status'], 'occupied')
        self.assertAlmostEqual(point['static_sightline']['nearest_obstruction_distance_m'],
                               np.hypot(.3,.025))
        remembered = session.candidate_checks[-1]
        self.assertTrue(remembered['static_sightline_checked'])
        self.assertFalse(remembered['actual_visibility_verified'])
        self.assertEqual(remembered['points'], camera['points'])

        sensors['camera']['view'] = dict(status='unavailable', reason='matching_camera_info_required')
        session.call('query_map')
        args = dict(pose=inputs['pose'], view_id=session.spatial_view.record['view_id'])
        ordinary = session.call('check_candidate', **args)['camera_view']
        self.assertEqual(ordinary['reason'], 'matching_camera_geometry_unavailable')
        self.assertFalse(ordinary['static_sightline_checked'])
        self.assertEqual(ordinary['points'], [])
        result = session.call('check_candidate', **args, point_ids=['elevator'])
        camera = result['camera_view']
        self.assertEqual(camera['status'], 'unavailable')
        self.assertTrue(camera['static_sightline_checked'])
        self.assertIsNone(camera['points'][0]['in_horizontal_fov'])
        self.assertEqual(camera['points'][0]['static_sightline'], point['static_sightline'])

        inputs['sensors'] = None
        session.call('query_map')
        result = session.call('check_candidate', pose=inputs['pose'],
                              view_id=session.spatial_view.record['view_id'], point_ids=['elevator'])
        self.assertEqual(result['camera_view']['status'], 'unavailable')
        self.assertFalse(result['camera_view']['static_sightline_checked'])


class SensorGeometryTests(unittest.TestCase):
    def setUp(self):
        transform=np.eye(4);transform[:3,3]=[.67,.33,-.2]
        self.geometry=VehicleGeometry([[-.28,-.33],[.82,-.33],[.82,.33],[-.28,.33]],transform,
                                      source={'status':'configured','vehicle_id':'wheelchair_tl_local'},assumed=False)
        self.info=dict(width=640,height=480,K=[600.,0.,320.,0.,600.,240.,0.,0.,1.],
                       frame_id='camera_color_optical_frame',stamp_ns=10_000_000_000,distortion_model='plumb_bob')

    def test_camera_and_imu_come_from_calibration_chain(self):
        sensors=sensor_context(self.geometry,self.info,rgb_shape=[480,640,3],
                               rgb_frame=self.info['frame_id'],rgb_stamp=10.1)
        np.testing.assert_allclose(sensors['camera']['position_m'],[.66065772,.3644858,-.34620628],atol=1e-7)
        self.assertEqual(sensors['camera']['view']['status'],'approximate_pinhole')
        self.assertGreater(sensors['camera']['view']['edge_yaw_rad'][0],sensors['camera']['view']['edge_yaw_rad'][1])
        self.assertEqual(len(sensors['imu']['position_m']),3)
        self.assertIn('not_occlusion',sensors['camera']['view']['interpretation'])

    def test_calibration_cache_tracks_file_contents_and_keeps_views_per_frame(self):
        from decision.agent.tools import sensors
        args = dict(rgb_shape=[480,640,3], rgb_frame=self.info['frame_id'], rgb_stamp=10.1)
        sensors._calibration.cache_clear()
        with patch.object(sensors.yaml, 'safe_load', wraps=sensors.yaml.safe_load) as parse:
            first = sensor_context(self.geometry, self.info, **args)
            first['camera']['position_m'][0] = 99.
            second = sensor_context(self.geometry, self.info, **args)
            self.assertNotEqual(second['camera']['position_m'][0], 99.)
            self.assertEqual(parse.call_count, 3)
            with patch.object(sensors.Path, 'read_text', return_value='vehicle_id: other'):
                self.assertEqual(sensor_context(self.geometry, self.info, **args)['status'], 'unavailable')
            self.assertEqual(parse.call_count, 4)

    def test_mismatched_or_future_intrinsics_never_create_fov(self):
        for changes in (dict(rgb_shape=[240,320,3]),dict(rgb_frame='wrong'),dict(rgb_stamp=9.)):
            args=dict(rgb_shape=[480,640,3],rgb_frame=self.info['frame_id'],rgb_stamp=10.1)
            args.update(changes)
            view=sensor_context(self.geometry,self.info,**args)['camera']['view']
            self.assertEqual(view['status'],'unavailable')
