"""Regression cases for the ordinary mapped runtime's two-dimensional evidence."""

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import yaml

from perception.environment.flat_map import (
    CURRENT_HIT, RETAINED, FlatMapEnvironment, FlatPrior, HARD, MANUAL_FREE, PENDING, STATIC_FREE,
)
from perception.environment.layers import GridSnapshot, load_config
from perception.environment.scene import SceneInputs, assemble_scene
from perception.environment.storage import StaticEnvironmentMap, content_hash


def flat_asset(*, future=False, ramp=False, edit=None, width=40):
    shape = (40,width)
    cells = np.zeros(shape,np.int8)
    cells[20,25] = 100
    cells[20,31] = -1
    ground = np.zeros(shape,np.float32)
    if ramp:
        ground[:,28:] = np.arange(width-28)*.042
    manual = np.zeros(shape,bool)
    manual[20,24] = True
    dates = np.full(shape,100. if future else 1.)
    dates[manual] = np.nan
    layers = dict(occupancy=cells, ground_z=ground, ground_support=np.ones(shape,bool),
                  manual_edit=manual, assumed_free=manual, last_observed=dates,
                  ground_estimated=np.zeros(shape,bool))
    if edit is not None:
        edit(layers)
    snapshot = GridSnapshot(
        dict(frame_id='map', map_id='floor', snapshot_id='static', origin_xy=[-2.,-2.], resolution=.1),
        layers).with_immutable_layers()
    return SimpleNamespace(snapshot=snapshot, flat_prior=FlatPrior.prepare(snapshot),
                           manifest=dict(snapshot_id='static', layers_sha256='map_layers'))


def update(engine, t, points=(), *, origins=None, valid=True, generation=0, people=None, sensor_x=0.):
    pose = np.eye(4)
    pose[:3,3] = [sensor_x,0.,1.]
    association = dict(
        valid=valid, status='PRIOR_ASSOCIATED' if valid else 'LOCAL_ONLY',
        stamp_s=t, measurement_stamp_s=t-.05, map_id='floor', map_frame='map',
        map_from_local=np.eye(4).tolist(), local_session_id='scan', local_generation=generation,
        association_session='match', association_generation=generation, map_revision='floor_1',
        local_frame='odom')
    return engine.update(np.asarray(points,np.float32).reshape(-1,3),pose,t,('scan',generation),
                         frame='odom',association=association,ray_origins=origins,
                         observation_id=f'scan:{t}',stamp_ns=round(t*1e9),people=people,
                         localization_source='roll_fast_lio', sensor_frame='lidar', clock_domain='runtime_live')


def cell(grid, x, y=.05, field='navigation_occupancy'):
    ij = np.floor((np.asarray([x,y])-grid.metadata['origin_xy'])/.1).astype(int)
    return grid.layers[field][ij[1],ij[0]]


class FlatEnvironmentTest(unittest.TestCase):
    def setUp(self):
        self.config = load_config()
        self.config['window_m'] = 4.

    def test_native_evidence_uses_full_asset_indices_and_survives_scene_recording(self):
        static = flat_asset(width=44).snapshot
        padding = ((16, 14), (23, 30))
        exterior = dict(occupancy=-1, ground_z=np.nan, last_observed=np.nan)
        layers = {name: np.pad(values, padding, constant_values=exterior.get(name, 0))
                  for name, values in static.layers.items()}
        metadata = dict(static.metadata, origin_xy=[-4.3, -3.6], shape=list(layers['occupancy'].shape))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root/'layers.npz'
            GridSnapshot(metadata, layers).save(path)
            (root/'manifest.yaml').write_text(yaml.safe_dump(dict(
                kind='static_environment', time_scope='offline_final_prior', frame_id='map', snapshot_id='static',
                layers_sha256=content_hash(path))))
            asset = StaticEnvironmentMap(root)
            self.assertEqual(asset.navigation_window, (13, 6, 77, 66))
            engine = FlatMapEnvironment(asset, self.config)
            before = update(engine, 2., [[.65, .15, -.7]])
            after = update(engine, 2.1)
            x0, y0, x1, y1 = before.metadata['map_evidence_window']
            evidence = before.layers['map_evidence']
            self.assertEqual((x0, y0, x1, y1), asset.navigation_window)
            self.assertEqual(evidence.shape, (y1-y0, x1-x0))
            self.assertEqual(evidence.dtype, np.uint8)
            self.assertFalse(evidence.flags.writeable)
            self.assertEqual(evidence[37-y0, 49-x0], CURRENT_HIT)
            self.assertEqual(after.layers['map_evidence'][37-y0, 49-x0], RETAINED)
            self.assertEqual(np.count_nonzero(evidence), 1)
            from perception.environment.context import crop_map
            with self.assertRaisesRegex(ValueError, 'local grid coordinates'):
                crop_map(before, [0.,0.,.5,.5], frame='odom', layers=['map_evidence'])
            scene = assemble_scene(before, clock_domain='runtime_live', settings=self.config['scene'])
            scene.save(root/'scene')
            loaded = SceneInputs.load(root/'scene')
            np.testing.assert_array_equal(loaded.geometry.layers['map_evidence'], evidence)
            for name in ('checked', 'cached'):
                collision = loaded.verify_navigation(asset=asset, check_asset=True)
                path = root/f'{name}.npz'
                collision.save(path)
                restored = GridSnapshot.load(path)
                np.testing.assert_array_equal(restored.layers['occupancy'], before.layers['navigation_occupancy'])
                self.assertNotIn('map_evidence_window', restored.metadata)

    def test_native_evidence_validation_and_legacy_scene(self):
        asset = flat_asset(width=44)
        grid = update(FlatMapEnvironment(asset, self.config), 2., [[.65, .15, -.7]])

        def scene(metadata, layers):
            return assemble_scene(GridSnapshot(metadata, layers).with_immutable_layers(),
                                  clock_domain='runtime_live', settings=self.config['scene'])

        x0, y0, x1, y1 = grid.metadata['map_evidence_window']
        shifted = dict(grid.metadata, map_evidence_window=[x0+1, y0, x1+1, y1])
        with self.assertRaisesRegex(ValueError, 'static raster'):
            scene(shifted, grid.layers).verify_navigation(asset=asset, check_asset=True)
        native = grid.layers['map_evidence']
        for evidence, reason in ((native.T, 'disagrees'), (native.astype(np.int8), 'disagrees'),
                                 (np.full_like(native, STATIC_FREE), 'code')):
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                scene(grid.metadata, dict(grid.layers, map_evidence=evidence)).verify()
        changed = dict(grid.layers, map_evidence=np.zeros_like(native))
        with self.assertRaisesRegex(ValueError, 'local navigation projection'):
            scene(grid.metadata, changed).verify_navigation(asset=asset, check_asset=True)
        metadata, layers = grid.metadata.copy(), grid.layers.copy()
        del layers['map_evidence']
        with self.assertRaisesRegex(ValueError, 'disagrees'):
            scene(metadata, layers).verify()
        del metadata['map_evidence_window']
        scene(metadata, layers).verify_navigation(asset=asset, check_asset=True)

    @staticmethod
    def people(stamp, x):
        pose = np.eye(4)
        pose[2, 3] = 1.
        return dict(observation_id=f'scan:{stamp}', input_fingerprint=f'people:{stamp}',
                    stamp_s=stamp, stamp_ns=round(stamp*1e9), clock_domain='runtime_live',
                    frame_id='odom', detection_frame_id='lidar', session_id='tracker', generation=3, sequence_id='bag',
                    covariance_order=[], velocity_semantics='world_motion',
                    health='valid', pose_health='valid', pose_stamp_s=stamp, world_from_lidar=pose.tolist(),
                    localization_binding=dict(session_id='scan',generation=0,frame_id='odom',source='roll_fast_lio'),
                    detections=[[x,.05,-.12,.54,.34,1.4,0.,.9]],
                    tracks=[dict(track_id='one',box=[x,.05,.88,.54,.34,1.4,0.,.9], detection_index=0,
                                 state='observed',confirmed=True,hits=4,last_observed_stamp_s=stamp)])

    def test_person_returns_do_not_accumulate_but_contact_and_walls_remain(self):
        asset = flat_asset()
        engine = FlatMapEnvironment(asset,self.config)
        points = [[.86,.05,z] for z in (.16,.20,.23)] + [[.55,.05,.2]]
        for stamp in (2.,2.1,2.2):
            row = self.people(stamp,.86)
            grid = update(engine,stamp,points,people=row)
            self.assertEqual(grid.metadata['dynamic_filter']['masked_points'],3)
            self.assertEqual(grid.metadata['person_objects']['people_source'],row['input_fingerprint'])
            self.assertEqual(cell(grid,.86),0)
            self.assertEqual(cell(grid,.55),100)
            scene = assemble_scene(grid,clock_domain='runtime_live',people=row,settings=self.config['scene'])
            contact = scene.verify_navigation(asset=asset,check_asset=True)
            self.assertEqual(cell(contact,.86,field='occupancy'),100)
            from navigation.planning.inputs import load_config as load_planning
            from navigation.planning.people import PeopleModel
            model = PeopleModel(scene,load_planning()['people'])
            background, _, info = model.navigation_grid(scene)
            self.assertEqual(info['delegated_tracks'],1)
            self.assertEqual(cell(background,.86,field='occupancy'),0)
        grid = update(engine,2.3)
        self.assertEqual(cell(grid,.86),0)
        self.assertNotIn('person_objects',grid.metadata)

    def test_stale_unmatched_and_wrong_scan_detection_cannot_remove_returns(self):
        points = [[.86,.05,z] for z in (.16,.20,.23)]
        for reason in ('stale', 'wrong_observation', 'wrong_pose', 'wrong_stamp_ns', 'unmatched', 'predicted'):
            with self.subTest(reason=reason):
                engine = FlatMapEnvironment(flat_asset(),self.config)
                row = self.people(1.9 if reason=='stale' else 2.,.86)
                if reason=='wrong_observation': row['observation_id'] = 'another scan'
                if reason=='wrong_pose': row['world_from_lidar'][2][3] += .1
                if reason=='wrong_stamp_ns': row['stamp_ns'] -= 1
                if reason=='unmatched': row['tracks'][0]['detection_index'] = None
                if reason=='predicted': row['tracks'][0]['state'] = 'predicted'
                grid = update(engine,2.,points,people=row)
                self.assertEqual(grid.metadata['dynamic_filter']['masked_points'],0)
                self.assertEqual(cell(grid,.86),100)

    def test_person_endpoint_keeps_occluded_bands_and_unknown_floor(self):
        engine = FlatMapEnvironment(flat_asset(),self.config)
        for stamp in (2.,2.1,2.2):
            update(engine,stamp,[[.86,.05,.20],[1.35,.05,.20]])
        # The person stops these rays. A different beam crosses the same-cell
        # old hit band, but it cannot retire that band while the cell is occluded.
        points = [[.86,.05,z] for z in (.16,.20,.23)]+[[1.25,.05,.2]]
        grid = update(engine,2.3,points,origins=[[0.,.05,1.2]]*4,people=self.people(2.3,.86))
        self.assertEqual(grid.metadata['dynamic_filter']['masked_points'],3)
        self.assertEqual(cell(grid,.86),100)
        self.assertEqual(cell(grid,1.35),100)
        grid = update(engine,2.4,[[1.15,.05,z] for z in (.16,.20,.23)],people=self.people(2.4,1.15))
        self.assertEqual(grid.metadata['dynamic_filter']['masked_points'],3)
        self.assertEqual(cell(grid,1.15),-1)

    def test_t2_search_reads_checked_flat_contact_geometry(self):
        from navigation.planning.footprint import VehicleGeometry
        from navigation.search import check_pose

        asset = flat_asset()
        engine = FlatMapEnvironment(asset,self.config)
        pose = [-1.,.05,0.]
        geometry = VehicleGeometry([[-.06,-.06],[.06,-.06],[.06,.06],[-.06,.06]],np.eye(4),source='test')
        for stamp in (2.,2.1):
            people = self.people(stamp,-.42) if stamp>2. else None
            points = [[-.42,.05,z] for z in (.16,.20,.23)] if people else []
            grid = update(engine,stamp,points,people=people)
            scene = assemble_scene(grid,clock_domain='runtime_live',people=people,settings=self.config['scene'])
            inputs = dict(scene=scene,global_grid=asset.snapshot,static_asset=asset,pose=pose,
                          local_pose=pose,stamp_s=stamp,clock_domain='runtime_live',geometry=geometry)
            status = check_pose(inputs,[-.7,.05,0.],now=stamp,clock_domain='runtime_live',anchor=pose[:2])
            self.assertEqual(status['static_status'],'free')
            self.assertEqual(status['valid'],people is None)

    def test_t3_view_route_checks_people_at_destination_and_other_hits_along_route(self):
        from unittest.mock import Mock
        from navigation.planning.footprint import VehicleGeometry
        from navigation.planning.inputs import load_config as load_planning
        from runtime.seating import SeatingWorker

        asset = flat_asset()
        engine = FlatMapEnvironment(asset,self.config)
        geometry = VehicleGeometry([[-.06,-.06],[.06,-.06],[.06,.06],[-.06,.06]],np.eye(4),source='test')
        worker = SeatingWorker(geometry,load_planning(),{},asset=asset)
        for stamp, endpoint, other_hit, expected in (
                (2.,-1.45,False,None),
                (2.1,-.65,False,'seating_view_current_path_occupied'),
                (2.2,-1.45,True,'seating_view_current_path_occupied')):
            people = self.people(stamp,-.65)
            points = [[-.65,.05,z] for z in (.16,.20,.23)]
            if other_hit:
                points.append([-1.18,.05,.20])
            grid = update(engine,stamp,points,people=people)
            scene = assemble_scene(grid,clock_domain='runtime_live',people=people,settings=self.config['scene'])
            goal = [endpoint,.05,0.]
            planner = Mock()
            planner.query.return_value = dict(status='path_found',path=[[0.,.05,0.],goal],
                reference_overlay={'status':'valid'},local_check={'status':'free'})
            self.assertEqual(worker._mapped_view_route(planner,{},scene,stamp,goal),expected)

    def test_static_hard_manual_unknown_and_checked_asset(self):
        asset = flat_asset()
        grid = update(FlatMapEnvironment(asset,self.config),2.)
        self.assertEqual(cell(grid,.55,field='navigation_source'), HARD)
        self.assertEqual(cell(grid,.45,field='navigation_source'), MANUAL_FREE)
        self.assertEqual(cell(grid,1.15), -1)
        scene = assemble_scene(grid,clock_domain='runtime_live',settings=self.config['scene'])
        checked = scene.verify_navigation(asset=asset,check_asset=True)
        self.assertEqual(cell(checked,.55,field='occupancy'), 100)
        scene.verify_navigation(now=2.50,asset=asset,check_asset=True)
        with self.assertRaisesRegex(ValueError,'future_or_stale'):
            scene.verify_navigation(now=2.56,asset=asset,check_asset=True)
        other = flat_asset()
        other.manifest['layers_sha256'] = 'different_map'
        with self.assertRaisesRegex(ValueError,'binding'):
            scene.verify_navigation(asset=other,check_asset=True)
        layers = {name:values.copy() for name,values in grid.layers.items()}
        layers['navigation_occupancy'][20,25] = 0
        layers['navigation_source'][20,25] = STATIC_FREE
        layers['navigation_source_stamp'][20,25] = 1.
        changed = assemble_scene(GridSnapshot(grid.metadata,layers).with_immutable_layers(),
                                 clock_domain='runtime_live',settings=self.config['scene'])
        with self.assertRaisesRegex(ValueError,'projection'):
            changed.verify_navigation(asset=asset,check_asset=True)

    def test_ordinary_obstacle_expires_without_pending_reobservation(self):
        asset = flat_asset()
        engine = FlatMapEnvironment(asset,self.config)
        obstacle = [[.65,.05,.2]]  # 1.2 m above the floor.
        # Each scan counts once even when several returns are in the cell.
        for t in (2.,2.25):
            self.assertEqual(cell(update(engine,t,obstacle*3),.65),100)
            self.assertEqual(cell(update(engine,t+.2),.65),100)
            self.assertEqual(cell(update(engine,t+.21),.65),0)
        self.assertEqual(cell(update(engine,2.5,obstacle),.65),100)
        # An isolated weak return leaves the confirmed observation's deadline in place.
        self.assertEqual(cell(update(engine,3.,obstacle),.65),100)
        retained = update(engine,4.5)
        self.assertEqual(cell(retained,.65),100)
        self.assertEqual(cell(retained,.65,field='navigation_source_stamp'),2.5)
        expired = update(engine,np.nextafter(4.5,np.inf))
        self.assertEqual(cell(expired,.65,field='navigation_source'),STATIC_FREE)
        self.assertEqual(cell(expired,.65,field='occupancy'),-1)
        self.assertFalse(cell(expired,.65,field='obstacle_expiry_unknown'))
        scene = assemble_scene(expired,clock_domain='runtime_live',settings=self.config['scene'])
        checked = scene.verify_navigation(asset=asset,check_asset=True)
        self.assertEqual(cell(checked,.65,field='occupancy'),0)

    @staticmethod
    def scan_heights(engine, stamp, *, hits=(), crossings=(), x=.65):
        points = [[x,.05,z-1.] for z in hits] + [[1.75,.05,z-1.] for z in crossings]
        origins = [[0.,.05,z] for z in (*hits,*crossings)]
        return update(engine, stamp, points, origins=origins)

    def confirmed_heights(self, heights, x=.65):
        engine = FlatMapEnvironment(flat_asset(), self.config)
        for stamp in (2.,2.1,2.2):
            self.assertEqual(cell(self.scan_heights(engine, stamp, hits=heights, x=x), x), 100)
        return engine

    def test_disjoint_hit_heights_clear_from_recent_separate_scans(self):
        for heights in ((.3,1.2),(1.2,.3),(1.18,1.2)):
            with self.subTest(heights=heights):
                engine = self.confirmed_heights(heights)
                first = self.scan_heights(engine,2.3,crossings=heights[:1])
                self.assertEqual(cell(first,.65),100)
                last = self.scan_heights(engine,2.5,crossings=heights[1:])
                self.assertEqual(cell(last,.65,field='navigation_source'), STATIC_FREE)
                self.assertFalse(cell(last,.65,field='obstacle_expiry_unknown'))

    def test_new_hit_cancels_its_own_clear_evidence_and_wins_same_scan(self):
        engine = self.confirmed_heights((.3,1.2))
        self.scan_heights(engine,2.3,crossings=(.3,))
        again = self.scan_heights(engine,2.4,hits=(.3,),crossings=(.3,1.2))
        self.assertEqual(cell(again,.65),100)
        high_only = self.scan_heights(engine,2.5,crossings=(1.2,))
        self.assertEqual(cell(high_only,.65),100)
        self.assertEqual(cell(self.scan_heights(engine,2.6,crossings=(.3,)),.65),0)

        engine = self.confirmed_heights((.3,1.2))
        self.scan_heights(engine,2.3,crossings=(.3,))
        self.scan_heights(engine,2.4,hits=(1.2,))
        self.assertEqual(cell(self.scan_heights(engine,2.5,crossings=(1.2,)),.65),0)

    def test_old_or_wrong_height_crossings_do_not_release_a_band(self):
        engine = self.confirmed_heights((.3,1.2))
        self.scan_heights(engine,2.3,crossings=(.3,))
        late = self.scan_heights(engine,3.,crossings=(1.2,))
        self.assertEqual(cell(late,.65),100)
        missed = self.scan_heights(engine,3.1,crossings=(.29,.31))
        self.assertEqual(cell(missed,.65),100)
        cleared = self.scan_heights(engine,3.2,crossings=(.3,))
        self.assertEqual(cell(cleared,.65),0)

    def test_releasing_an_obstacle_does_not_certify_static_unknown(self):
        engine = self.confirmed_heights((.3,1.2), x=1.15)
        self.assertEqual(cell(self.scan_heights(engine,2.3,crossings=(.3,)),1.15),100)
        last = self.scan_heights(engine,2.4,crossings=(1.2,))
        self.assertEqual(cell(last,1.15),-1)
        self.assertNotEqual(cell(last,1.15,field='navigation_source'), PENDING)

    def locked_heights(self, *, asset=None, x=.65):
        self.config['obstacle_ttl_s'] = .3
        engine = FlatMapEnvironment(asset or flat_asset(), self.config)
        for stamp in np.linspace(2.,4.,11):
            self.scan_heights(engine,stamp,hits=(1.2,),x=x)
        return engine

    def collision_heights(self):
        resolution = self.config['resolution']
        return np.arange(self.config['min_obstacle_height_m']+resolution/2,
                         self.config['max_height_m'],resolution)

    def test_long_obstacle_needs_a_continuous_streak_and_renews_while_locked(self):
        self.config['obstacle_ttl_s'] = .3
        engine = FlatMapEnvironment(flat_asset(), self.config)
        for index in range(7):
            stamp = 2.+.35*index
            owned = self.people(stamp,-.86)
            points = [[.65,.05,.2]] + [[-.86,.05,z] for z in (.16,.20,.23)]
            if index != 3:
                points.append([1.15,.05,.2])
            grid = update(engine,stamp,points,people=owned)
            self.assertEqual(grid.metadata['dynamic_filter']['masked_points'],3)
        retained = update(engine,5.)
        self.assertEqual(cell(retained,.65),100)
        self.assertAlmostEqual(cell(retained,.65,field='navigation_source_stamp'),4.1)
        self.assertEqual(cell(retained,1.15),-1)
        self.assertFalse(cell(retained,1.15,field='obstacle_expiry_unknown'))
        self.assertEqual(cell(retained,-.86),0)
        self.assertEqual(cell(retained,.55,field='navigation_source'),HARD)
        self.scan_heights(engine,5.2,hits=(1.2,))
        self.assertEqual(cell(update(engine,7.2),.65),100)
        expired = update(engine,7.21)
        self.assertEqual(cell(expired,.65,field='navigation_source'),STATIC_FREE)
        self.assertEqual(cell(expired,.65,field='occupancy'),-1)
        self.assertTrue(cell(expired,.65,field='obstacle_expiry_unknown'))
        scene = assemble_scene(expired,clock_domain='runtime_live',settings=self.config['scene'])
        self.assertEqual(cell(scene.verify_navigation(asset=engine.asset,check_asset=True),.65,field='occupancy'),0)
        new = self.scan_heights(engine,7.3,hits=(1.2,))
        self.assertEqual(cell(new,.65),100)
        self.assertFalse(cell(new,.65,field='obstacle_expiry_unknown'))
        self.assertTrue(cell(update(engine,7.51),.65,field='obstacle_expiry_unknown'))

    def test_full_column_of_newer_rays_releases_active_long_obstacle(self):
        engine = self.locked_heights()
        heights = self.collision_heights()
        self.assertEqual(cell(self.scan_heights(engine,4.1,crossings=(1.2,)),.65),100)
        self.assertEqual(cell(self.scan_heights(engine,4.2,crossings=heights[:-1]),.65),100)
        self.assertEqual(cell(self.scan_heights(engine,4.3,crossings=heights[-1:]),.65),0)
        self.assertFalse(cell(update(engine,6.2),.65,field='obstacle_expiry_unknown'))

    def test_expired_lock_needs_complete_post_cutoff_rays_in_supported_column(self):
        engine = self.locked_heights(x=1.15)
        heights = self.collision_heights()
        at_cutoff = self.scan_heights(engine,6.,crossings=heights[:-1])
        self.assertEqual(cell(at_cutoff,1.15),100)
        new_last = self.scan_heights(engine,np.nextafter(6.,np.inf),crossings=heights[-1:])
        self.assertEqual(cell(new_last,1.15,field='navigation_source'),PENDING)
        self.assertTrue(cell(new_last,1.15,field='obstacle_expiry_unknown'))
        reviewed = self.scan_heights(engine,6.2,crossings=heights[:-1])
        self.assertFalse(cell(reviewed,1.15,field='obstacle_expiry_unknown'))
        self.assertEqual(cell(reviewed,1.15),-1)

    def test_new_hit_invalidates_its_height_during_expired_lock_review(self):
        engine = self.locked_heights()
        heights = self.collision_heights()
        self.scan_heights(engine,6.1,crossings=heights[:-1])
        self.scan_heights(engine,6.2,hits=(heights[10],))
        partial = self.scan_heights(engine,6.41,crossings=heights[-1:])
        self.assertTrue(cell(partial,.65,field='obstacle_expiry_unknown'))
        reviewed = self.scan_heights(engine,6.5,crossings=heights[10:11])
        self.assertFalse(cell(reviewed,.65,field='obstacle_expiry_unknown'))

    def test_long_memory_survives_leaving_the_map_crop_but_resets_with_association(self):
        engine = self.locked_heights(asset=flat_asset(width=100),x=1.15)
        away = update(engine,5.,sensor_x=7.)
        self.assertGreater(away.metadata['origin_xy'][0],1.15)
        self.assertFalse(away.layers['obstacle_expiry_unknown'].any())
        returned = update(engine,6.1)
        self.assertEqual(cell(returned,1.15,field='navigation_source'),PENDING)
        restart = update(engine,6.2,generation=1)
        self.assertEqual(cell(restart,1.15),-1)
        self.assertFalse(cell(restart,1.15,field='obstacle_expiry_unknown'))

    def test_loss_of_association_discards_historical_hits(self):
        engine = FlatMapEnvironment(flat_asset(),self.config)
        for t in (2.,2.1,2.2):
            update(engine,t,[[.65,.05,-.7]])
        invalid = update(engine,2.3,valid=False)
        self.assertTrue((invalid.layers['occupancy'] == -1).all())
        self.assertNotIn('map_evidence', invalid.layers)
        self.assertNotIn('map_evidence_window', invalid.metadata)
        reacquired = update(engine,2.4,generation=1)
        self.assertEqual(cell(reacquired,.65), 0)
        self.assertFalse(reacquired.layers['map_evidence'].any())

    def test_reset_does_not_carry_crossings_into_a_new_association(self):
        engine = self.confirmed_heights((.3,1.2))
        self.scan_heights(engine,2.3,crossings=(.3,))
        update(engine,2.31,valid=False)
        for stamp in (2.32,2.42,2.52):
            self.scan_heights(engine,stamp,hits=(.3,1.2))
        self.assertEqual(cell(self.scan_heights(engine,2.62,crossings=(1.2,)),.65),100)
        self.assertEqual(cell(self.scan_heights(engine,2.72,crossings=(.3,)),.65),0)

    def test_weak_hit_expires_without_pending_reobservation(self):
        engine = FlatMapEnvironment(flat_asset(),self.config)
        self.scan_heights(engine,2.,hits=(.3,))
        expired = update(engine,3.)
        self.assertEqual(cell(expired,.65,field='navigation_source'),STATIC_FREE)
        self.assertFalse(cell(expired,.65,field='obstacle_expiry_unknown'))

    def test_drop_requires_new_ground_to_clear(self):
        engine = FlatMapEnvironment(flat_asset(ramp=True),self.config)
        self.assertEqual(cell(update(engine,2.,[[-.45,.05,-2.30],[-.46,.05,-2.31]]),-.45), 100)
        self.assertEqual(cell(update(engine,6.),-.45), 100)
        self.assertEqual(cell(update(engine,6.1,[[-.45,.05,-1.],[-.46,.05,-1.]]),-.45), 0)

    def test_surveyed_free_cells_keep_support_on_a_continuous_grade(self):
        engine = FlatMapEnvironment(flat_asset(ramp=True),self.config)
        grid = update(engine,2.)
        self.assertEqual(cell(grid,1.45,field='navigation_source'), STATIC_FREE)

    def test_future_static_background_requires_explicit_replay_policy(self):
        asset = flat_asset(future=True)
        unavailable = update(FlatMapEnvironment(asset,self.config),2.)
        self.assertTrue((unavailable.layers['occupancy'] == -1).all())
        engine = FlatMapEnvironment(asset,self.config,replay_fixed_map=True)
        grid = update(engine,2.)
        scene = assemble_scene(grid,clock_domain='runtime_bag',settings=self.config['scene'])
        scene.verify_navigation(asset=asset,check_asset=True)
        with self.assertRaises(ValueError):
            assemble_scene(grid,clock_domain='runtime_live',settings=self.config['scene']).verify()

    def test_explicit_manual_free_does_not_require_neighboring_ground(self):
        target = (20,32)
        def edit(layers):
            layers['manual_edit'][target] = True
            layers['ground_support'][target] = False
            layers['ground_estimated'][target] = True
            layers['ground_z'][target] = .075
            layers['last_observed'][target] = np.nan

        asset = flat_asset(edit=edit)
        self.assertFalse(asset.flat_prior.trusted[target])
        self.assertFalse(asset.flat_prior.measured[target])
        self.assertEqual(asset.flat_prior.floor[target],asset.snapshot.layers['ground_z'][target])
        grid = update(FlatMapEnvironment(asset,self.config),2.)
        self.assertEqual(cell(grid,1.25,field='navigation_source'),MANUAL_FREE)
        self.assertTrue(np.isnan(cell(grid,1.25,field='navigation_source_stamp')))
        self.assertFalse(cell(grid,1.25,field='ground_support'))
        assemble_scene(grid,clock_domain='runtime_live',settings=self.config['scene']).verify_navigation(
            asset=asset,check_asset=True)

        def separated(layers):
            edit(layers)
            layers['occupancy'][:,30] = 100
            layers['ground_support'][:,31:] = False
        isolated = flat_asset(edit=separated)
        engine = FlatMapEnvironment(isolated,self.config)
        grid = update(engine,2.)
        self.assertEqual(cell(grid,1.25,field='navigation_source'), MANUAL_FREE)
        self.assertEqual(cell(grid,1.05,field='navigation_source'), HARD)
        self.assertEqual(cell(grid,1.15), -1)
        from perception.environment.footprint_evidence import prepare_footprint_evidence
        body = np.array([[1.22,.02],[1.28,.02],[1.28,.08],[1.22,.08]])
        for stamp,points,expected in ((2.1,[],'free'),(2.2,[[1.25,.05,-.5]],'occupied'),
                                     (2.3,[[1.25,.05,-1.3],[1.26,.05,-1.3]],'occupied')):
            grid = update(engine,stamp,points)
            scene = assemble_scene(grid,clock_domain='runtime_live',settings=self.config['scene'])
            evidence = prepare_footprint_evidence(scene,isolated)
            self.assertEqual(evidence.status(body,0.),expected)
        self.assertTrue(cell(grid,1.25,field='ground_conflict'))

    def test_loading_preserves_saved_heights_and_missing_cells(self):
        def edit(layers):
            layers['ground_z'][10,10:13] = [.45,np.nan,-.35]
            layers['ground_support'][10,11] = False
            layers['ground_scan_unreliable'] = np.zeros_like(layers['ground_support'])
            layers['ground_scan_unreliable'][10,12] = True
        asset = flat_asset(edit=edit)
        saved = asset.snapshot.layers['ground_z']
        np.testing.assert_array_equal(asset.flat_prior.floor,saved)
        self.assertTrue(np.shares_memory(saved,asset.flat_prior.floor))
        self.assertFalse(asset.flat_prior.floor.flags.writeable)
        self.assertFalse(asset.flat_prior.measured[10,11])
        self.assertFalse(asset.flat_prior.measured[10,12])

    def test_manual_free_uses_its_own_saved_height_and_respects_map_time(self):
        target = (20,32)
        def edit(layers):
            layers['manual_edit'][target] = True
            layers['ground_support'][target] = False
            layers['ground_z'][target] = .45
            layers['last_observed'][target] = np.nan
        stepped = flat_asset(edit=edit)
        self.assertTrue(stepped.flat_prior.manual[target])
        self.assertAlmostEqual(stepped.flat_prior.floor[target], .45)

        def future_floor(layers):
            edit(layers)
            layers['ground_z'][target] = .02
            layers['last_observed'][:,26:] = 3.
            layers['last_observed'][target] = np.nan
        newer = flat_asset(edit=future_floor)
        engine = FlatMapEnvironment(newer,self.config)
        self.assertTrue(newer.flat_prior.manual[target])
        self.assertEqual(cell(update(engine,2.),1.25,field='navigation_source'),MANUAL_FREE)
        newer.snapshot.metadata['stamp_s'] = 3.
        newer.flat_prior = FlatPrior.prepare(newer.snapshot)
        engine = FlatMapEnvironment(newer,self.config)
        self.assertEqual(cell(update(engine,2.),1.25),-1)
        self.assertEqual(cell(update(engine,3.),1.25,field='navigation_source'),MANUAL_FREE)

        def missing_floor(layers):
            edit(layers)
            layers['ground_z'][target] = np.nan
        no_height = flat_asset(edit=missing_floor)
        self.assertEqual(cell(update(FlatMapEnvironment(no_height,self.config),2.),1.25),-1)
