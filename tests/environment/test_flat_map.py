"""Flat navigation maps with and without a static prior."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

from navigation.planning.footprint import VehicleGeometry
from navigation.planning.inputs import load_config as load_planning
from navigation.planning.overlay import reference_overlay
from perception.environment.context import query_geometry
from perception.environment.flat_map import (
    CURRENT_HIT, FlatMapEnvironment, HARD, LOCAL_FREE, MANUAL_FREE, PARKING_FREE, PARKING_UNKNOWN,
    PENDING, REMEMBERED_FREE, RETAINED, STATIC_FREE, _project, warm_projection,
)
from perception.environment.layers import GridSnapshot, load_config
from perception.environment.local_flat import LocalFlatEnvironment
from perception.environment.scene import SceneInputs, assemble_scene
from perception.environment.storage import StaticEnvironmentMap, content_hash

from tests.fixtures.flat_map import flat_asset, person_scan, update
from tests.fixtures.navigation import FakeWorker


def cell(grid, x, y=.05, field='navigation_occupancy'):
    ij = np.floor((np.asarray([x,y])-grid.metadata['origin_xy'])/.1).astype(int)
    return grid.layers[field][ij[1],ij[0]]


class FlatEnvironmentTest(unittest.TestCase):
    def setUp(self):
        self.config = load_config()
        self.config['window_m'] = 4.

    def test_canteen_floor_requires_clearance_change_and_preserves_local_hazards(self):
        from perception.environment.ground_adjustment import adjust_heights, clearance_change
        history = []
        for t in np.arange(0., 2., .1):
            clearance_change(history, t, .8)
        self.assertAlmostEqual(clearance_change(history, 2., .56), -.24)
        self.assertIsNone(clearance_change(history, 3., .56))
        x, y = np.meshgrid(np.arange(0., 6., .25), np.arange(-2., 2., .25))
        xy = np.c_[x.ravel(), y.ravel()]
        def corrected(height, shift, label=1):
            return adjust_heights(height, xy, np.full(len(xy), label), self.config,
                                  np.array([[4., 0.]]), np.zeros(2), platform=1, shift=shift)
        for bias in (-.24, .22):
            heights = np.full(len(xy), bias)
            heights[0] -= .26
            heights[1] += .18
            for shift in (None, 0., -bias):
                np.testing.assert_array_equal(corrected(heights, shift), heights)
            result = corrected(heights, bias)
            self.assertAlmostEqual(result[10], 0.)
            self.assertEqual(result[0], heights[0])
            self.assertEqual(result[1], heights[1])
            self.assertEqual(result[np.argmin(np.linalg.norm(xy-[4., 0.], axis=1))], bias)
            if bias > 0:
                np.testing.assert_array_equal(corrected(heights, bias, 2), heights)
            step = np.where(xy[:, 0] < 3., 0., bias)
            np.testing.assert_array_equal(corrected(step, bias), step)

    def test_survey_correction_preserves_steps_people_and_unregistered_hits(self):
        from perception.environment.ground_adjustment import adjust_heights
        x, y = np.meshgrid(np.arange(0., 7., .25), np.arange(-1., 1., .25))
        xy = np.c_[x.ravel(), y.ravel()]
        labels = np.where(xy[:, 1] < 0, 1, 2)
        height = np.where(labels == 1, .05 + .03*xy[:, 0], -.05 - .03*xy[:, 0])
        # Same scene, two independent slopes. Preserve a box, a drop and a person.
        height[22] += .22
        height[-3] -= .31
        labels[19] = 0
        person = np.array([[4., .5]])
        corrected = adjust_heights(height, xy, labels.copy(), self.config, person, np.zeros(2))
        self.assertAlmostEqual(corrected[22], .22)
        self.assertAlmostEqual(corrected[-3], -.31)
        self.assertEqual(corrected[19], height[19])
        self.assertEqual(corrected[-12], height[-12])
        self.assertAlmostEqual(corrected[24], 0.)
        self.assertAlmostEqual(corrected[-5], 0.)
        for surface in (.18, -.24):
            step = np.full(len(xy), surface)
            np.testing.assert_array_equal(
                adjust_heights(step, xy, labels.copy(), self.config, [], np.zeros(2)), step)
            step[xy[:, 0] < 3.] = 0.
            np.testing.assert_array_equal(
                adjust_heights(step, xy, labels.copy(), self.config, [], np.zeros(2)), step)

    def test_tilted_scan_recovers_distant_floor_without_flattening_a_drop(self):
        from perception.environment.ground_adjustment import adjust_heights
        x, y = np.meshgrid(np.arange(0., 7., .2), np.arange(-2., 2., .2))
        xy = np.c_[x.ravel(), y.ravel()]
        height = -.09 * xy[:, 0]
        pit = (xy[:, 0] > 4.) & (xy[:, 0] < 4.6) & (abs(xy[:, 1]) < .4)
        height[pit] -= .23
        height[2] += .18
        adjusted = adjust_heights(height, xy, np.ones(len(xy), int), self.config, [], np.zeros(2))
        self.assertLess(height[-1], -.55)
        self.assertAlmostEqual(adjusted[-1], 0.)
        self.assertTrue((adjusted[pit] < -.20).all())
        self.assertGreater(adjusted[2], self.config['min_obstacle_height_m'])

    def test_lower_surface_fit_preserves_vehicle_returns_and_real_drop(self):
        from perception.environment.ground_adjustment import adjust_heights
        x, y = np.meshgrid(np.arange(0., 8., .25), np.arange(-2., 2., .25))
        xy = np.c_[x.ravel(), y.ravel()]
        height = -.03 * xy[:, 0]
        vehicle = xy[:, 1] < 0
        height[vehicle] = .25
        height[-1] -= .25
        adjusted = adjust_heights(height, xy, np.ones(len(xy), int), self.config, [], np.zeros(2))
        np.testing.assert_array_equal(adjusted[vehicle], height[vehicle])
        self.assertAlmostEqual(adjusted[-2], 0.)
        self.assertLess(adjusted[-1], -.20)

    def test_ground_adjustment_uses_only_this_scan_and_keeps_distant_points_aligned(self):
        asset = flat_asset(width=100)
        asset.ground_adjustment_labels = asset.flat_prior.measured.astype(np.int32)
        engine = FlatMapEnvironment(asset, self.config)
        points = [[x, y, -1 + .04 + .03*x] for x in np.arange(.05, 6., .25)
                  for y in np.arange(-.95, 1., .25)]
        target = [3.05, .05, -.82]
        def evidence(scan, stamp):
            grid = update(engine, stamp, scan)
            x, y, *_ = grid.metadata['map_evidence_window']
            return grid.layers['map_evidence'][20-y, 50-x]
        self.assertNotEqual(evidence([[25., 0., 0.]] + points + [target], 2.), CURRENT_HIT)
        self.assertEqual(evidence([target], 2.1), CURRENT_HIT)

    def test_projection_combines_static_and_local_free_support_within_one_cell(self):
        warm_projection()
        shape = (1, 2)
        transform = np.eye(4)
        transform[0, 3] = .05
        hard = np.zeros(shape, bool)
        measured = np.array([[True, False]])
        manual = np.zeros(shape, bool)
        dates = np.array([[1., np.nan]])
        floor = np.zeros(shape, np.float32)
        trusted = np.ones(shape, bool)
        dynamic = np.array([[0, LOCAL_FREE]], np.uint8)

        def project(combine):
            return _project(np.zeros(2), 1, .1, transform, (0., .12, 1.8, 0., 0.), np.zeros(2), .1,
                            hard, measured, manual, dates, floor, trusted, dynamic,
                            np.full(shape, 2.), combine)

        self.assertEqual(project(False)[0][0, 0], 0)
        source, times, raw, *_ = project(True)
        self.assertEqual((source[0, 0], times[0, 0], raw[0, 0]), (STATIC_FREE, 1., -1))
        dynamic[0, 1] = 0
        self.assertEqual(project(True)[0][0, 0], 0)
        dynamic[0, 1] = CURRENT_HIT
        self.assertEqual(project(True)[0][0, 0], CURRENT_HIT)
        hard[0, 0] = True
        dynamic[0, 1] = LOCAL_FREE
        self.assertEqual(project(True)[0][0, 0], HARD)

    def test_parking_ground_revokes_only_approved_prior_and_retains_confirmed_clearance(self):
        from perception.environment.footprint_evidence import prepare_footprint_evidence
        from navigation.planning.reference import ReferenceRuntime

        def parked(layers):
            layers['occupancy'][20, 26] = 100
        asset = flat_asset(edit=parked)
        mask = np.zeros(asset.flat_prior.occupancy.shape, bool)
        mask[20, 26] = True
        asset.parking_mask, asset.parking_binding = mask, 'approved-parking'
        engine = FlatMapEnvironment(asset, self.config)
        static = GridSnapshot(dict(asset.snapshot.metadata, shape=list(mask.shape)), asset.snapshot.layers)
        surface = [[.64, .05, -1.], [.66, .05, -1.]]
        footprint = [[.62, .02], [.68, .02], [.68, .08], [.62, .08]]
        vehicle = VehicleGeometry(np.asarray(footprint)-[.65,.05], np.eye(4), source='test')
        reference = ReferenceRuntime(dict(load_planning(), safety_margin_m=0.), {},
                                     vehicle, worker_factory=FakeWorker)

        def check(grid, value, evidence, status):
            self.assertEqual(grid.layers['map_evidence'][20, 26], evidence)
            scene = assemble_scene(grid, clock_domain='runtime_live', settings=self.config['scene'])
            local = scene.verify_navigation(asset=asset, check_asset=True)
            self.assertEqual(cell(local, .65, field='occupancy'), value)
            self.assertEqual(prepare_footprint_evidence(scene, asset).status(footprint, 0.), status)
            prior, _ = reference_overlay(static, local, grid, np.eye(3), scene)
            self.assertEqual(cell(prior, .65, field='occupancy'), value)
            self.assertEqual(cell(prior, .55, field='occupancy'), 100)
            self.assertEqual(reference._mapped_evidence_status(
                {'request': {}}, scene, asset, static, np.array([[.65, .05, 0.]]), local), status)

        check(update(engine, 2.), 100, 0, 'occupied')
        check(update(engine, 2.1, surface), -1, PARKING_UNKNOWN, 'unknown')
        heights = self.collision_heights()
        def with_rays(stamp, values):
            rays = [[1.75, .05, z-1.] for z in values]
            origins = [[0., .05, 0.]]*2 + [[0., .05, z] for z in values]
            return update(engine, stamp, surface+rays, origins=origins)

        check(with_rays(2.15, heights[:3]), -1, PARKING_UNKNOWN, 'unknown')
        cleared = with_rays(2.7, heights[3:])
        check(cleared, 0, PARKING_FREE, 'free')
        self.assertEqual(cell(cleared, .65, field='navigation_source_stamp'), 2.15)
        check(update(engine, 2.8), 0, PARKING_FREE, 'free')
        update(engine, 3.0, sensor_x=-1.75)
        returned = update(engine, 3.21)
        check(returned, 0, PARKING_FREE, 'free')
        self.assertEqual(cell(returned, .65, field='navigation_source_stamp'), 2.15)
        check(update(engine, 3.3, surface+[[.65, .05, -.4]]), 100, CURRENT_HIT, 'occupied')
        check(update(engine, 3.4, surface), 100, RETAINED, 'occupied')
        check(with_rays(3.6, heights[3:]), -1, PARKING_UNKNOWN, 'unknown')
        unavailable = update(engine, 3.7, valid=False)
        self.assertEqual(unavailable.metadata['geometry_status'], 'GROUND_UNAVAILABLE')
        check(update(engine, 3.8, generation=1), -1, PARKING_UNKNOWN, 'unknown')
        check(update(FlatMapEnvironment(asset, self.config), 3.8), 100, 0, 'occupied')
        engine.reset()
        check(update(engine, 2.0), 100, 0, 'occupied')
        self.assertEqual(asset.snapshot.layers['occupancy'][20, 26], 100)

    def test_parking_accepts_either_order_but_never_clears_under_a_table(self):
        def parked(layers):
            layers['occupancy'][20, 26] = 100
            for key, z in [('obstacle_min_z', .68), ('obstacle_max_z', .72)]:
                layers[key] = np.full(layers['occupancy'].shape, z, np.float32)

        asset = flat_asset(edit=parked)
        mask = np.zeros(asset.flat_prior.occupancy.shape, bool)
        mask[20, 26] = True
        asset.parking_mask, asset.parking_binding = mask, 'approved-parking'
        engine = FlatMapEnvironment(asset, self.config)
        ground = [[.64, .05, -1.], [.66, .05, -1.]]
        update(engine, 2., ground)
        for stamp, height in [(2.2, .62), (3., .65), (3.5, .76)]:
            grid = self.scan_heights(engine, stamp, crossings=(height,))
            self.assertEqual(cell(grid,.65), -1)
        cleared = self.scan_heights(engine, 4., crossings=(.71,))
        self.assertEqual(cell(cleared,.65), 0)
        self.assertEqual(cell(cleared,.65,field='navigation_source_stamp'), 2.)
        self.scan_heights(engine, 4.1, hits=(.7,))
        self.assertEqual(cell(self.scan_heights(engine, 5., crossings=(.7,)),.65), -1)
        self.assertEqual(cell(update(engine, 6., ground),.65), 0)
        self.assertEqual(cell(update(engine, 6.1, ground),.55), 100)

    def test_long_clearance_requires_fresh_ground_and_separate_height_groups(self):
        engine = self.locked_heights()
        self.scan_heights(engine, 4.2, crossings=(.6,))
        self.scan_heights(engine, 6.5, crossings=(1.2,))
        self.assertEqual(cell(update(engine, 6.6),.65,field='navigation_source'), PENDING)
        ground = [[.64,.05,-1.], [.66,.05,-1.]]
        self.assertEqual(cell(update(engine, 7., ground),.65), 0)
        engine = self.locked_heights()
        update(engine, 4.3, ground)
        self.scan_heights(engine, 4.5, crossings=(.6,))
        self.scan_heights(engine, 4.6, hits=(1.2,))
        self.scan_heights(engine, 5., crossings=(1.2,))
        self.assertEqual(cell(update(engine, 7., ground),.65,field='navigation_source'), PENDING)
        self.assertEqual(cell(self.scan_heights(engine, 7.2, crossings=(.6,)),.65), 0)

    def test_continuous_long_obstacle_uses_three_ranges_across_expiry(self):
        engine = FlatMapEnvironment(flat_asset(), self.config)
        for stamp in np.linspace(2., 4., 11):
            self.scan_heights(engine,stamp,hits=np.linspace(.24, 1.44, 25))
        self.scan_heights(engine,4.2,crossings=(.35,1.32))
        grid = update(engine,6.5,[[.64,.05,-1.], [.66,.05,-1.]])
        self.assertEqual(cell(grid,.65,field='navigation_source'), PENDING)
        self.assertEqual(cell(self.scan_heights(engine,7.,crossings=(.88,)),.65), 0)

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

    def test_person_returns_do_not_accumulate_but_contact_and_walls_remain(self):
        asset = flat_asset()
        engine = FlatMapEnvironment(asset,self.config)
        points = [[.86,.05,z] for z in (.16,.20,.23)] + [[.55,.05,.2]]
        for stamp in (2.,2.1,2.2):
            row = person_scan(stamp,.86)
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
                row = person_scan(1.9 if reason=='stale' else 2.,.86)
                if reason=='wrong_observation': row['observation_id'] = 'another scan'
                if reason=='wrong_pose': row['world_from_lidar'][2][3] += .1
                if reason=='wrong_stamp_ns': row['stamp_ns'] -= 1
                if reason=='unmatched': row['tracks'][0]['detection_index'] = None
                if reason=='predicted': row['tracks'][0]['state'] = 'predicted'
                grid = update(engine,2.,points,people=row)
                self.assertEqual(grid.metadata['dynamic_filter']['masked_points'],0)
                self.assertEqual(cell(grid,.86),100)

    def test_recent_predicted_person_requires_current_cluster_and_keeps_collision(self):
        asset = flat_asset()
        engine = FlatMapEnvironment(asset, self.config)
        stamp = 2.2
        row = person_scan(stamp, -.85)
        row['detections'] = []
        row['tracks'][0].update(state='predicted', last_observed_stamp_s=2., detection_index=None)
        body = [[-.85, .05, z] for z in (.16, .20, .23)]
        grid = update(engine, stamp, body, people=row)
        self.assertEqual(cell(grid, -.85), 0)
        self.assertTrue(grid.metadata['person_objects']['objects'][0]['current_only'])
        scene = assemble_scene(grid, clock_domain='runtime_live', people=row, settings=self.config['scene'])
        self.assertEqual(cell(scene.verify_navigation(asset=asset, check_asset=True), -.85, field='occupancy'), 100)

        grid = update(engine, 2.3, people=person_scan(2.3, -.85))
        self.assertNotIn('person_objects', grid.metadata)
        stale = person_scan(2.4, -.85)
        stale['tracks'][0].update(state='predicted', last_observed_stamp_s=2.1, detection_index=None)
        grid = update(engine, 2.4, body, people=stale)
        self.assertNotIn('person_objects', grid.metadata)
        self.assertEqual(cell(grid, -.85), 100)

    def test_t2_search_reads_checked_flat_contact_geometry(self):
        from navigation.search import check_pose

        asset = flat_asset()
        engine = FlatMapEnvironment(asset,self.config)
        pose = [-1.,.05,0.]
        geometry = VehicleGeometry([[-.06,-.06],[.06,-.06],[.06,.06],[-.06,.06]],np.eye(4),source='test')
        for stamp in (2.,2.1):
            people = person_scan(stamp,-.42) if stamp>2. else None
            points = [[-.42,.05,z] for z in (.16,.20,.23)] if people else []
            grid = update(engine,stamp,points,people=people)
            scene = assemble_scene(grid,clock_domain='runtime_live',people=people,settings=self.config['scene'])
            inputs = dict(scene=scene,global_grid=asset.snapshot,static_asset=asset,pose=pose,
                          local_pose=pose,stamp_s=stamp,clock_domain='runtime_live',geometry=geometry)
            status = check_pose(inputs,[-.7,.05,0.],now=stamp,clock_domain='runtime_live',anchor=pose[:2])
            self.assertEqual(status['static_status'],'free')
            self.assertEqual(status['valid'],people is None)

    def test_t3_view_route_checks_people_at_destination_and_other_hits_along_route(self):
        from navigation.planning.motion import load_motion_config
        from runtime.seating import SeatingWorker

        asset = flat_asset()
        engine = FlatMapEnvironment(asset,self.config)
        geometry = VehicleGeometry([[-.06,-.06],[.06,-.06],[.06,.06],[-.06,.06]],np.eye(4),source='test')
        worker = SeatingWorker(geometry,load_planning(),load_motion_config(),asset=asset)
        for stamp, endpoint, other_hit, expected in (
                (2.,-1.45,False,None),
                (2.1,-.65,False,'seating_view_current_path_occupied'),
                (2.2,-1.45,True,'seating_view_current_path_occupied')):
            people = person_scan(stamp,-.65)
            points = [[-.65,.05,z] for z in (.16,.20,.23)]
            if other_hit:
                points.append([-1.18,.05,.20])
            grid = update(engine,stamp,points,people=people)
            scene = assemble_scene(grid,clock_domain='runtime_live',people=people,settings=self.config['scene'])
            current = scene.verify_navigation(asset=asset, check_asset=True)
            route = dict(status='path_found',path=[[0.,.05,0.],[endpoint,.05,0.]],
                reference_overlay={'status':'valid'},local_check={'status':'free'})
            with self.subTest(stamp=stamp):
                if expected is None:
                    worker._audit_view(scene,route,current,np.eye(3))
                else:
                    with self.assertRaisesRegex(ValueError, expected):
                        worker._audit_view(scene,route,current,np.eye(3))

    def test_static_hard_manual_unknown_and_checked_asset(self):
        asset = flat_asset()
        grid = update(FlatMapEnvironment(asset,self.config),2.)
        self.assertEqual(cell(grid,.55,field='navigation_source'), HARD)
        self.assertEqual(cell(grid,.45,field='navigation_source'), MANUAL_FREE)
        self.assertEqual(cell(grid,1.15), -1)
        scene = assemble_scene(grid,clock_domain='runtime_live',settings=self.config['scene'])
        checked = scene.verify_navigation(asset=asset,check_asset=True)
        self.assertEqual(cell(checked,.55,field='occupancy'), 100)
        expires = grid.metadata['association']['measurement_stamp_s'] + self.config['association_max_age_s']
        scene.verify_navigation(now=expires-.01,asset=asset,check_asset=True)
        with self.assertRaisesRegex(ValueError,'future_or_stale'):
            scene.verify_navigation(now=expires+.01,asset=asset,check_asset=True)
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

    def test_old_or_wrong_height_crossings_do_not_release_a_band(self):
        engine = self.confirmed_heights((.3,1.2))
        self.scan_heights(engine,2.3,crossings=(.3,))
        late = self.scan_heights(engine,3.,crossings=(1.2,))
        self.assertEqual(cell(late,.65),100)
        missed = self.scan_heights(engine,3.1,crossings=(.29,.31))
        self.assertEqual(cell(missed,.65),100)
        cleared = self.scan_heights(engine,3.2,crossings=(.3,))
        self.assertEqual(cell(cleared,.65),0)

    def test_unknown_accumulates_only_recent_uninterrupted_rays(self):
        engine = FlatMapEnvironment(flat_asset(), self.config)
        def scan(t, heights, surface=False, generation=0):
            points = [[1.75, .05, z-1.] for z in heights]
            origins = [[0., .05, z] for z in heights]
            if surface:
                points.extend([[1.14, .05, -1.], [1.16, .05, -1.]])
                origins.extend([[0., .05, 0.]]*2)
            return update(engine, t, points, origins=origins, generation=generation)
        low, high = np.array_split(self.collision_heights(), 2)
        self.assertEqual(cell(scan(2., low), 1.15), -1)
        self.assertEqual(cell(scan(2.6, high, True), 1.15), -1)
        cleared = scan(2.7, low)
        self.assertEqual(cell(cleared, 1.15), 0)
        self.assertEqual(cell(cleared, 1.15, field='navigation_source_stamp'), 2.6)
        self.assertEqual(cell(scan(2.8, high, True, 1), 1.15), -1)
        self.assertEqual(cell(update(engine, 2.9, [[1.15, .05, -.4]], generation=1), 1.15), 100)
        self.assertNotEqual(cell(scan(3., low, True, 1), 1.15), 0)

    def test_confirmed_unknown_cell_stays_free_until_new_obstacle_or_association(self):
        from perception.environment.footprint_evidence import prepare_footprint_evidence

        asset = flat_asset()
        engine = FlatMapEnvironment(asset, self.config)
        static = GridSnapshot(dict(asset.snapshot.metadata, shape=[40, 40]), asset.snapshot.layers)
        surface = [[1.14, .05, -1.], [1.16, .05, -1.]]
        heights = self.collision_heights()
        points = surface+[[1.75, .05, z-1.] for z in heights]
        origins = [[0., .05, 0.]]*len(surface)+[[0., .05, z] for z in heights]

        first = update(engine, 2., points, origins=origins)
        self.assertEqual(cell(first, 1.15), 0)
        update(engine, 2.3, sensor_x=-1.75)
        remembered = update(engine, 3.)
        self.assertEqual(remembered.layers['map_evidence'][20, 31], REMEMBERED_FREE)
        self.assertEqual(cell(remembered, 1.15, field='navigation_source_stamp'), 2.)
        scene = assemble_scene(remembered, clock_domain='runtime_live', settings=self.config['scene'])
        local = scene.verify_navigation(asset=asset, check_asset=True)
        self.assertEqual(cell(local, 1.15, field='occupancy'), 0)
        footprint = [[1.12,.02], [1.18,.02], [1.18,.08], [1.12,.08]]
        self.assertEqual(prepare_footprint_evidence(scene, asset).status(footprint, 0.), 'free')
        revised, _ = reference_overlay(static, local, remembered, np.eye(3), scene)
        self.assertEqual(cell(revised, 1.15, field='occupancy'), 0)

        hit = update(engine, 3.1, [[1.15, .05, -.4]])
        self.assertEqual(cell(hit, 1.15), 100)
        self.assertEqual(cell(update(engine, 3.8), 1.15), -1)
        self.assertEqual(cell(update(engine, 4., points, origins=origins), 1.15), 0)
        self.assertEqual(cell(update(engine, 4.1, generation=1), 1.15), -1)

    def locked_heights(self, *, asset=None, x=.65):
        self.config['obstacle_ttl_s'] = .3
        engine = FlatMapEnvironment(asset or flat_asset(), self.config)
        for stamp in np.linspace(2.,4.,11):
            self.scan_heights(engine,stamp,hits=(.6,1.2),x=x)
        return engine

    def collision_heights(self):
        lower = self.config['min_obstacle_height_m']
        count = self.config['ray_height_layers']
        step = (self.config['max_height_m']-lower)/count
        return lower+(np.arange(count)+.5)*step

    def test_long_obstacle_needs_a_continuous_streak_and_renews_while_locked(self):
        self.config['obstacle_ttl_s'] = .3
        engine = FlatMapEnvironment(flat_asset(), self.config)
        for index in range(7):
            stamp = 2.+.35*index
            owned = person_scan(stamp,-.86)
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
        self.assertEqual(cell(expired,.65,field='navigation_source'),PENDING)
        self.assertEqual(cell(expired,.65,field='occupancy'),-1)
        self.assertTrue(cell(expired,.65,field='obstacle_expiry_unknown'))
        scene = assemble_scene(expired,clock_domain='runtime_live',settings=self.config['scene'])
        self.assertEqual(cell(scene.verify_navigation(asset=engine.asset,check_asset=True),.65,field='occupancy'),-1)
        new = self.scan_heights(engine,7.3,hits=(1.2,))
        self.assertEqual(cell(new,.65),100)
        self.assertFalse(cell(new,.65,field='obstacle_expiry_unknown'))
        self.assertTrue(cell(update(engine,7.51),.65,field='obstacle_expiry_unknown'))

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

    def test_planar_projection_tilt_limit(self):
        from perception.environment.navigation import planar_projection_allowed
        transform = np.eye(4)
        for angle, expected in ((9.2, True), (15., True), (15.01, False), (-16., False)):
            c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
            transform[1:3,1:3] = [[c,-s],[s,c]]
            self.assertEqual(planar_projection_allowed(transform), expected)

    def test_drop_requires_new_ground_to_clear(self):
        engine = FlatMapEnvironment(flat_asset(ramp=True),self.config)
        self.assertEqual(cell(update(engine,2.,[[-.45,.05,-2.30],[-.46,.05,-2.31]]),-.45), 100)
        self.assertEqual(cell(update(engine,6.),-.45), 100)
        self.assertEqual(cell(update(engine,6.1,[[-.45,.05,-1.],[-.46,.05,-1.]]),-.45), 0)

    def test_far_drop_votes_follow_map_cell_and_require_a_short_burst(self):
        engine = FlatMapEnvironment(flat_asset(width=148),dict(self.config,window_m=18.))
        low = [[7.04,.05,-1.30],[7.06,.05,-1.30]]
        self.assertEqual(cell(update(engine,2.,low),7.05),100)
        for t in (2.4,2.8):
            update(engine,t,low)
        self.assertEqual(cell(update(engine,4.9),7.05),0)
        update(engine,5.,low)
        update(engine,5.1,[[6.54,.05,-1.30],[6.56,.05,-1.30]],sensor_x=.5)
        update(engine,5.2,low)
        self.assertEqual(cell(update(engine,8.),7.05),100)
        self.assertEqual(cell(update(engine,8.1,[[7.04,.05,-1.],[7.06,.05,-1.]]),7.05),0)

    def test_far_drop_does_not_expire_on_manual_floor_or_after_near_hit(self):
        def edit(layers):
            layers['manual_edit'][20,91] = True
        engine = FlatMapEnvironment(flat_asset(width=148,edit=edit),dict(self.config,window_m=18.))
        update(engine,2.,[[7.05,.05,-1.30]]*2+[[7.15,.05,-1.30]]*2)
        update(engine,2.1,[[5.05,.05,-1.30]]*2,sensor_x=2.)
        grid = update(engine,5.)
        self.assertEqual(cell(grid,7.05),100)
        self.assertEqual(cell(grid,7.15),100)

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


class LocalFlatEnvironmentTest(unittest.TestCase):
    def setUp(self):
        self.config = load_config()
        self.config['window_m'] = 4.
        self.config['ground_tracking']['min_observations'] = 2
        self.config['dynamic']['enabled'] = False
        self.environment = LocalFlatEnvironment(self.config)
        axis = np.arange(-15, 16)*.1+.05
        x, y = np.meshgrid(axis, axis)
        self.floor = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]
        # Leave one cell under this fan with no measured floor.
        hole = np.isclose(self.floor[:, 0], .65) & np.isclose(self.floor[:, 1], .05)
        self.floor = self.floor[~hole]

    def update(self, stamp, *, heights=(), pose_x=0., pose_y=0., generation=0, hit=False, association=None):
        pose = np.eye(4)
        pose[:3, 3] = [pose_x, pose_y, 1.]
        returns = np.asarray([[1.75, .05, z] for z in heights]).reshape(-1, 3)
        origins = np.asarray([[.05, .05, z] for z in heights]).reshape(-1, 3)
        returns = np.concatenate((returns, self.floor))
        origins = np.concatenate((origins, self.floor+[0., 0., 1.]))
        if hit:
            returns = np.vstack((returns, [.55, .05, .6]))
            origins = np.vstack((origins, pose[:3, 3]))
        return self.environment.update(returns-pose[:3, 3], pose, stamp, ('test', generation), frame='odom',
            association={} if association is None else association, ray_origins=origins,
            localization_source='roll_fast_lio', sensor_frame='lidar')

    @staticmethod
    def cell(grid, x=.55, y=.05, field='navigation_occupancy'):
        ix, iy = np.floor((np.asarray([x, y])-grid.metadata['origin_xy'])/grid.metadata['resolution']).astype(int)
        return grid.layers[field][iy, ix]

    def test_free_requires_measured_ground_and_all_collision_heights(self):
        warming = self.update(1.)
        self.assertEqual(warming.metadata['geometry_status'], 'GROUND_UNAVAILABLE')
        self.assertTrue((warming.layers['occupancy'] == -1).all())
        cell = query_geometry(warming, [[.55, .05]], frame='odom')[0]
        self.assertEqual((cell['state'], cell['coverage'], cell['last_observed_s']), ('unknown', None, None))
        high_only = self.update(1.1, heights=[1.77])
        self.assertTrue(self.cell(high_only, field='ground_support'))
        self.assertEqual(self.cell(high_only), -1)
        covered = self.update(1.2, heights=(.26,.54,.82,1.1,1.38))
        self.assertNotIn('map_evidence', covered.layers)
        self.assertNotIn('map_evidence_window', covered.metadata)
        self.assertEqual(self.cell(covered, field='navigation_source'), LOCAL_FREE)
        self.assertEqual(self.cell(covered, field='navigation_source_stamp'), 1.1)
        self.assertEqual(self.cell(covered, field='occupancy'), -1)
        self.assertEqual(self.cell(covered, x=.65), -1)
        self.assertFalse(self.cell(covered, x=.65, field='ground_support'))
        self.assertEqual(self.cell(covered, x=1.85, y=.05), -1)

        shifted = self.update(1.3, pose_x=.25)
        scene = assemble_scene(shifted, clock_domain='runtime_bag', settings=self.config['scene'])
        self.assertEqual(self.cell(scene.verify_navigation(check_asset=True), field='occupancy'), 0)
        self.assertEqual(self.cell(shifted, field='navigation_source_stamp'), 1.1)
        # A cached local verification cannot authorize the same snapshot against a map.
        scene.verify_navigation()
        with self.assertRaisesRegex(ValueError, 'static asset'):
            scene.verify_navigation(asset=object())

        with_hit = self.update(1.4, pose_x=.25, hit=True)
        self.assertEqual(self.cell(with_hit, field='navigation_source'), CURRENT_HIT)
        retained = self.update(1.5, pose_x=.25)
        self.assertEqual(self.cell(retained, field='navigation_source'), RETAINED)
        expired = self.update(1.8, pose_x=.25)
        self.assertEqual(self.cell(expired), -1)
        reset = self.update(1.9, pose_x=.25, generation=1)
        self.assertEqual(reset.metadata['geometry_status'], 'GROUND_UNAVAILABLE')

    def test_revisiting_a_long_obstacle_preserves_hit_time_and_requires_new_rays(self):
        heights = np.arange(.16, 1.78, .1)
        self.update(1.)
        initial = self.update(1.05, heights=heights)
        self.assertEqual(self.cell(initial, x=.45), 0)
        for index in range(8):
            self.update(1.1+index*.3, hit=True)
        away = self.update(3.3, pose_x=-2.)
        self.assertLess(away.metadata['origin_xy'][0]+self.config['window_m'], .55)
        returned = self.update(3.4)
        self.assertEqual(self.cell(returned, field='navigation_source'), RETAINED)
        self.assertAlmostEqual(self.cell(returned, field='navigation_source_stamp'), 3.2)
        self.assertEqual(self.cell(returned, x=.45), -1)

        self.update(3.5, pose_x=-2.)
        partial = self.update(5.3, heights=(.59,))
        self.assertEqual(self.cell(partial, field='navigation_source'), PENDING)
        self.update(5.4, pose_x=-2.)
        returned = self.update(5.5, heights=heights[-1:])
        self.assertEqual(self.cell(returned, field='navigation_source'), PENDING)
        self.assertTrue(self.cell(returned, field='obstacle_expiry_unknown'))
        self.assertTrue(np.isnan(self.cell(returned, field='navigation_source_stamp')))
        reviewed = self.update(5.6, heights=(.26,.54,.6,.82,1.1,1.38))
        self.assertFalse(self.cell(reviewed, field='obstacle_expiry_unknown'))
        self.assertEqual(self.cell(reviewed, field='navigation_source'), LOCAL_FREE)
        self.assertEqual(self.cell(reviewed, field='navigation_source_stamp'), 5.5)

    def test_generation_change_discards_long_obstacles_outside_the_window(self):
        self.update(1.)
        for index in range(8):
            self.update(1.1+index*.3, hit=True)
        self.update(3.3, pose_y=-2.)
        self.update(3.4, pose_y=-2., generation=1)
        returned = self.update(3.5, generation=1)
        self.assertEqual(returned.metadata['geometry_status'], 'OBSERVED')
        self.assertEqual(self.cell(returned), -1)
        self.assertFalse(self.cell(returned, field='obstacle_expiry_unknown'))
