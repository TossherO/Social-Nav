"""Regression cases for the ordinary mapped runtime's two-dimensional evidence."""

from types import SimpleNamespace
import unittest

import numpy as np

from perception.environment.flat_map import FlatMapEnvironment, FlatPrior, HARD, MANUAL_FREE, PENDING, STATIC_FREE
from perception.environment.layers import GridSnapshot, load_config
from perception.environment.scene import assemble_scene


def flat_asset(*, future=False, ramp=False, edit=None):
    shape = (40,40)
    cells = np.zeros(shape,np.int8)
    cells[20,25] = 100
    cells[20,31] = -1
    ground = np.zeros(shape,np.float32)
    if ramp:
        ground[:,28:] = np.arange(12)*.042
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


def update(engine, t, points=(), *, origins=None, valid=True, generation=0):
    pose = np.eye(4)
    pose[2,3] = 1.
    association = dict(
        valid=valid, status='PRIOR_ASSOCIATED' if valid else 'LOCAL_ONLY',
        stamp_s=t, measurement_stamp_s=t-.05, map_id='floor', map_frame='map',
        map_from_local=np.eye(4).tolist(), local_session_id='scan', local_generation=generation,
        association_session='match', association_generation=generation, map_revision='floor_1',
        local_frame='odom')
    return engine.update(np.asarray(points,np.float32).reshape(-1,3),pose,t,('scan',generation),
                         frame='odom',association=association,ray_origins=origins)


def cell(grid, x, y=.05, field='navigation_occupancy'):
    ij = np.floor((np.asarray([x,y])-grid.metadata['origin_xy'])/.1).astype(int)
    return grid.layers[field][ij[1],ij[0]]


class FlatEnvironmentTest(unittest.TestCase):
    def setUp(self):
        self.config = load_config()
        self.config['window_m'] = 4.

    def test_static_hard_manual_unknown_and_checked_asset(self):
        asset = flat_asset()
        grid = update(FlatMapEnvironment(asset,self.config),2.)
        self.assertEqual(cell(grid,.55,field='navigation_source'), HARD)
        self.assertEqual(cell(grid,.45,field='navigation_source'), MANUAL_FREE)
        self.assertEqual(cell(grid,1.15), -1)
        scene = assemble_scene(grid,clock_domain='runtime_live',settings=self.config['scene'])
        checked = scene.verify_navigation(asset=asset,check_asset=True)
        self.assertEqual(cell(checked,.55,field='occupancy'), 100)
        with self.assertRaisesRegex(ValueError,'future_or_stale'):
            scene.verify_navigation(now=2.5,asset=asset,check_asset=True)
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

    def test_confirmed_obstacle_does_not_expire_to_static_free(self):
        engine = FlatMapEnvironment(flat_asset(),self.config)
        obstacle = [[.65,.05,.2]]  # 1.2 m above the floor.
        for t in (2.,2.1,2.2):
            self.assertEqual(cell(update(engine,t,obstacle),.65), 100)
        under = [[1.45,.05,-.45]]
        waiting = update(engine,4.3,under,origins=[[0.,.05,.55]])
        self.assertEqual(cell(waiting,.65,field='navigation_source'), PENDING)
        around = [[1.45,.05,.19],[1.45,.05,.21]]
        waiting = update(engine,4.35,around,origins=[[0.,.05,1.19],[0.,.05,1.21]])
        self.assertEqual(cell(waiting,.65,field='navigation_source'), PENDING)
        through = [[1.45,.05,.2]]
        self.assertEqual(cell(update(engine,4.4,through,origins=[[0.,.05,1.2]]),.65), 0)
        self.assertEqual(cell(update(engine,4.5,through,origins=[[0.,.05,1.2]]),.55), 100)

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
                first = self.scan_heights(engine,4.3,crossings=heights[:1])
                self.assertEqual(cell(first,.65,field='navigation_source'), PENDING)
                last = self.scan_heights(engine,4.5,crossings=heights[1:])
                self.assertEqual(cell(last,.65,field='navigation_source'), STATIC_FREE)

    def test_new_hit_cancels_its_own_clear_evidence_and_wins_same_scan(self):
        engine = self.confirmed_heights((.3,1.2))
        self.scan_heights(engine,4.3,crossings=(.3,))
        again = self.scan_heights(engine,4.4,hits=(.3,),crossings=(.3,1.2))
        self.assertEqual(cell(again,.65),100)
        high_only = self.scan_heights(engine,4.5,crossings=(1.2,))
        self.assertEqual(cell(high_only,.65),100)
        self.assertEqual(cell(self.scan_heights(engine,4.6,crossings=(.3,)),.65),0)

        engine = self.confirmed_heights((.3,1.2))
        self.scan_heights(engine,4.3,crossings=(.3,))
        self.scan_heights(engine,4.4,hits=(1.2,))
        self.assertEqual(cell(self.scan_heights(engine,4.5,crossings=(1.2,)),.65),0)

    def test_old_or_wrong_height_crossings_do_not_release_a_band(self):
        engine = self.confirmed_heights((.3,1.2))
        self.scan_heights(engine,4.3,crossings=(.3,))
        late = self.scan_heights(engine,5.,crossings=(1.2,))
        self.assertEqual(cell(late,.65,field='navigation_source'), PENDING)
        missed = self.scan_heights(engine,5.1,crossings=(.29,.31))
        self.assertEqual(cell(missed,.65,field='navigation_source'), PENDING)
        self.assertEqual(cell(self.scan_heights(engine,5.2,crossings=(.3,)),.65),0)

    def test_releasing_an_obstacle_does_not_certify_static_unknown(self):
        engine = self.confirmed_heights((.3,1.2), x=1.15)
        self.scan_heights(engine,4.3,crossings=(.3,))
        last = self.scan_heights(engine,4.4,crossings=(1.2,))
        self.assertEqual(cell(last,1.15),-1)
        self.assertNotEqual(cell(last,1.15,field='navigation_source'), PENDING)

    def test_loss_of_association_discards_historical_hits(self):
        engine = FlatMapEnvironment(flat_asset(),self.config)
        for t in (2.,2.1,2.2):
            update(engine,t,[[.65,.05,-.7]])
        invalid = update(engine,2.3,valid=False)
        self.assertTrue((invalid.layers['occupancy'] == -1).all())
        self.assertEqual(cell(update(engine,2.4,generation=1),.65), 0)

    def test_reset_does_not_carry_crossings_into_a_new_association(self):
        engine = self.confirmed_heights((.3,1.2))
        self.scan_heights(engine,2.3,crossings=(.3,))
        update(engine,2.31,valid=False)
        for stamp in (2.32,2.42,2.52):
            self.scan_heights(engine,stamp,hits=(.3,1.2))
        self.assertEqual(cell(self.scan_heights(engine,2.62,crossings=(1.2,)),.65),100)
        self.assertEqual(cell(self.scan_heights(engine,2.72,crossings=(.3,)),.65),0)

    def test_only_a_weak_hit_expires_without_another_observation(self):
        engine = FlatMapEnvironment(flat_asset(),self.config)
        self.scan_heights(engine,2.,hits=(.3,))
        self.assertEqual(cell(update(engine,3.),.65,field='navigation_source'),STATIC_FREE)
        engine = self.confirmed_heights((.3,1.2))
        self.assertEqual(cell(update(engine,10.),.65,field='navigation_source'),PENDING)

    def test_drop_requires_new_ground_to_clear_and_steep_floor_stays_unknown(self):
        engine = FlatMapEnvironment(flat_asset(ramp=True),self.config)
        self.assertEqual(cell(update(engine,2.,[[-.45,.05,-2.30],[-.46,.05,-2.31]]),-.45), 100)
        self.assertEqual(cell(update(engine,6.),-.45), 100)
        self.assertEqual(cell(update(engine,6.1,[[-.45,.05,-1.],[-.46,.05,-1.]]),-.45), 0)
        self.assertEqual(cell(update(engine,6.2),1.45), -1)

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

    def test_manual_floor_uses_connected_survey_not_display_estimate(self):
        target = (20,32)
        def edit(layers):
            layers['manual_edit'][target] = True
            layers['ground_support'][target] = False
            layers['ground_estimated'][target] = True
            layers['ground_z'][target] = 1.5
            layers['last_observed'][target] = np.nan

        asset = flat_asset(edit=edit)
        self.assertFalse(asset.flat_prior.trusted[target])
        self.assertFalse(asset.flat_prior.measured[target])
        self.assertEqual(asset.flat_prior.floor[target],0.)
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
        blocked = flat_asset(edit=separated)
        self.assertFalse(blocked.flat_prior.manual[target])
        self.assertEqual(cell(update(FlatMapEnvironment(blocked,self.config),2.),1.25),-1)

    def test_manual_floor_rejects_an_elevation_jump_and_future_neighbor(self):
        target = (20,32)
        def edit(layers):
            layers['manual_edit'][target] = True
            layers['ground_support'][target] = False
            layers['ground_z'][target] = .45
            layers['last_observed'][target] = np.nan
        stepped = flat_asset(edit=edit)
        self.assertFalse(stepped.flat_prior.manual[target])

        def future_floor(layers):
            edit(layers)
            layers['ground_z'][target] = np.nan
            layers['last_observed'][:,26:] = 3.
            layers['last_observed'][target] = np.nan
        newer = flat_asset(edit=future_floor)
        engine = FlatMapEnvironment(newer,self.config)
        self.assertTrue(newer.flat_prior.manual[target])
        self.assertEqual(cell(update(engine,2.),1.25),-1)
        self.assertEqual(cell(update(engine,3.),1.25,field='navigation_source'),MANUAL_FREE)
