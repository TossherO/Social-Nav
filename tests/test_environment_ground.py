"""Rigid sensor floor tracking rejects raised furniture without inventing free cells."""
import unittest
import numpy as np
from perception.environment.ground import GroundTracker
from perception.environment.layers import load_config,LocalEnvironmentMap
from perception.environment.poses import PoseTimeline


def scalar_ground_plane(points,sensor,config):
    """Frozen scalar oracle for sampling, numeric thresholds and first-max ties."""
    delta=points-sensor
    samples=points[(np.linalg.norm(delta[:,:2],axis=1)<config['ground_fit_radius_m']) &
        (delta[:,2]<-config['ground_min_below_sensor_m']) & (delta[:,2]>-config['ground_max_below_sensor_m'])]
    if len(samples)<config['ground_min_points']:return None
    samples=samples[::max(1,int(np.ceil(len(samples)/3000)))]
    xy=np.c_[samples[:,:2],np.ones(len(samples))];random=np.random.default_rng(0);best=None
    for _ in range(40):
        index=random.choice(len(samples),3,replace=False)
        if abs(np.linalg.det(xy[index]))<1e-6:continue
        plane=np.linalg.solve(xy[index],samples[index,2])
        if np.linalg.norm(plane[:2])>np.tan(config['ground_max_slope_rad']):continue
        mask=np.abs(xy@plane-samples[:,2])<=config['ground_tolerance_m']
        if best is None or mask.sum()>best[0]:best=(int(mask.sum()),mask)
    if best is None or best[0]<max(config['ground_min_points'],len(samples)*config['ground_min_ratio']):return None
    plane=np.linalg.lstsq(xy[best[1]],samples[best[1],2],rcond=None)[0]
    return None if np.linalg.norm(plane[:2])>np.tan(config['ground_max_slope_rad']) else plane


class GroundBatchTests(unittest.TestCase):
    def test_selected_support_cells_keep_full_raster_seeds_and_distances(self):
        from perception.environment.geometry import nearest_support
        mask = np.zeros((8, 12), bool)
        mask[2, 2] = mask[2, 6] = mask[6, 6] = True
        cells = (np.array([2, 2, 7, 4, 2]), np.array([4, 2, 11, 6, 4]))
        distances, nearest = nearest_support(mask)
        sampled_distances, sampled_nearest = nearest_support(mask, cells=cells)
        np.testing.assert_array_equal(sampled_distances, distances[cells])
        for actual, expected in zip(sampled_nearest, nearest):
            np.testing.assert_array_equal(actual, expected[cells])

    def test_spatial_keys_preserve_signed_cell_order_and_first_low_point(self):
        from perception.environment.ground import spatial_floor_points
        config=load_config();settings=GroundTracker.DEFAULTS
        points=np.array([[.1,.1,-.85],[-.1,.1,-.84],[-.1,-.1,-.83],[.1,-.1,-.82],
            [-.11,-.11,-.83],[.11,.11,-.50]])
        support,seeds=spatial_floor_points(points,np.zeros(3),config,settings)
        # Positive-positive cell is a vertical column; duplicate lows keep scan order.
        np.testing.assert_equal(support,points[[1,2,3,4]])
        np.testing.assert_equal(seeds,points[[2,1,3]])

    def test_batch_preserves_scalar_hypotheses_inliers_and_refit(self):
        from perception.environment.geometry import ground_plane
        config=load_config();rng=np.random.default_rng(30)
        for count in (29,30,60,301,3000,3001,9001):
            for dtype in (np.float32,np.float64):
                sensor=np.array([17.2,-11.8,.3],dtype=dtype)
                points=np.c_[rng.uniform(-7,7,(count,2)),rng.normal(-.85,.015,count)]
                points[:,2]+=.02*points[:,0];points[::7,2]+=.3
                points=points.astype(dtype)+sensor
                np.testing.assert_equal(ground_plane(points,sensor,config),scalar_ground_plane(points,sensor,config))

    def test_batch_preserves_degenerate_and_threshold_cases(self):
        from perception.environment.geometry import ground_plane
        config=load_config();sensor=np.zeros(3)
        x,y=np.meshgrid(np.linspace(-2,2,30),np.linspace(-2,2,30))
        for scale in (0.,1.-1e-13,1.,1.+1e-13):
            z=-.85+x.ravel()*np.tan(config['ground_max_slope_rad'])*scale
            points=np.c_[x.ravel(),y.ravel(),z]
            for error in (0.,config['ground_tolerance_m']-1e-14,config['ground_tolerance_m']+1e-14):
                cloud=points.copy();cloud[::3,2]+=error
                np.testing.assert_equal(ground_plane(cloud,sensor,config),scalar_ground_plane(cloud,sensor,config))
        line=np.c_[np.linspace(-2,2,100),np.zeros(100),np.full(100,-.85)]
        self.assertIsNone(ground_plane(line,sensor,config))

    def test_identical_groups_share_fit_without_changing_source_priority(self):
        from unittest.mock import patch
        import perception.environment.ground as ground
        config=load_config();tracker=GroundTracker(config['ground_tracking'])
        x,y=np.meshgrid(np.linspace(-3,3,30),np.linspace(-3,3,30));points=np.c_[x.ravel(),y.ravel(),np.full(x.size,-.85)]
        with patch.object(ground,'fit_ground_plane',wraps=ground.fit_ground_plane) as fit:
            for _ in range(6):plane,status=tracker.fit(points,np.zeros(3),config)
            self.assertEqual(fit.call_count,6)
        self.assertIsNotNone(plane);self.assertEqual(status['fit_source'],'spatial_low')


class FloorTests(unittest.TestCase):
    def test_low_support_error_uses_its_own_limit(self):
        config = load_config()
        x, y = np.meshgrid(np.linspace(-2.8, 2.8, 22), np.linspace(-2.8, 2.8, 22))
        noise = np.random.default_rng(4).normal(size=x.size)
        points = np.c_[x.ravel(), y.ravel(), -.85 + .06 * noise]
        settings = dict(config['ground_tracking'], min_observations=1)
        plane, accepted = GroundTracker(settings).fit(points, np.zeros(3), config)
        self.assertIsNotNone(plane)
        previous_limit = config['ground_tolerance_m'] / 3
        self.assertGreater(accepted['low_support_error_m'], previous_limit)
        self.assertLess(accepted['low_support_error_m'], settings['max_low_support_error_m'])
        plane, rejected = GroundTracker(dict(settings, max_low_support_error_m=previous_limit)).fit(
            points, np.zeros(3), config)
        self.assertIsNone(plane)
        self.assertEqual(rejected['reason'], 'ground_fit_or_extrapolation_uncertain')
        self.assertEqual(accepted['height_uncertainty_m'], rejected['height_uncertainty_m'])

    def test_ground_history_reuses_stationary_window_and_keeps_sealed_layers(self):
        config=load_config()
        config['compute']['backend']='cpu'
        model=LocalEnvironmentMap(config)
        self.addCleanup(model.close)
        x,y=np.meshgrid(np.linspace(-3,3,30),np.linspace(-3,3,30))
        floor=np.c_[x.ravel(),y.ravel(),np.full(x.size,-.85)]
        unshifted=np.eye(4)
        identity=('test',0)
        for i in range(5):
            first=model.update(floor,unshifted,1+i*.1,identity,scan_duration=.1)
        self.assertTrue(first.layers['ground_support'].any())
        sealed={name:array.copy() for name,array in first.layers.items()}
        work_arrays=(model.ground_z,model.ground_seen,model.ground_conflicts,model.ground_conflict_heights)

        next_floor=floor.copy()
        next_floor[:,2]+=.02
        second=model.update(next_floor,unshifted,2.,identity,scan_duration=.1)
        for old,current in zip(work_arrays,(model.ground_z,model.ground_seen,model.ground_conflicts,
                                          model.ground_conflict_heights)):
            self.assertIs(old,current)
        self.assertFalse(np.array_equal(sealed['ground_z'],second.layers['ground_z'],equal_nan=True))

        shifted=np.eye(4)
        shifted[0,3]=.15
        missing=np.empty((0,3))
        prior=model.ground_z.copy()
        prior_stamps=model.ground_seen.copy()
        expiry=2.+config['voxel_ttl_s']
        moved=model.update(missing,shifted,expiry,identity)
        self.assertAlmostEqual(moved.metadata['origin_xy'][0]-second.metadata['origin_xy'][0],config['resolution'])
        np.testing.assert_array_equal(model.ground_z[:,:-1],prior[:,1:])
        np.testing.assert_array_equal(model.ground_seen[:,:-1],prior_stamps[:,1:])
        self.assertTrue(moved.layers['ground_support'].any())
        self.assertTrue(np.isnan(model.ground_z[:,-1]).all())
        aged=model.update(missing,shifted,expiry+.001,identity)
        self.assertFalse(aged.layers['ground_support'].any())
        self.assertTrue(np.isnan(aged.layers['ground_z']).all())
        for name,array in first.layers.items():
            self.assertFalse(array.flags.writeable)
            np.testing.assert_array_equal(array,sealed[name])

    def test_dense_wall_returns_do_not_tilt_the_visible_floor(self):
        config=load_config();tracker=GroundTracker(config['ground_tracking'])
        x,y=np.meshgrid(np.linspace(-2,2,40),np.linspace(2.5,5.5,35))
        floor=np.c_[x.ravel(),y.ravel(),-.85+.02*x.ravel()]
        y,z=np.meshgrid(np.linspace(.5,5.5,100),np.linspace(-.75,-.21,30))
        walls=np.r_[np.c_[np.full(y.size,-1.3),y.ravel(),z.ravel()],
                    np.c_[np.full(y.size,1.3),y.ravel(),z.ravel()]]
        for _ in range(5):plane,status=tracker.fit(np.r_[floor,walls],np.zeros(3),config)
        self.assertIsNotNone(plane);self.assertAlmostEqual(tracker.reference,.85,places=2)
        self.assertAlmostEqual(plane[0],.02,places=2)

    def test_far_narrow_floor_cannot_lock_an_extrapolated_sensor_height(self):
        config=load_config();tracker=GroundTracker(config['ground_tracking'])
        x,y=np.meshgrid(np.linspace(-2,2,50),np.linspace(4.9,5.7,30))
        floor=np.c_[x.ravel(),y.ravel(),np.full(x.size,-.85)]
        a,b=np.meshgrid(np.linspace(-1,1,20),np.linspace(1,2,20))
        foreground=np.c_[a.ravel(),b.ravel(),np.full(a.size,-.4)]
        for _ in range(8):plane,status=tracker.fit(np.r_[floor,foreground],np.zeros(3),config)
        self.assertIsNone(plane);self.assertIsNone(tracker.reference)
        self.assertEqual(status['reason'],'ground_fit_or_extrapolation_uncertain')
        self.assertAlmostEqual(status['measured_height_m'],.85,places=2)

    def test_wrong_high_floor_reference_recovers_after_lower_ground_confirmation(self):
        config=load_config();tracker=GroundTracker(config['ground_tracking']);tracker.reference=.54
        x,y=np.meshgrid(np.linspace(-3,3,25),np.linspace(-3,3,25))
        floor=np.c_[x.ravel(),y.ravel(),np.full(x.size,-.85)]
        for _ in range(config['ground_tracking']['reacquire_observations']-1):
            plane,status=tracker.fit(floor,np.zeros(3),config)
            self.assertIsNone(plane);self.assertAlmostEqual(tracker.reference,.54)
            self.assertFalse(status['clear_ground_history'])
            self.assertTrue(status['history_suspended'])
        plane,status=tracker.fit(floor,np.zeros(3),config)
        self.assertIsNotNone(plane);self.assertAlmostEqual(tracker.reference,.85,places=2)
        self.assertTrue(status['reference_changed'])
        self.assertTrue(status['clear_ground_history'])
        self.assertFalse(status['history_suspended'])
        table=floor.copy();table[:,2]=-.3
        for _ in range(12):
            plane,status=tracker.fit(table,np.zeros(3),config)
            self.assertIsNone(plane);self.assertAlmostEqual(tracker.reference,.85)

    def test_reference_height_alarm_keeps_matching_spatial_ground_history(self):
        config=load_config();config['compute']['backend']='cpu'
        model=LocalEnvironmentMap(config);self.addCleanup(model.close)
        x,y=np.meshgrid(np.linspace(-3,3,40),np.linspace(-3,3,40))
        floor=np.c_[x.ravel(),y.ravel(),np.full(x.size,-.85)]
        for i in range(5):view=model.update(floor,np.eye(4),1+i*.1,('test',0),scan_duration=.1)
        self.assertTrue(view.layers['ground_support'].any())
        previous_ground=model.ground_z.copy();previous_times=model.ground_seen.copy()
        model.ground_tracker.reference=.54  # Explicit fault injection, not sensor feedback.
        view=model.update(floor,np.eye(4),1.6,('test',0),scan_duration=.1)
        self.assertTrue(view.layers['ground_support'].any())
        self.assertFalse(view.layers['ground_conflict'].any())
        np.testing.assert_array_equal(model.ground_z,previous_ground)
        np.testing.assert_array_equal(model.ground_seen,previous_times)
        self.assertTrue(view.metadata['ground_tracking']['reference_pending'])
        self.assertFalse(view.metadata['ground_tracking']['history_suspended'])

    def test_far_ground_projects_without_seeding_conflict_or_overwriting_trusted_history(self):
        config = load_config()
        config['compute']['backend'] = 'cpu'
        model = LocalEnvironmentMap(config)
        self.addCleanup(model.close)
        x, y = np.meshgrid(np.linspace(-2, 2, 30), np.linspace(-2, 2, 30))
        floor = np.c_[x.ravel(), y.ravel(), np.full(x.size, -.85)]
        radius = config['ground_fit_radius_m']
        x, y = np.meshgrid(radius + np.linspace(.24, .64, 7), np.linspace(-.43, .37, 9))
        far_returns = np.c_[x.ravel(), y.ravel(), np.full(x.size, -.85)]
        initial_cloud = np.r_[floor, far_returns]
        identity = ('test', 0)

        def far_cells(snapshot):
            columns, rows = np.floor(
                (far_returns[:, :2] - snapshot.metadata['origin_xy']) / config['resolution']
            ).astype(int).T
            return rows, columns

        for i in range(config['ground_tracking']['min_observations']):
            initial = model.update(initial_cloud, np.eye(4), 1 + i * .1, identity)
        self.assertEqual(initial.metadata['ground_tracking']['status'], 'tracked')
        initial_cells = far_cells(initial)
        self.assertTrue(initial.layers['ground_support'][initial_cells].all())
        np.testing.assert_allclose(initial.layers['ground_z'][initial_cells], -.85, atol=1e-6)

        moved_pose = np.eye(4)
        moved_pose[0, 3] = 1.
        lower_returns = far_returns - np.array([0., 0., .25])
        moved_cloud = np.r_[floor, lower_returns] - moved_pose[:3, 3]
        initially_trusted = model.ground_trusted[initial_cells].copy()
        moved = model.update(moved_cloud, moved_pose, 1.6, identity)
        self.assertFalse(moved.layers['ground_conflict'].any())
        self.assertFalse(initially_trusted.any())

        # The move brings the original elevations into the fitting radius.
        near_cloud = initial_cloud - moved_pose[:3, 3]
        near = model.update(near_cloud, moved_pose, 1.8, identity)
        near_cells = far_cells(near)
        self.assertTrue(model.ground_trusted[near_cells].all())
        trusted_height = model.ground_z[near_cells].copy()
        trusted_stamp = model.ground_seen[near_cells].copy()
        np.testing.assert_array_equal(trusted_stamp, 1.8)

        # A contemporary far return matches the new gentle slope. Its height
        # differs from the old observation where that slope is extrapolated.
        sloped_cloud = initial_cloud.copy()
        sloped_cloud[:, 2] += .02 * sloped_cloud[:, 0]
        distant = model.update(sloped_cloud, np.eye(4), 2., identity)
        self.assertEqual(distant.metadata['ground_tracking']['status'], 'tracked')
        self.assertAlmostEqual(distant.metadata['ground_tracking']['plane_world'][0], .02, places=5)
        self.assertFalse(distant.layers['ground_conflict'].any())
        distant_cells = far_cells(distant)
        self.assertTrue(model.ground_trusted[distant_cells].all())
        np.testing.assert_array_equal(distant.layers['ground_z'][distant_cells], trusted_height)
        np.testing.assert_array_equal(model.ground_seen[distant_cells], trusted_stamp)

        # A lower return outside the fit can veto this scan without latching a drop.
        sloped_cloud[:, 2] = initial_cloud[:, 2] - .04 * initial_cloud[:, 0]
        weak_low = model.update(sloped_cloud, np.eye(4), 2.2, identity)
        self.assertTrue(weak_low.layers['ground_conflict'][distant_cells].all())
        self.assertFalse(weak_low.layers['ground_support'][distant_cells].any())
        self.assertFalse((weak_low.layers['occupancy'][distant_cells] == 0).any())
        self.assertFalse(model.ground_conflicts[distant_cells].any())
        np.testing.assert_array_equal(model.ground_seen[distant_cells], trusted_stamp)
        recovered = model.update(initial_cloud, np.eye(4), 2.4, identity)
        self.assertFalse(recovered.layers['ground_conflict'][distant_cells].any())
        np.testing.assert_array_equal(model.ground_seen[distant_cells], trusted_stamp)

    def test_same_cell_height_noise_and_point_order_keep_gentle_slope(self):
        config = load_config()
        config['compute']['backend'] = 'cpu'
        x, y = np.meshgrid(np.linspace(-2, 2, 37), np.linspace(-2, 2, 37))
        slope = .08
        floor = np.c_[x.ravel(), y.ravel(), -.85 + slope * x.ravel()]
        patch = floor[(floor[:, 0] > .4) & (floor[:, 0] < 1.5) & (np.abs(floor[:, 1]) < .7)]
        low_returns = patch - np.array([0., 0., .035])
        high_returns = patch + np.array([0., 0., .035])
        histories = []
        for cloud in (np.r_[floor, low_returns, high_returns], np.r_[floor, high_returns, low_returns]):
            model = LocalEnvironmentMap(config)
            self.addCleanup(model.close)
            for i in range(config['ground_tracking']['min_observations']):
                view = model.update(cloud, np.eye(4), 1 + i * .1, ('test', 0))
            self.assertEqual(view.metadata['ground_tracking']['status'], 'tracked')
            self.assertAlmostEqual(view.metadata['ground_tracking']['plane_world'][0], slope, delta=.02)
            self.assertFalse(view.layers['ground_conflict'].any())
            columns, rows = np.floor(
                (patch[:, :2] - view.metadata['origin_xy']) / config['resolution']
            ).astype(int).T
            self.assertTrue(view.layers['ground_support'][rows, columns].all())
            histories.append(model.ground_z.copy())
        np.testing.assert_allclose(histories[0], histories[1], atol=1e-6)
        np.testing.assert_allclose(histories[0][rows, columns], patch[:, 2], atol=.01)

    def test_local_drop_withdraws_only_affected_support_and_needs_observed_recovery(self):
        from unittest.mock import patch
        config=load_config();config['compute']['backend']='cpu'
        model=LocalEnvironmentMap(config);self.addCleanup(model.close)
        x,y=np.meshgrid(np.linspace(-3,3,40),np.linspace(-3,3,40))
        floor=np.c_[x.ravel(),y.ravel(),np.full(x.size,-.85)]
        for i in range(5):model.update(floor,np.eye(4),1+i*.1,('test',0),scan_duration=.1)
        selected=(floor[:,0]>1.5)&(abs(floor[:,1])<1)
        lower=floor[selected].copy();lower[:,2]-=.25
        def hypothesis(points,sensor,config):
            model.ground_tracker.observed_ground=points
            model.ground_tracker.history_suspended=True
            return None,dict(status='unavailable',history_suspended=True,reference_height_m=.85)
        before=model.ground_seen.copy()
        with patch.object(model.ground_tracker,'fit',side_effect=hypothesis):
            view=model.update(lower,np.eye(4),1.6,('test',0),scan_duration=.1)
        blocked=view.layers['ground_conflict']
        self.assertTrue(blocked.any());self.assertFalse(blocked.all())
        self.assertTrue(view.layers['ground_support'].any())
        self.assertFalse(view.layers['ground_support'][blocked].any())
        self.assertEqual(view.metadata['ground_tracking']['history_suspension_scope'],'local')
        np.testing.assert_equal(model.ground_seen,before)
        # A completely missing scan cannot restore the drop, or refresh history.
        missing=model.update(np.empty((0,3)),np.eye(4),1.8,('test',0),scan_duration=.1)
        np.testing.assert_equal(missing.layers['ground_conflict'],blocked)
        np.testing.assert_equal(model.ground_seen,before)
        restored=model.update(floor,np.eye(4),2.,('test',0),scan_duration=.1)
        self.assertFalse(restored.layers['ground_conflict'].any())
        # Localization lifecycle changes reset the spatial mask as well.
        model.update(np.empty((0,3)),np.eye(4),2.2,('new',0),scan_duration=.1)
        self.assertFalse(model.ground_conflicts.any())

    def test_isolated_low_scan_does_not_latch_but_repeated_drop_survives_occlusion(self):
        config=load_config();config['compute']['backend']='cpu'
        x,y=np.meshgrid(np.linspace(-3,3,40),np.linspace(-3,3,40))
        floor=np.c_[x.ravel(),y.ravel(),np.full(x.size,-.85)]
        drop=floor.copy();drop[drop[:,0]>1.5,2]-=.25
        for votes in (1,3):
            with self.subTest(votes=votes):
                model=LocalEnvironmentMap(config);self.addCleanup(model.close)
                for i in range(5):model.update(floor,np.eye(4),1+i*.1,('test',0))
                for i in range(votes):view=model.update(drop,np.eye(4),1.5+i*.1,('test',0))
                self.assertTrue(view.layers['ground_conflict'].any())
                self.assertEqual(bool(view.metadata['ground_tracking']['ground_conflict_seeds']),votes==3)
                missing=model.update(np.empty((0,3)),np.eye(4),2.2,('test',0))
                self.assertEqual(bool(missing.layers['ground_conflict'].any()),votes==3)
                if votes==3:
                    confirmed=model.ground_conflicts
                    self.assertTrue((missing.layers['occupancy'][confirmed]==100).all())
                    self.assertTrue((missing.layers['last_observed'][confirmed]<=1.7+1e-6).all())
                recovered=model.update(floor,np.eye(4),2.3,('test',0))
                self.assertFalse(model.ground_conflicts.any())
                self.assertFalse(recovered.layers['ground_conflict'].any())

    def test_repeated_unverified_low_samples_never_latch_or_expand(self):
        from unittest.mock import patch
        config=load_config();config['compute']['backend']='cpu'
        model=LocalEnvironmentMap(config);self.addCleanup(model.close)
        x,y=np.meshgrid(np.linspace(-2,2,41),np.linspace(-2,2,41))
        floor=np.c_[x.ravel(),y.ravel(),np.full(x.size,-.85)]
        for i in range(5):model.update(floor,np.eye(4),1+i*.1,('test',0))
        lower=np.array([[1.05,.05,-1.1]])

        def rejected_fit(points,sensor,config):
            model.ground_tracker.observed_ground=None
            model.ground_tracker.floor_samples=points
            return None,dict(status='unavailable',history_suspended=False)

        with patch.object(model.ground_tracker,'fit',side_effect=rejected_fit):
            for i in range(5):
                view=model.update(lower,np.eye(4),1.5+i*.1,('test',0))
                self.assertEqual(np.count_nonzero(view.layers['ground_conflict']),1)
                self.assertFalse(model.ground_drop_count.any())
                self.assertFalse(model.ground_conflicts.any())
        # The very next scan lacks new low evidence. It must not inherit the veto.
        clear=model.update(np.empty((0,3)),np.eye(4),2.,('test',0))
        self.assertFalse(clear.layers['ground_conflict'].any())

    def test_unlocated_lower_hypothesis_retains_global_suspension_during_missing_scans(self):
        from unittest.mock import patch
        config=load_config();config['compute']['backend']='cpu'
        model=LocalEnvironmentMap(config);self.addCleanup(model.close)
        x,y=np.meshgrid(np.linspace(-1,1,25),np.linspace(-1,1,25))
        floor=np.c_[x.ravel(),y.ravel(),np.full(x.size,-.85)]
        for i in range(5):model.update(floor,np.eye(4),1+i*.1,('test',0),scan_duration=.1)
        far=floor.copy();far[:,0]+=4;far[:,2]-=.25
        def hypothesis(points,sensor,config):
            model.ground_tracker.observed_ground=points
            model.ground_tracker.history_suspended=True
            return None,dict(status='unavailable',history_suspended=True,reference_height_m=.85)
        with patch.object(model.ground_tracker,'fit',side_effect=hypothesis):
            view=model.update(far,np.eye(4),1.6,('test',0),scan_duration=.1)
        self.assertTrue(view.layers['ground_conflict'].all())
        missing=model.update(np.empty((0,3)),np.eye(4),1.8,('test',0),scan_duration=.1)
        self.assertTrue(missing.layers['ground_conflict'].all())
        self.assertFalse(missing.layers['ground_support'].any())

    def test_real_local_drop_survives_missing_scans_and_confirmed_reference_change(self):
        config=load_config();config['compute']['backend']='cpu'
        model=LocalEnvironmentMap(config);self.addCleanup(model.close)
        x,y=np.meshgrid(np.linspace(-3,3,40),np.linspace(-3,3,40))
        floor=np.c_[x.ravel(),y.ravel(),np.full(x.size,-.85)]
        for i in range(5):model.update(floor,np.eye(4),1+i*.1,('test',0),scan_duration=.1)
        changed=floor.copy();changed[changed[:,0]>1.5,2]-=.25
        view=model.update(changed,np.eye(4),1.6,('test',0),scan_duration=.1)
        self.assertTrue(view.layers['ground_conflict'].any())
        self.assertTrue(view.layers['ground_support'].any())
        column, row = np.floor(
            (np.array([2.35, .05]) - view.metadata['origin_xy']) / config['resolution']
        ).astype(int)
        cell = row, column
        self.assertTrue(view.layers['ground_conflict'][cell])
        self.assertFalse(view.layers['ground_support'][cell])
        self.assertEqual(view.layers['occupancy'][cell], -1)
        missing = model.update(np.empty((0, 3)), np.eye(4), 1.7, ('test', 0))
        self.assertTrue(missing.layers['ground_conflict'][cell])
        self.assertEqual(missing.layers['occupancy'][cell], -1)
        for i in range(6):
            view=model.update(floor-np.array([0,0,.25]),np.eye(4),1.8+i*.2,('test',0),scan_duration=.1)
            self.assertTrue(view.layers['ground_conflict'][cell])
            self.assertFalse(view.layers['ground_support'][cell])
            self.assertNotEqual(view.layers['occupancy'][cell], 0)
        self.assertAlmostEqual(model.ground_tracker.reference,1.10,places=2)
        self.assertTrue(view.layers['ground_conflict'].any())
        self.assertFalse((view.layers['ground_conflict']&(view.layers['occupancy']==0)).any())
        # The sensor is .25 m higher, allowing the previous world height to
        # be observed again at the currently tracked sensor-relative height.
        raised_pose = np.eye(4)
        raised_pose[2, 3] = .25
        recovery = model.update(floor - raised_pose[:3, 3], raised_pose, 3., ('test', 0))
        self.assertFalse(recovery.layers['ground_conflict'][cell])
        self.assertTrue(recovery.layers['ground_support'][cell])
        self.assertAlmostEqual(recovery.layers['ground_z'][cell], -.85, places=5)

    def test_interrupted_lower_ground_confirmation_needs_observed_recovery(self):
        config=load_config();tracker=GroundTracker(config['ground_tracking'])
        x,y=np.meshgrid(np.linspace(-3,3,25),np.linspace(-3,3,25))
        floor=np.c_[x.ravel(),y.ravel(),np.full(x.size,-.85)]
        for _ in range(5):tracker.fit(floor,np.zeros(3),config)
        lower=floor.copy();lower[:,2]-=.25
        plane,status=tracker.fit(lower,np.zeros(3),config)
        self.assertIsNone(plane);self.assertTrue(status['history_suspended'])
        self.assertFalse(status['clear_ground_history'])
        plane,status=tracker.fit(np.empty((0,3)),np.zeros(3),config)
        self.assertEqual(len(tracker.pending),0)
        self.assertTrue(status['history_suspended'])
        self.assertAlmostEqual(tracker.reference,.85)
        # Missing observations are not evidence that the old floor is valid again.
        plane,status=tracker.fit(floor,np.zeros(3),config)
        self.assertIsNotNone(plane);self.assertFalse(status['history_suspended'])
        self.assertFalse(status['clear_ground_history']);self.assertFalse(status['reference_changed'])

    def test_floor_bootstrap_ignores_larger_table_then_tracks_partial_floor(self):
        config=load_config();tracker=GroundTracker(config['ground_tracking'])
        rng=np.random.default_rng(3)
        floor=np.c_[rng.uniform(-4,4,(900,2)),rng.normal(-.84,.003,900)]
        table=np.c_[rng.uniform(-3,3,(3000,2)),rng.normal(-.30,.003,3000)]
        for i in range(5):plane,status=tracker.fit(np.r_[floor,table],np.zeros(3),config)
        self.assertIsNotNone(plane);self.assertAlmostEqual(tracker.reference,.84,places=2)
        self.assertEqual(status['status'],'tracked')
        plane,status=tracker.fit(table,np.zeros(3),config)
        self.assertIsNone(plane);self.assertTrue(status['no_missing_cells_filled'])
        self.assertAlmostEqual(tracker.reference,.84,places=2)
        plane,status=tracker.fit(floor[:100],np.zeros(3),config)
        self.assertIsNotNone(plane)
        tilted=floor.copy();tilted[:,2]+=.15*tilted[:,0]
        plane,status=tracker.fit(tilted,np.zeros(3),config)
        self.assertIsNotNone(plane);self.assertAlmostEqual(float(plane[0]),.15,places=2)

    def test_initialization_requires_support_and_does_not_publish_warming_plane(self):
        config=load_config();tracker=GroundTracker(config['ground_tracking'])
        x,y=np.meshgrid(np.linspace(-3,3,20),np.linspace(-3,3,20));points=np.c_[x.ravel(),y.ravel(),np.full(x.size,-.85)]
        for _ in range(4):
            plane,status=tracker.fit(points,np.zeros(3),config);self.assertIsNone(plane)
        self.assertEqual(status['status'],'warming')
        tracker.fit(np.empty((0,3)),np.zeros(3),config)
        self.assertEqual(len(tracker.heights),0)
        self.assertIsNone(tracker.reference)

class RegisteredEvidenceTests(unittest.TestCase):
    def test_registered_pose_requires_same_observation_and_valid_map_pose(self):
        row=dict(stamp_s=1.,stamp_ns=10**9,session_id='local',generation=0,frame_id='odom',
                 child_frame_id='lidar',health=0,position=[1,0,0],quaternion_xyzw=[0,0,0,1])
        target=dict(row,has_map_pose=True,map_position=[10,3,0],map_quaternion_xyzw=[0,0,0,1])
        timeline=PoseTimeline([row],load_config()['poses'],registered_rows=[target])
        result=timeline.at(1.,exact_ns=10**9)
        self.assertEqual(result['world_from_lidar'][0][3],10)
        self.assertEqual(result['local_from_lidar'][0][3],1)
        self.assertEqual(result['pose_source'],'same_observation_registered_map_pose')
        target['has_map_pose']=False;self.assertIsNone(timeline.at(1.,exact_ns=10**9))
        target['has_map_pose']=True;target['child_frame_id']='other'
        with self.assertRaises(ValueError):timeline.at(1.,exact_ns=10**9)
        with self.assertRaises(ValueError):PoseTimeline([row],load_config()['poses'],registered_rows=[target,target])

    def test_registered_scan_endpoints_and_moving_origins_receive_same_correction(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import Mock,patch
        from perception.environment.scans import ScanJournal
        from perception.environment.maps import static_geometry
        from perception.environment.fusion import fuse_scans
        config=load_config()
        row=dict(stamp_s=1.,stamp_ns=10**9,session_id='local',generation=0,frame_id='odom',
                 child_frame_id='lidar',health=0,position=[1,0,0],quaternion_xyzw=[0,0,0,1])
        target=dict(row,has_map_pose=True,map_position=[10,3,0],map_quaternion_xyzw=[0,0,2**-.5,2**-.5])
        timeline=PoseTimeline([row],config['poses'],registered_rows=[target])
        x,y=np.meshgrid(np.arange(8,12,.1),np.arange(1,5,.1));floor=np.c_[x.ravel(),y.ravel(),np.full(x.size,-1)]
        candidate=static_geometry(floor,[[10,3,0]],config,map_id='target',frame='map',stamp=1.)
        tree=Mock();tree.snapshot.return_value=np.empty((0,5),np.float32)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'scans.sqlite';writer=ScanJournal(path,config['scan_recording'],{})
            transform=np.eye(4);transform[0,3]=1.
            writer.append([[2,0,-1]],transform,10**9,dict(session_id='local',generation=0,frame_id='odom',
                rays_used=True,ray_origin_model='pose_interpolated_origins'),[[1.1,0,0]])
            writer.close()
            with patch('perception.environment.fusion.OccupancyTree',return_value=tree):
                result=fuse_scans(candidate,path,timeline,config,{},filter_mode='none')
        call=tree.update.call_args
        np.testing.assert_allclose(call.args[0],[[10,5,-1]],atol=1e-6)
        np.testing.assert_allclose(call.kwargs['ray_origins'],[[10,3.1,0]],atol=1e-6)
        self.assertEqual(result.metadata['ray_scans'],1)
