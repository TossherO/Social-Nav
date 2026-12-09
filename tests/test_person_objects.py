"""Person delegation preserves background, current contact and missing-data fallback."""
import unittest
import numpy as np

from perception.environment.flat_map import FlatMapEnvironment
from perception.environment.layers import load_config
from perception.environment.person_objects import point_owners,observed_objects,static_edge_permission
from perception.environment.navigation import navigation_geometry
from perception.environment.scene import assemble_scene,people_observation
from navigation.planning.inputs import load_config as planning_config
from navigation.planning.people import PeopleModel
from tests.navigation_fixtures import mapped_scan, surveyed_asset
from tests.test_environment_navigation import prior_asset, scene
from tests import test_flat_map_environment as flat_fixtures
from tests.test_navigation_prediction import tracked_scene,track


def object_scene(tracks):
    initial=tracked_scene(tracks);data=people_observation(initial);raw=initial.geometry
    raw.metadata['person_objects']=dict(method='tracked_person_circles',stamp_s=10.,
        local_identity=['test',0,'odom'],people_source=data['input_fingerprint'],objects=[
            dict(identity=[data['session_id'],data['generation'],str(t['track_id'])],xy=t['box'][:2],radius_m=.42,points=3)
            for t in tracks])
    return assemble_scene(raw,clock_domain='synthetic',settings=load_config()['scene'],people=data)


class PersonObjectTests(unittest.TestCase):
    def test_sparse_vertical_body_and_disconnected_wall_without_cell_ground(self):
        cfg=load_config();box=np.array([[1.5,0,0,1.2,1.2,1.8,0,.99]])
        cloud=np.array([[1.45,-.05,-.5],[1.5,0,0],[1.55,.05,.3],
                        [1.95,-.05,-.5],[1.95,0,0],[1.95,.05,.3],[1.5,0,-1.]])
        for plane in (None,np.array([0,0,-1.])):
            actual=point_owners(cloud,box,cfg,np.zeros(3),plane)
            np.testing.assert_equal(actual,[0,0,0,-1,-1,-1,-1])

    def test_edge_growth_uses_core_seeds_once_and_respects_collision_height(self):
        cfg = load_config()
        box = np.array([[1.5, 1.5, .5, 1.2, 1.2, 1.8, 0., .99]])
        cloud = np.array([[1.87, 1.5, .4], [1.94, 1.5, .4], [1.99, 1.5, .4],
                          [2.07, 1.5, .4], [2.195, 1.5, .4], [2.07, 1.5, .04]])
        allowed = lambda p, z: np.ones(len(p), dtype=bool)
        actual = point_owners(cloud, box, cfg, np.zeros(3), [0., 0., 0.], edge_allowed=allowed)
        np.testing.assert_equal(actual, [0, 0, 0, 0, -1, -1])

    def test_static_edge_growth_requires_prior_free_ground_and_protects_nearby_wall(self):
        prior = prior_asset(np.zeros((60, 60), np.int8)).snapshot
        xy = np.array([[1.05, 1.05, 0.], [1.55, 1.05, 0.], [2.05, 1.05, 0.],
                       [2.55, 1.05, 0.], [3.05, 1.05, 0.]])
        layers = prior.layers
        layers['occupancy'][10, 14] = 100
        layers['occupancy'][10, 20] = -1
        layers['last_observed'][10, 25] = 11.
        layers['ground_z'][10, 30] = -.5
        actual = static_edge_permission(prior, np.eye(4), 10., xy, np.full(len(xy), -.85))
        np.testing.assert_array_equal(actual, [True, False, False, False, False])

    def test_mapper_expands_only_when_bound_to_time_valid_prior(self):
        config = dict(load_config(),window_m=4.)
        body = [[x,.05,-.35] for x in (-.13,-.06,-.01,.07)]
        for predicted, future, expected in ((False,False,4),(False,True,3),(True,False,3)):
            with self.subTest(predicted=predicted,future=future):
                def update_date(layers):
                    layers['last_observed'][20,20] = 11. if future else 1.
                engine = FlatMapEnvironment(flat_fixtures.flat_asset(edit=update_date),config)
                data = flat_fixtures.FlatEnvironmentTest.people(10.,-.5)
                data['detections'][0] = [-.5,.05,-.5,1.2,1.2,1.8,0.,.99]
                data['tracks'][0]['box'] = [-.5,.05,.5,1.2,1.2,1.8,0.,.99]
                if predicted:
                    data['tracks'][0].update(state='predicted',last_observed_stamp_s=9.9)
                raw = flat_fixtures.update(engine,10.,body,people=data)
                self.assertEqual(raw.metadata['dynamic_filter']['masked_points'],expected)
                if expected:
                    self.assertEqual(observed_objects(raw)[0]['points'],expected)
                    self.assertEqual(observed_objects(raw)[0].get('current_only',False),predicted)
                else:
                    self.assertFalse(observed_objects(raw))

    def test_recent_predictions_remain_in_current_collision_grid(self):
        current = object_scene([track(3, 2, (1, 0))])
        current.geometry.metadata['person_objects']['objects'][0]['current_only'] = True
        model = PeopleModel(current, planning_config()['people'])
        grid, _, report = model.navigation_grid(current)
        self.assertEqual(report['delegated_tracks'], 0)
        self.assertEqual(grid.layers['occupancy'][20, 30], 100)

    def test_ownership_never_changes_preexisting_unknown_or_ordinary_background(self):
        current=object_scene([track(3,2)])
        current.geometry.layers['occupancy'][20,30]=-1
        current.geometry.layers['occupancy'][20,31]=100
        data=people_observation(object_scene([track(3,2)]))
        current=assemble_scene(current.geometry,clock_domain='synthetic',settings=load_config()['scene'],people=data)
        grid,_,report=PeopleModel(current,planning_config()['people']).navigation_grid(current)
        self.assertEqual(grid.layers['occupancy'][20,30],-1)
        self.assertEqual(grid.layers['occupancy'][20,31],100)
        self.assertEqual(report['delegated_tracks'],1)

    def test_unknown_velocity_is_delegated_individually_and_radius_covers_returns(self):
        current=object_scene([track(3,2,None,'a'),track(4,2,(0,1,0),'b')])
        model=PeopleModel(current,planning_config()['people']);grid,_,report=model.navigation_grid(current)
        self.assertEqual(report['delegated_tracks'],2)
        self.assertFalse(report['fallback_circles'])
        np.testing.assert_equal(model.known,[False,True]);np.testing.assert_equal(model.radii,[.42,.42])
        self.assertEqual(grid.layers['occupancy'][20,30],0)
        self.assertEqual(navigation_geometry(current).layers['occupancy'][20,30],100)

    def test_missing_or_mismatched_people_retains_current_circles(self):
        current=object_scene([track(3,2)])
        missing=assemble_scene(current.geometry,clock_domain='synthetic',settings=load_config()['scene'])
        model=PeopleModel(missing,planning_config()['people']);grid,_,report=model.navigation_grid(missing)
        self.assertEqual(report['delegated_tracks'],0)
        self.assertEqual(grid.layers['occupancy'][20,30],100)
        data=people_observation(current);data['input_fingerprint']='different'
        changed=assemble_scene(current.geometry,clock_domain='synthetic',settings=load_config()['scene'],people=data)
        self.assertEqual(PeopleModel(changed,planning_config()['people']).navigation_grid(changed)[0].layers['occupancy'][20,30],100)

    def test_one_missing_track_does_not_block_delegation_of_another(self):
        current=object_scene([track(3,2,id='a'),track(4,2,id='b')]);data=people_observation(current)
        data['tracks']=data['tracks'][:1]
        partial=assemble_scene(current.geometry,clock_domain='synthetic',settings=load_config()['scene'],people=data)
        grid,_,report=PeopleModel(partial,planning_config()['people']).navigation_grid(partial)
        self.assertEqual(report['delegated_tracks'],1)
        self.assertEqual(grid.layers['occupancy'][20,30],0)
        self.assertEqual(grid.layers['occupancy'][20,40],100)

    def test_wrong_frame_or_future_object_geometry_is_rejected(self):
        for changes in (dict(stamp_s=11.),dict(local_identity=['other',0,'odom'])):
            current=object_scene([track()]);current.geometry.metadata['person_objects'].update(changes)
            with self.assertRaises(ValueError):observed_objects(current.geometry)

    def test_static_floor_supports_empty_scans_and_classifies_transformed_hits(self):
        asset = surveyed_asset()
        config = dict(load_config(),window_m=4.)
        transform = np.eye(4)
        transform[2,3] = -.25
        association = dict(map_from_local=transform.tolist())
        empty = mapped_scan(asset,config=config,association=association)
        self.assertEqual(empty.layers['occupancy'][20,20],-1)
        self.assertEqual(navigation_geometry(scene(empty),asset=asset,check_asset=True).layers['occupancy'][20,20],0)
        # The endpoint lies 20 cm above the selected surveyed floor in either frame.
        hit = mapped_scan(asset,config=config,association=association,points=[[2.05,2.05,-.4]])
        self.assertEqual(hit.layers['occupancy'][20,20],100)


if __name__=='__main__':unittest.main()
