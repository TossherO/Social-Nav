"""Target selection and identity checks in online follow requests."""

import copy
import hashlib
import json
import re
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch


from decision.agent.core.media import image_part
from decision.agent.core.session import AgentSession
from decision.agent.core.store import Budget
from decision.agent.tools.observations import Observation
from decision.agent.tools.places import Catalog
from decision.vlm.t2.online import FollowRequest, prepare, selected_reference
from decision.vlm.t2.target import candidates, reference, verify_candidates
from perception.environment.context import fingerprint

from tests.fixtures.agent import navigate, point_goal
from tests.fixtures.decision import dspark_client, observation, two_person_window
from tests.fixtures.sessions import AgentCase


class FollowTargetTests(AgentCase):
    def setUp(self):
        super().setUp()
        self.row, self.arrays, _, self.scene = observation(10.)
        self.detections = [dict(box=[20.,5.,35.,40.],score=.9,class_id=0),
                           dict(box=[3.,5.,15.,40.],score=.8,class_id=0)]
        self.association = dict(status='complete',tracks={'a/g7':dict(status='matched',
            rgb_box=[20.,5.,35.,40.],detection_index=0)})
        self.value = candidates(self.scene,self.arrays['rgb'],9.98,self.detections,self.association,
                                detector=dict(backend='test',model_sha256='fixture'))
        self.obs = Observation.from_scene(self.scene, rgb=dict(pixels=self.arrays['rgb'],stamp_s=9.98,frame_id='camera'),
                                          follow_candidates=self.value)
        self.nav.clock_domain = self.scene.record['clock_domain']
        self.nav.state.update(clock_domain=self.nav.clock_domain,session_id=self.scene.record['session_id'],
                              generation=self.scene.record['generation'],frame_id=self.scene.record['frame_id'])
        self.nav.observe = lambda:self.obs
        self.session = AgentSession('跟随穿红衣的人',self.catalog,self.nav,self.store)
        goal = dict(goal_id='follow',kind='skill',target_id='',stage_type='follow',description='跟随穿红衣的人')
        self.assertEqual(self.session.call('record_task',goals=[goal])['status'],'recorded')
        self.assertEqual(self.session.call('observe_scene')['status'],'available')

    def test_scene_bound_rgb_uses_sensor_nanoseconds(self):
        from perception.environment.layers import load_config
        from perception.environment.scene import assemble_scene
        rgb_ns = 1792725618772395134
        scan_ns = rgb_ns + 20_000_000
        row, arrays, _, scene = observation(scan_ns / 1_000_000_000, stamp_ns=scan_ns)
        rgb = dict(pixels=arrays['rgb'], stamp_s=rgb_ns/1e9, stamp_ns=rgb_ns, frame_id='camera',
                   reference=dict(source='sensor'))
        scene = assemble_scene(scene.geometry, clock_domain='synthetic', rgb=rgb, people=row,
                               settings=load_config()['scene'], stamp_ns=scan_ns)
        def from_stamp(stamp):
            return candidates(scene, arrays['rgb'], stamp/1_000_000_000, self.detections,
                              self.association, detector=dict(backend='test'), rgb_stamp_ns=stamp)
        self.assertEqual(from_stamp(rgb_ns)['rgb_stamp_ns'], rgb_ns)
        with self.assertRaisesRegex(ValueError, 'scene-bound image'):
            from_stamp(rgb_ns+1)

    def test_reference_binds_image_box_and_track_without_motion(self):
        record,image,crop=reference(self.obs,0,'穿红衣的人',task_id='task',revision=1,goal_id='follow')
        self.assertEqual(record['track']['identity'],['tracker_session',7,'a'])
        self.assertEqual(image,self.obs.image)
        self.assertEqual(hashlib.sha256(crop).hexdigest(),record['crop_sha256'])
        self.assertNotEqual(image_part(image,768,'JPEG',follow_candidates=self.value),
                            image_part(image,768,'JPEG'))
        modified=copy.deepcopy(self.value)
        modified['candidates'][0]['box'][0]+=1
        with self.assertRaises(ValueError):verify_candidates(modified,self.obs)

    def test_candidate_view_is_only_selected_for_follow_stage(self):
        from decision.agent.adapters.runtime import FollowAgentFrame
        from runtime.command import AgentState
        _, arrays, association, scene = observation(10.)
        pixels=arrays['rgb'].copy()
        association['image_input']['raw_rgb_sha256']=hashlib.sha256(pixels.tobytes()).hexdigest()
        association['image_input']['camera_frame']='camera'
        association.update(detector_identity='test',detections=[self.detections[0]])
        association['result']['tracks']['a/g7']['detection_index']=0
        frame=FollowAgentFrame(scene,pixels,association,None,None)
        state=AgentState()
        state.control=dict(clock_domain=scene.record['clock_domain'],stamp_s=10.)
        state.publish_observation({'kind':'ordinary'},b'ordinary')
        state.offer_follow_frame(frame,None)
        self.assertEqual(state.snapshot()['observation']['kind'],'ordinary')
        pending=state.snapshot(with_follow_candidates=True)
        self.assertIsNone(frame.encoded)
        self.assertEqual(pending['observation']['kind'],'ordinary')
        self.assertEqual(pending['follow_frame']['observation_id'],scene.record['observation_id'])
        full=state.snapshot(with_image=True,with_follow_candidates=True)
        self.assertEqual(full['observation']['observation_id'],pending['follow_frame']['observation_id'])
        self.assertEqual(full['observation']['scene_binding'],pending['follow_frame']['scene_binding'])
        self.assertEqual(state.snapshot(with_follow_candidates=True)['observation'],full['observation'])
        candidate=state.follow_candidate(full['observation']['observation_id'],full['observation']['follow_candidates']['binding'])
        self.assertEqual(candidate,(full['observation'],full['image_base64']))

    def test_agent_selects_reference_without_starting_motion(self):
        context=self.session.context()
        selected=self.session.call('select_follow_target',_context=context,goal_id='follow',
            observation_id=self.obs.record['observation_id'],candidate_id=0,target_description='穿红衣的人')
        self.assertEqual(selected['status'],'selected')
        self.assertIsNone(self.session.skill.record['handle'])
        record,image,crop=self.store.read_follow_reference(self.session.state['task_id'],1,'follow',selected['reference_id'])
        self.assertEqual(record['candidate_id'],0)
        self.assertEqual(hashlib.sha256(crop).hexdigest(),record['crop_sha256'])
        self.assertEqual(image,self.obs.image)
        self.assertEqual(self.session.call('start_local_task',goal_id='follow',task_type='follow',
            target_description='穿红衣的人')['reason'],'agent_confirmed_follow_reference_required')

    def test_altered_saved_reference_is_not_used_to_start_follow(self):
        selected=self.session.call('select_follow_target',_context=self.session.context(),goal_id='follow',
            observation_id=self.obs.record['observation_id'],candidate_id=0,target_description='穿红衣的人')
        with self.store.db:
            self.store.db.execute('UPDATE follow_reference_versions SET crop=? WHERE reference_id=?',
                                  (b'changed',selected['reference_id']))
        result=self.session.call('start_local_task',goal_id='follow',task_type='follow',
                                 reference_id=selected['reference_id'])
        self.assertEqual(result['status'],'unavailable')
        self.assertEqual(result['reason'],'Follow visual reference changed')
        self.assertIsNone(self.session.skill.record['handle'])

    def enable_saved_references(self):
        self.nav.save_follow_reference = Mock(return_value=True)
        self.nav.check_route = lambda place: dict(reference_found=True, proposal_allowed=True)
        self.nav.start_follow = Mock(side_effect=lambda intent, handle: dict(accepted=True, handle=handle))

    def pick(self, goal_id, candidate_id, description):
        return self.session.call('select_follow_target', _context=self.session.context(), goal_id=goal_id,
            observation_id=self.obs.record['observation_id'], candidate_id=candidate_id,
            target_description=description)

    def test_saved_people_survive_an_active_navigation_stage(self):
        self.enable_saved_references()
        self.session = AgentSession('去电梯口前记住红衣和蓝衣的人，到了再跟随红衣的人',
            Catalog(dict(self.catalog.value, frame_id=self.scene.record['frame_id'])), self.nav, self.store)
        follow = dict(goal_id='follow', kind='skill', target_id='', stage_type='follow', description='跟随之前的红衣人')
        self.assertEqual(self.session.call('record_task', goals=[point_goal('elevator'), follow])['status'], 'recorded')
        navigation = navigate(self.session, 'elevator')
        self.assertEqual(navigation['status'], 'accepted')
        self.session.tick()
        self.assertFalse(self.nav.want_follow_candidates)
        self.assertEqual(self.session.call('observe_scene', with_follow_candidates=True)['status'], 'available')
        self.assertTrue(self.nav.want_follow_candidates)
        old_context = self.session.context()
        first = self.pick('elevator', 0, '红衣')
        self.assertFalse(self.session.valid_context(old_context))
        self.assertFalse(self.nav.want_follow_candidates)
        self.assertEqual(self.session.call('observe_scene', with_follow_candidates=True)['status'], 'available')
        second = self.pick('elevator', 1, '蓝衣')
        for picked in (first, second):
            self.assertEqual(picked['status'], 'selected')
            self.assertTrue(picked['reusable'])
            self.assertTrue(picked['historical_only'])
        self.assertNotEqual(first['reference_id'], second['reference_id'])
        self.assertEqual(self.session.skill.record['handle'], navigation['handle'])
        self.nav.start_follow.assert_not_called()

        self.nav.arrive()
        self.session.tick()
        self.session.prompt()
        completed = self.session.call('complete_subtask', _context=self.session.context(),
                                      goal_id='elevator', evidence='到达电梯口并停稳')
        self.assertEqual(completed['status'], 'completed', completed)
        payload = self.session.prompt()
        self.assertIsNone(payload['follow_reference_image'])
        self.assertEqual([item['reference_id'] for item in payload['current_state']['saved_follow_references']],
                         [first['reference_id'], second['reference_id']])
        started = self.session.call('start_local_task', goal_id='follow', task_type='follow',
            reference_id=first['reference_id'])
        self.assertEqual(started['status'], 'accepted')
        intent, handle = self.nav.start_follow.call_args.args
        self.assertEqual(handle['goal_id'], 'follow')
        self.assertTrue(intent['use_saved_reference'])
        self.assertEqual(intent['reference'], self.nav.save_follow_reference.call_args_list[0].args[0])
        self.assertEqual(intent['target_description'], '红衣')
        self.assertIsNone(self.session.prompt()['follow_reference_image'])

    def test_delayed_start_drops_reference_missing_in_runtime(self):
        from decision.agent.tools.navigation import IntentRejected
        self.enable_saved_references()
        picked = self.pick('follow', 0, '红衣')
        self.nav.state['stamp_s'] += 10
        self.nav.start_follow.side_effect = IntentRejected('follow_agent_saved_reference_unavailable')
        result = self.session.call('start_local_task', goal_id='follow', task_type='follow',
                                   reference_id=picked['reference_id'])
        self.assertTrue(self.nav.start_follow.call_args.args[0]['use_saved_reference'])
        self.assertEqual(result['status'], 'refused')
        self.assertIn('重新保存', result['guidance'])
        self.assertEqual(self.session.prompt()['current_state']['saved_follow_references'], [])
        self.assertIsNone(self.session.follow_reference)

    def test_delayed_same_stage_start_uses_original_reference(self):
        self.enable_saved_references()
        picked = self.pick('follow', 0, '红衣')
        self.session.observation = None
        self.nav.state['stamp_s'] += 10
        result = self.session.call('start_local_task', goal_id='follow', task_type='follow',
                                   reference_id=picked['reference_id'])
        self.assertEqual(result['status'], 'accepted')
        sent = self.nav.start_follow.call_args.args[0]
        self.assertTrue(sent['use_saved_reference'])
        self.assertEqual(sent['reference'], self.nav.save_follow_reference.call_args.args[0])

    def test_replacing_instruction_invalidates_saved_people(self):
        self.enable_saved_references()
        picked = self.pick('follow', 0, '红衣')
        self.session.event('replace', '跟随另一位行人')
        goal = dict(goal_id='follow', kind='skill', target_id='', stage_type='follow', description='跟随另一位行人')
        self.assertEqual(self.session.call('record_task', goals=[goal])['status'], 'recorded')
        self.assertEqual(self.session.state['revision'], 2)
        result = self.session.call('start_local_task', goal_id='follow', task_type='follow',
                                   reference_id=picked['reference_id'])
        self.assertEqual(result['reason'], 'agent_confirmed_follow_reference_required')
        self.nav.start_follow.assert_not_called()

    def test_invalid_association_and_future_image_are_rejected(self):
        wrong=copy.deepcopy(self.association)
        wrong['tracks']['a/g7']['rgb_box']=[1.,1.,3.,3.]
        with self.assertRaises(ValueError):
            candidates(self.scene,self.arrays['rgb'],9.98,self.detections,wrong,detector={})
        with self.assertRaises(ValueError):
            candidates(self.scene,self.arrays['rgb'],10.01,self.detections,self.association,detector={})
        metadata,_,_=reference(self.obs,1,'目标',task_id='x',revision=1,goal_id='g')
        self.assertIsNone(metadata['track'])

    def test_missing_identity_or_measurement_time_keeps_only_visual_candidates(self):
        from perception.environment.scene import assemble_scene
        from perception.environment.layers import load_config
        for field in ('lifecycle_generation', 'last_observed_stamp_s'):
            with self.subTest(field=field):
                row=copy.deepcopy(self.row)
                del row['tracks'][0][field]
                scene=assemble_scene(self.scene.geometry,clock_domain='synthetic',people=row,settings=load_config()['scene'])
                result=candidates(scene,self.arrays['rgb'],9.98,self.detections,self.association,detector={})
                if field == 'lifecycle_generation':
                    self.assertEqual(result['association_status'],'track_identity_unavailable')
                self.assertIsNone(result['candidates'][0]['track'])

    def test_agent_model_input_receives_numbered_image_and_candidate_binding(self):
        from decision.agent.core.model import Model
        root = self.root
        config=root/'agent.json'
        config.write_text('{"base_url":"https://example.invalid/v1","api_key":"fixture"}')
        with closing(Budget(root/'budget.sqlite')) as budget:
            model=Model(config,budget,self.store)
            with patch.object(model,'request',return_value='fixture') as request:
                payload=self.session.prompt()
                self.assertEqual(model.decide(payload,observation=self.session.observation),'fixture')
        content=request.call_args.args[1][-1]['content']
        self.assertTrue(any('黄色数字' in part.get('text','') for part in content))
        self.assertTrue(any(part.get('type')=='image_url' for part in content))
        visible=self.session.observation.prompt()['follow_candidates']
        self.assertEqual(visible['binding'],self.value['binding'])
        self.assertNotIn('detector',visible)


class FollowOnlineTests(unittest.TestCase):
    def setUp(self):
        _,self.window,self.images=two_person_window()
        self.search=dict(clock_domain=self.window['clock_domain'],source_stamp_s=self.window['stamp_s'],
            candidates=[dict(id=0,kind='wait',pose=None)])
        self.search['binding']=fingerprint(self.search)

    def test_frozen_mapping_and_structured_response(self):
        prepared=prepare(self.window,self.images,'red jacket',self.search)
        self.assertEqual(prepared['choices']['P0']['kind'],'person')
        self.assertEqual(prepared['choices']['A']['candidate']['kind'],'wait')
        factory,calls=dspark_client('{"target":null,"observation":"A"}')
        result=FollowRequest(prepared).infer(client_factory=factory)
        self.assertEqual(result['choice']['candidate']['kind'],'wait')
        body=json.loads(next(c.content for c in calls if c.method=='POST'))
        self.assertTrue(re.fullmatch(body['regex'],'{"target":"P0","observation":null}'))
        self.assertTrue(re.fullmatch(body['regex'],'{"target":null,"observation":"A"}'))
        self.assertFalse(re.fullmatch(body['regex'],'{"target":"P0","observation":"A"}'))
        self.assertEqual(body['max_tokens'],24)
        factory,_=dspark_client('C')
        result=FollowRequest(prepared).infer(client_factory=factory)
        self.assertEqual(result['reason'],'invalid_t2_response')
        self.assertEqual(result['raw_content'],'C')

    def test_follow_backend_is_explicit_and_never_falls_back(self):
        from decision.vlm.t2.hosted import follow_backend
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/'backend.json'
            self.assertEqual(follow_backend(path=path),'dspark')
            path.write_text('{"backend":"hosted"}')
            self.assertEqual(follow_backend(path=path),'hosted')
            self.assertEqual(follow_backend('dspark',path=path),'dspark')
            path.write_text('{"backend":"unknown"}')
            with self.assertRaises(ValueError):follow_backend(path=path)

    def test_reid_settings_require_local_weights_and_same_source_association(self):
        from decision.vlm.t2.hosted import follow_settings
        with tempfile.TemporaryDirectory(prefix='model directory ') as directory:
            root=Path(directory)
            config=root/'backend.json'
            model=root/'weights.onnx';model.touch()
            other=root/'override.engine';other.touch()
            unsupported=root/'weights.pth';unsupported.touch()
            config.write_text(json.dumps(dict(backend='reid',reid_weights=str(model))))
            self.assertEqual(follow_settings(path=config),('reid',str(model)))
            with self.assertRaisesRegex(ValueError,r'\.engine\.json metadata file'):
                follow_settings('reid',weights=str(other),path=config)
            other.with_suffix('.engine.json').write_text('{}')
            self.assertEqual(follow_settings('reid',weights=str(other),path=config),('reid',str(other)))
            self.assertEqual(follow_settings('dspark',path=config),('dspark',None))
            config.write_text(json.dumps(dict(backend='reid',reid_weights=str(other))))
            self.assertEqual(follow_settings(path=config),('reid',str(other)))
            with self.assertRaisesRegex(ValueError,r'\.onnx.*\.engine'):
                follow_settings('reid',weights=str(unsupported),path=config)
            with self.assertRaisesRegex(ValueError,'conflicts with --t2-raw-rgb'):
                follow_settings(raw_rgb=True,path=config)
            with self.assertRaisesRegex(ValueError,'requires --t2-reid-weights'):
                follow_settings('reid',path=root/'missing.json')

    def test_truncated_or_invalid_structured_completion_is_not_accepted(self):
        prepared=prepare(self.window,self.images,'red jacket',self.search)
        for raw,finish in [('{"target":"P0","observation":null}','length'),
                           ('{"target":"P9","observation":null}','stop'),
                           ('{"target":"P0","observation":"A"}','stop'),
                           ('{"target":null,"observation":null}','stop'),
                           ('{"target":"A","observation":null}','stop'),
                           ('{"target":null,"observation":"P0"}','stop'),
                           ('{"target":"P0","target":"P1","observation":null}','stop'),
                           ('{"target":"P0","observation":null,"other":1}','stop')]:
            with self.subTest(raw=raw,finish=finish):
                factory,_=dspark_client(raw,finish=finish,tokens=5)
                self.assertEqual(FollowRequest(prepared).infer(client_factory=factory)['status'],'unavailable')

    def test_changed_inputs_and_source_are_rejected(self):
        with self.assertRaises(ValueError):
            prepare(self.window,(self.images[0]+b'x',*self.images[1:]),'red jacket',self.search)
        changed=copy.deepcopy(self.search);changed['source_stamp_s']-=1
        changed['binding']=fingerprint({k:v for k,v in changed.items() if k!='binding'})
        with self.assertRaises(ValueError):
            prepare(self.window,self.images,'red jacket',changed)
        prepared=prepare(self.window,self.images,'red jacket',self.search)
        prepared['choices']['P0']['identity']=['wrong']
        with self.assertRaises(ValueError):FollowRequest(prepared).infer()

    def test_online_visual_assessments_have_no_motion_targets(self):
        from decision.vlm.t2.online import observation_options
        scene=SimpleNamespace(record=self.window['scene'])
        prepared=prepare(self.window,self.images,'red jacket',observation_options(scene,None))
        choices=prepared['choices']
        self.assertEqual([choices[label]['candidate']['kind'] for label in ('A','B','C')],
                         ['wait','visual_only','lost'])
        self.assertTrue(all(choices[label]['candidate']['pose'] is None for label in ('A','B','C')))

    def test_single_request_and_source_bound_reference(self):
        prepared=prepare(self.window,self.images,'red jacket',self.search)
        request=FollowRequest(prepared)
        factory,_=dspark_client('{"target":"P0","observation":null}')
        result=request.infer(client_factory=factory)
        ref=selected_reference(prepared,result,self.window,task_id='mission',revision=1,goal_id='g')
        self.assertEqual(ref['track']['identity'],prepared['choices']['P0']['identity'])
        self.assertEqual(request.accept(result),prepared['choices']['P0'])
        with self.assertRaises(ValueError):request.accept(result)
        with self.assertRaises(ValueError):request.infer(client_factory=factory)
