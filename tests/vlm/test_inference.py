"""Local and hosted inference, request transport and response schemas."""

import contextlib
import hashlib
import io
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import httpx
import jsonschema
from jsonschema import Draft202012Validator, ValidationError

from decision.agent.core.store import Budget
from decision.vlm import hosted_evaluation as hosted, server, vlm_api_common as common
from decision.vlm.t1 import __main__ as local
from decision.vlm.t1.online import GroupsDecision
from decision.vlm.t1.schema import groups_schema, validate_groups
from decision.vlm.vlm_api_common import save_json
from navigation.planning.inputs import load_config
from navigation.planning.people import PeopleModel, social_groups
from navigation.tasks import TaskPolicy

from tests.fixtures.decision import dspark_client, observation, two_person_window
from tests.fixtures.navigation import square_vehicle_geometry
from tests.fixtures.vlm import request_fixture


def sse(content):
    event=dict(model='qwen3.8-27b-fp8',choices=[dict(index=0,delta=dict(content=content),finish_reason='stop')],
               usage=dict(prompt_tokens=20,completion_tokens=10))
    return 'data: '+json.dumps(event)+'\n\ndata: [DONE]\n\n'


class TransportTests(unittest.TestCase):
    def test_messages_preserve_image_order_and_dynamic_schema(self):
        with tempfile.TemporaryDirectory() as folder:
            body=request_fixture(Path(folder)/'input')
        content=body['messages'][1]['content']
        self.assertEqual([content[2*i]['text'] for i in range(3)],['IMAGE_0','IMAGE_1','IMAGE_2'])
        self.assertFalse(body['chat_template_kwargs']['enable_thinking'])
        self.assertEqual(body['temperature'],0)
        self.assertEqual(body['response_format']['type'],'json_schema')

    def test_stream_preserves_invalid_json_without_repair(self):
        response=httpx.Response(200,text=sse('{bad JSON'))
        result=common.read_stream(response,time.perf_counter(),{})
        self.assertEqual(result['raw_content'],'{bad JSON')
        with self.assertRaises(ValueError):
            common.read_stream(httpx.Response(200,text='data: {}\n'),time.perf_counter(),{})

    def test_unsafe_urls_and_ambiguous_model_selection_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'config.json'
            for url in ['http://user:password@localhost/v1','http://localhost/v1?token=x','http://public.example/v1']:
                path.write_text(json.dumps(dict(base_url=url,model='m')))
                with self.assertRaises(ValueError):server.load_config(path)
        with self.assertRaises(ValueError):server.choose_model({'data':[{'id':'other'}]},'expected')


class HostedTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.config=self.root/'private.json'
        save_json(self.config,dict(base_url='https://provider.invalid/v1',api_key='test-private-key'))
        self.budget=Budget(self.root/'budget.sqlite');self.addCleanup(self.budget.close)
        self.env=patch.dict(os.environ,{'SOCIAL_NAV_AGENT_API_KEY':''});self.env.start();self.addCleanup(self.env.stop)

    def fixture(self):
        images=[]
        for n in range(3):
            path=self.root/f'{n}.png';path.write_bytes(b'original-png-pixels'+bytes([n]))
            images.append(dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        item=dict(fields=dict(v=[0,1]),images=images,response_schema=groups_schema([0,1]),
                  stamp_ns=10_000_000_000,source='bag',window=dict(mapping={'track':1},frames=['now'],trajectories={}))
        path=self.root/'input.json';save_json(path,item)
        case=dict(id='case',input=dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()),images=images)
        batch=dict(name='test',task='groups',max_tokens=256,prompt=dict(text='frozen prompt',sha256=hashlib.sha256(b'frozen prompt').hexdigest()),cases=[case])
        return batch,case

    def test_response_is_preserved_even_when_semantically_invalid(self):
        batch,case=self.fixture();item,body=hosted.prepare_case(batch,case)
        raw='{"walking":[[0,0]]}'
        def handler(request):
            self.assertEqual(json.loads(request.content),body)
            self.assertEqual(request.headers['Authorization'],'Bearer test-private-key')
            event=dict(model=hosted.Model.model,choices=[dict(index=0,delta=dict(content=raw),finish_reason='stop')],
                       usage=dict(prompt_tokens=3000,completion_tokens=12))
            return httpx.Response(200,text='data: '+json.dumps(event)+'\n\ndata: [DONE]\n\n')
        client=hosted.HostedClient(self.config,self.budget,transport=httpx.MockTransport(handler));row={}
        value=client.request(body,row)
        with self.assertRaises(Exception):hosted.validate_response(value,item)
        self.assertEqual(row['raw_content'],raw);self.assertFalse(row['valid'])
        self.assertEqual(self.budget.summary()['calls'],1)
        self.assertLess(self.budget.summary()['accounted_rmb'],.01)
        self.assertGreaterEqual(row['timing']['full_return_s'],row['timing']['first_output_text_s'])

    def test_http_failure_is_not_retried_and_keeps_reservation(self):
        batch,case=self.fixture();_,body=hosted.prepare_case(batch,case);calls=[]
        def handler(request):
            calls.append(request)
            return httpx.Response(400,text='test-private-key https://provider.invalid/v1/chat/completions')
        client=hosted.HostedClient(self.config,self.budget,transport=httpx.MockTransport(handler));row={}
        self.assertIsNone(client.request(body,row));self.assertEqual(len(calls),1)
        self.assertNotIn('test-private-key',str(row));self.assertNotIn('provider.invalid',str(row))
        self.assertGreater(self.budget.summary()['accounted_rmb'],.1)


class LocalInferenceTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.inputs=self.root/'inputs'
        self.body=request_fixture(self.inputs)
        self.request=self.inputs/'request.json';self.request.write_text(json.dumps(self.body))
        self.model=self.root/'model';self.model.mkdir();(self.model/'config.json').write_text('{}')
        self.out=self.root/'result'

    def args(self,*extra):
        return local.arguments(['--request',str(self.request),'--task','groups','--out',str(self.out),
            '--model-path',str(self.model),'--config',str(self.root/'private.json'),*extra])

    def engine(self,raw='{"walking":[[0,1]]}',complete=True):
        return Mock(metadata={'synthetic':True},generate=Mock(return_value=dict(raw_content=raw,
                    finish_reason='stop',grammar_terminated=complete)))

    def test_dry_run_does_not_read_private_config_or_construct_engine(self):
        args=self.args('--dry-run');args.config.write_text('DO_NOT_READ')
        factory=Mock(side_effect=AssertionError('GPU must remain unloaded'))
        with contextlib.redirect_stdout(io.StringIO()):self.assertEqual(local.run(args,factory),0)
        factory.assert_not_called();self.assertFalse(self.out.exists())

    def test_invalid_identity_or_incomplete_grammar_is_saved_without_retry(self):
        for raw,complete in [('{"walking":[[0,9]]}',True),('{"walking":[[0,1]]}',False)]:
            with self.subTest(raw=raw,complete=complete):
                engine=self.engine(raw,complete);args=self.args('--fallback-reason','remote_unavailable')
                args.out=self.root/('bad_'+str(complete))
                self.assertEqual(local.run(args,Mock(return_value=engine)),1)
                engine.generate.assert_called_once()
                result=json.loads((args.out/'response.json').read_text())
                self.assertEqual(result['raw_content'],raw);self.assertFalse(result['valid'])


class OnlineVlmTests(unittest.TestCase):
    def setUp(self):
        self.planning=load_config()
        self.geometry=square_vehicle_geometry()

    def test_social_window_bound_to_current_identities_and_expires(self):
        scene,window,images=two_person_window()
        policy=TaskPolicy('mission','social',self.planning,self.geometry)
        online=GroupsDecision(policy)
        prepared=online.social(scene,window,images,now=11.1)
        factory,calls=dspark_client('{"walking":[[0,1]]}')
        answer=online.infer(prepared,client_factory=factory)
        self.assertEqual(answer['status'],'complete')
        result=online.accept(prepared,answer,scene=scene,now=11.1)
        self.assertEqual(result['operation'],'social_context')
        self.assertEqual(result['social']['groups'],[[['tracker_session',7,'a'],['tracker_session',7,'b']]])
        groups,status=social_groups(dict(social=result['social']),scene,PeopleModel(scene,self.planning['people']))
        self.assertEqual(status['status'],'valid');self.assertEqual(len(groups),1)
        _,_,_,later=observation(13.2)
        groups,status=social_groups(dict(social=result['social']),later,PeopleModel(later,self.planning['people']))
        self.assertEqual(groups,[]);self.assertEqual(status['status'],'expired')
        self.assertEqual(sum(call.method=='POST' for call in calls),1)
        with self.assertRaises(ValueError):online.accept(prepared,answer,scene=scene,now=11.1)

    def test_social_rejects_changed_images_and_unready_service(self):
        scene,window,images=two_person_window()
        online=GroupsDecision(TaskPolicy('mission','social',self.planning,self.geometry))
        with self.assertRaisesRegex(ValueError,'image differs'):
            online.social(scene,window,(images[0],images[1],images[2]+b'x'),now=11.1)
        prepared=online.social(scene,window,images,now=11.1)
        factory,calls=dspark_client('{}',ready=False)
        answer=online.infer(prepared,client_factory=factory)
        self.assertEqual(answer['reason'],'remote_dspark_unavailable')
        self.assertFalse(any(call.method=='POST' for call in calls))
        with self.assertRaisesRegex(ValueError,'already attempted'):
            online.infer(prepared,client_factory=factory)
        with self.assertRaises(ValueError):online.accept(prepared,answer,scene=scene,now=11.1)
        self.assertEqual(online.discard(prepared,answer)['reason'],'remote_dspark_unavailable')
        self.assertIsNone(online.gate.pending)
        online.cancel()

    def test_social_invalid_json_is_retained_and_never_applied(self):
        scene,window,images=two_person_window()
        for raw in ('{"walking":[[0,0]]}', '{"walking":[[97,98]],"walking":[[0,1]]}'):
            with self.subTest(raw=raw):
                online=GroupsDecision(TaskPolicy('mission','social',self.planning,self.geometry))
                prepared=online.social(scene,window,images,now=11.1)
                factory,_=dspark_client(raw)
                answer=online.infer(prepared,client_factory=factory)
                with self.assertRaises((ValueError,jsonschema.ValidationError)):
                    online.accept(prepared,answer,scene=scene,now=11.1)
                self.assertEqual(online.gate.last_response['raw_response'],raw)
                self.assertIsNone(online.policy.groups)

    def test_interrupted_or_invalid_completion_never_applies(self):
        for options in (dict(complete=False),dict(model='wrong'),dict(finish='length'),dict(reasoning=True)):
            with self.subTest(options=options):
                scene,window,images=two_person_window()
                online=GroupsDecision(TaskPolicy('mission','social',self.planning,self.geometry))
                prepared=online.social(scene,window,images,now=11.1)
                factory,calls=dspark_client('{}',**options)
                answer=online.infer(prepared,client_factory=factory)
                self.assertEqual(answer['status'],'unavailable')
                self.assertEqual(answer['raw_content'],'{}')
                self.assertEqual(sum(call.method=='POST' for call in calls),1)
                self.assertFalse(online.discard(prepared,answer)['accepted'])


class PromptSchemaTests(unittest.TestCase):
    def test_groups_are_dynamic_and_cross_group_overlap_is_rejected(self):
        schema=groups_schema([0,1,2,3]);Draft202012Validator.check_schema(schema)
        validate_groups({'walking':[[0,1]],'talking':[[2,3]]},[0,1,2,3],schema)
        for raw in [{'walking':[[0,1]],'talking':[[1,2]]},{'walking':[[0,9]]},
                    {'walking':[[False,1]]},{'g':[],'u':[]}]:
            with self.subTest(raw=raw),self.assertRaises((ValueError,ValidationError)):
                validate_groups(raw,[0,1,2,3],schema)
