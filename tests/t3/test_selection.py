"""Offline checks for T3 scene binding, pose conversion and hosted transport."""

import base64
import io
import json
import math
import os
import tempfile
import time
import unittest
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import jsonschema
import numpy as np
from PIL import Image, JpegImagePlugin

from decision.agent.core.model_settings import GPT_MODEL
from decision.agent.core.store import Budget
from decision.agent.tools.observations import Observation
from decision.vlm.t3.direct import _body, _decode, prepare_direct, request_direct
from navigation.planning.footprint import VehicleGeometry
from perception.environment.layers import load_config
from perception.environment.scene import assemble_scene

from tests.fixtures.responses import completed, wire
from tests.fixtures.scenes import snapshot


def reply(raw, *, decision_model=GPT_MODEL):
    return completed(dict(type='message', role='assistant', status='completed',
                          content=[dict(type='output_text', text=raw)]), model=decision_model)


class DirectT3Tests(unittest.TestCase):
    def setUp(self):
        self.vehicle = VehicleGeometry([[-.25,-.3],[.35,-.3],[.35,.3],[-.25,.3]],
                                       np.eye(4), source='synthetic', assumed=False)
        self.current = self.prepare(10.)

    def evidence(self, stamp, *, rgb_stamp=None, x=0., session='local'):
        grid = snapshot()
        grid.metadata.update(stamp_s=stamp, session_id=session, snapshot_id=f'{session}:0:{stamp}')
        grid.metadata['world_from_lidar'][0][3] = x
        scene = assemble_scene(grid, clock_domain='synthetic', settings=load_config()['scene'])
        observation = Observation.from_scene(scene, rgb=dict(pixels=np.zeros((20,30,3), np.uint8),
            stamp_s=stamp-.01 if rgb_stamp is None else rgb_stamp,
            frame_id='camera', source=dict(kind='synthetic')))
        return scene, observation

    def prepare(self, stamp, *, rgb_stamp=None, x=0., session='local',
                task_binding='task', instruction='停到桌旁', **kwargs):
        scene, observation = self.evidence(stamp, rgb_stamp=rgb_stamp, x=x, session=session)
        return prepare_direct(scene, observation, self.vehicle, selection_id=f'selection:{stamp}',
                              task_binding=task_binding, instruction=instruction, **kwargs)

    def test_offline_review_reads_saved_scene_without_a_request(self):
        from decision.vlm.t3.__main__ import main
        scene, _ = self.evidence(10.)
        scene = scene.with_rgb(dict(pixels=np.zeros((20,30,3), np.uint8), stamp_s=9.99,
                                    frame_id='camera', reference={'kind':'synthetic'}), load_config()['scene'])
        with tempfile.TemporaryDirectory() as folder, patch('decision.vlm.t3.__main__.request_direct') as request:
            source, out = Path(folder)/'scene', Path(folder)/'review'
            scene.save(source)
            main(['--scene', str(source), '--instruction', '停到桌旁', '--out', str(out)])
            request.assert_not_called()
            record = json.loads((out/'input.json').read_text())
            self.assertEqual(record['frames'][0]['scene'], str(source.resolve()))
            self.assertTrue((out/record['frames'][0]['image']).is_file())

    def test_current_normalized_points_are_scene_base_pose(self):
        prepared = self.prepare(11., x=1.)
        self.assertEqual(prepared.bounds_xy_m, (-2., -3., 4., 3.))
        decision, pose = _decode(prepared, json.dumps(dict(decision='park',
            center=dict(u=.5,v=.5), facing=dict(u=.5,v=.35))))
        self.assertEqual(decision, 'park')
        self.assertEqual(pose, [1., 0., math.pi/2])
        with Image.open(io.BytesIO(prepared.bev_bytes)) as picture:
            self.assertEqual(picture.getpixel((320,320)), (221,82,25))
            # The evidence grid has occupied cells to the northeast of (-1,-1).
            self.assertEqual(picture.getpixel((367,361)), (52,65,77))
            self.assertEqual(picture.getpixel((104,220)), (182,192,201))

    def test_history_blocks_are_exact_prefix_with_separate_latest_feedback(self):
        table = dict(center_xy_m=[1.,1.], radius_m=.4, private_note='kept_out_of_model_input')
        first = self.prepare(8., table=table, feedback={'reason': 'initial'})
        second = self.prepare(9., history=(first,), feedback={'reason': 'blocked'})
        third = self.prepare(10., history=(first,second), allow_observe=False)
        _, before = _body(second)
        _, after = _body(third)
        self.assertEqual(before['input'], after['input'][:len(before['input'])])
        feedback = json.loads(after['input'][-1]['content'][-1]['text'])
        self.assertEqual(feedback, dict(allow_observe=False, feedback=None,
                         feedback_coordinates='this view: local x/y in meters, yaw in radians'))
        first_view = json.loads(after['input'][2]['content'][0]['text'])
        self.assertEqual(first_view['geometry']['round_table'], dict(center_xy_m=[1.,1.], radius_m=.4))
        self.assertNotIn('measurement', first_view)
        self.assertNotIn(first.source['observation_binding'], json.dumps(after))
        self.assertFalse(third.history[1].history)
        source = third.source
        source['local_identity'][0] = 'changed'
        self.assertEqual(third.source['local_identity'], ['local', 0, 'odom'])
        with self.assertRaisesRegex(ValueError, 'Too many'):
            self.prepare(11., history=(first, second, third))

    def test_dispatched_observation_targets_are_exposed_as_targets(self):
        prepared = self.prepare(10., feedback=dict(visited_xy_m=[[1., 2.]]))
        _, body = _body(prepared)
        feedback = json.loads(body['input'][-1]['content'][-1]['text'])['feedback']
        self.assertEqual(feedback, dict(dispatched_observation_targets_xy_m=[[1., 2.]]))

    def test_input_binding_includes_local_source_even_for_identical_model_input(self):
        other = self.prepare(9.)
        self.assertEqual(_body(self.current)[1], _body(other)[1])
        self.assertNotEqual(self.current.input_binding, other.input_binding)

    def test_transport_uses_a_lossless_source_rgb_and_a_four_four_four_jpeg_attachment(self):
        scene, observation = self.evidence(10.)
        prepared = prepare_direct(scene, observation, self.vehicle, selection_id='selection',
                                  instruction='停到桌旁', roi=[.1,.1,.9,.9])
        url = prepared.visual_message()['content'][1]['image_url']['url']
        prefix, media = url.split(',', 1)
        self.assertEqual(prefix, 'data:image/jpeg;base64')
        self.assertIs(prepared.rgb_bytes, observation.image)
        with Image.open(io.BytesIO(base64.b64decode(media))) as picture:
            self.assertEqual(picture.format, 'JPEG')
            self.assertEqual(JpegImagePlugin.get_sampling(picture), 0)
            self.assertEqual(picture.size, (1451,728))
        with Image.open(io.BytesIO(prepared.bev_bytes)) as picture:
            self.assertEqual(picture.format, 'PNG')

    def test_scene_and_history_sources_reject_mixing_or_duplicate_rgb(self):
        scene, _ = self.evidence(10.)
        _, other = self.evidence(11.)
        with self.assertRaises(ValueError):
            prepare_direct(scene, other, self.vehicle, selection_id='id', instruction='停到桌旁')
        for history in ((self.prepare(11.),), (self.prepare(9., task_binding='other'),),
                        (self.prepare(9., session='reset'),), (self.prepare(9.95, rgb_stamp=9.95),)):
            with self.subTest(source=history[0].source), self.assertRaises(ValueError):
                self.prepare(10., history=history, rgb_stamp=9.95)

    def test_response_schema_and_semantics_fail_closed(self):
        prepared = self.prepare(10., allow_observe=False)
        pose = dict(center=dict(u=.5,v=.5), facing=dict(u=.65,v=.5))
        invalid = [
            dict(decision='observe', **pose),
            dict(decision='insufficient', **pose),
            dict(decision='park', center=None, facing=None),
            dict(decision='park', center=pose['center'], facing=pose['center']),
            dict(decision='park', reason='extra', **pose),
            dict(decision='park', center=dict(u=True,v=.5), facing=pose['facing']),
            dict(decision='park', center=dict(u=math.nan,v=.5), facing=pose['facing']),
            dict(decision='park', center=dict(u=1.5,v=.5), facing=pose['facing']),
        ]
        for value in invalid:
            with self.subTest(value=value), self.assertRaises((ValueError, jsonschema.ValidationError)):
                _decode(prepared, json.dumps(value))
        with self.assertRaises(ValueError):
            _decode(prepared, '{"decision":"park","decision":"insufficient","center":null,"facing":null}')
        self.assertEqual(_decode(prepared, '{"decision":"insufficient","center":null,"facing":null}'),
                         ('insufficient', None))
        self.assertEqual(_decode(self.current, json.dumps(dict(decision='observe', **pose))),
                         ('observe', [0.,0.,0.]))

    def request(self, handler):
        with tempfile.TemporaryDirectory(prefix='t3-direct-') as temp, patch.dict(os.environ, {
                'OPENAI_API_KEY':'synthetic-fixture-key'}):
            database = Path(temp)/'budget.sqlite'
            result = request_direct(self.current, private_config=Path(temp)/'absent.json',
                budget_factory=lambda: Budget(database), transport=httpx.MockTransport(handler))
            budget = Budget(database)
            try:
                ledger = budget.db.execute('SELECT status,record FROM calls').fetchall()
            finally:
                budget.close()
        return result, ledger

    def test_missing_credentials_stop_before_accounting_or_transport(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, {'OPENAI_API_KEY': ''}):
            result = request_direct(self.current, private_config=Path(temp)/'missing.json',
                                    budget_factory=lambda: self.fail('Unexpected reservation'),
                                    transport=httpx.MockTransport(lambda _: self.fail('Unexpected HTTP request')))
        self.assertEqual(result['reason'], 'hosted_t3_credentials_unavailable')
        self.assertIsNone(result['timing']['first_token_s'])

    def test_stream_retains_raw_timing_cache_and_usage(self):
        raw = '{"decision":"park","center":{"u":0.5,"v":0.5},"facing":{"u":0.7,"v":0.5}}'
        sent = []

        def handler(request):
            sent.append(json.loads(request.content))
            self.assertEqual(request.url.path, '/v1/responses')
            return httpx.Response(200, text=wire(dict(type='response.output_text.delta', delta=raw),
                                                 reply(raw)))

        result, ledger = self.request(handler)
        self.assertEqual(len(sent), 1)
        body = sent[0]
        self.assertEqual(body['model'], GPT_MODEL)
        self.assertTrue(body['text']['format']['strict'])
        self.assertFalse(body['store'])
        self.assertEqual(result['status'], 'complete')
        self.assertEqual(result['source'], self.current.source)
        self.assertEqual(result['input_binding'], self.current.input_binding)
        self.assertEqual(result['raw_content'], raw)
        self.assertEqual(result['goal'], [0.,0.,0.])
        self.assertLessEqual(result['timing']['first_token_s'], result['timing']['full_return_s'])
        self.assertEqual(result['cache']['cached_tokens'], 8)
        self.assertEqual(result['usage']['completion_tokens_details']['reasoning_tokens'], 4)
        self.assertEqual(ledger[0][0], 'usage_recorded')
        self.assertNotIn(raw, ledger[0][1])

    def test_invalid_and_interrupted_streams_preserve_raw_without_retry(self):
        for terminal in (reply('bad'), reply('bad', decision_model='different-model'), None):
            sent = []

            def handler(request):
                sent.append(request)
                delta = dict(type='response.output_text.delta', delta='bad')
                return httpx.Response(200, text=wire(delta, terminal) if terminal else wire(delta))

            with self.subTest(terminal=terminal):
                result, ledger = self.request(handler)
                self.assertEqual(len(sent), 1)
                self.assertEqual(result['status'], 'unavailable')
                self.assertIsNone(result['goal'])
                self.assertEqual(result['raw_content'], 'bad')
                self.assertEqual(ledger[0][0], 'usage_recorded' if terminal else 'usage_unknown')

    def test_refusal_through_terminal_message_preserves_provider_output(self):
        refusal = dict(type='message', role='assistant', status='completed',
                       content=[dict(type='refusal', refusal='fixture refusal')])
        result, ledger = self.request(lambda request: httpx.Response(200, text=wire(completed(refusal))))
        self.assertEqual(result['status'], 'unavailable')
        self.assertEqual(result['raw_output'], [refusal])
        self.assertIsNone(result['goal'])
        self.assertEqual(ledger[0][0], 'usage_recorded')

    def test_http_and_stream_failure_report_only_safe_provider_codes(self):
        private = 'unit-fixture-secret-from-provider'
        responses = [
            (httpx.Response(429, json=dict(error=dict(code='rate_limit_exceeded', message=private))),
             'hosted_t3_http_429_rate_limit_exceeded', 'rate_limit_exceeded'),
            (httpx.Response(401, json=dict(error=dict(code=private, message=private))),
             'hosted_t3_http_401', None),
            (httpx.Response(200, text=wire(dict(type='response.failed',
                 response=dict(status='failed', error=dict(code='server_error', message=private))))),
             'hosted_t3_response_failed_server_error', 'server_error'),
        ]
        for response, reason, code in responses:
            with self.subTest(reason=reason):
                result, ledger = self.request(lambda request: response)
                self.assertEqual(result['http_status'], response.status_code)
                self.assertEqual(result['provider_error_code'], code)
                self.assertEqual(result['reason'], reason)
                self.assertNotIn(private, json.dumps(result))
                self.assertEqual(ledger[0][0], 'usage_unknown')

    def test_total_deadline_returns_even_while_stream_waits_for_next_event(self):
        pause, finished, disconnected = Event(), Event(), Event()
        sent = []

        class StalledStream(httpx.SyncByteStream):
            def __iter__(self):
                yield wire(dict(type='response.output_text.delta', delta='partial')).encode()
                pause.wait(2.)
                yield wire(reply('late')).encode()

        class TestBudget(Budget):
            def close(self):
                super().close()
                finished.set()

        def handler(request):
            sent.append(request)
            socket = SimpleNamespace(shutdown=lambda mode: disconnected.set())
            stream = SimpleNamespace(get_extra_info=lambda name: socket if name == 'socket' else None)
            return httpx.Response(200, stream=StalledStream(), extensions=dict(network_stream=stream))

        with tempfile.TemporaryDirectory(prefix='t3-direct-') as temp, patch.dict(os.environ, {
                'OPENAI_API_KEY':'synthetic-fixture-key'}):
            started = time.perf_counter()
            try:
                result = request_direct(self.current, timeout_s=.2, private_config=Path(temp)/'absent.json',
                    budget_factory=lambda: TestBudget(Path(temp)/'budget.sqlite'),
                    transport=httpx.MockTransport(handler))
                self.assertLess(time.perf_counter()-started, 1.)
                self.assertEqual(len(sent), 1)
                self.assertEqual(result['reason'], 'hosted_t3_timeout')
                self.assertEqual(result['status'], 'unavailable')
                self.assertEqual(result['raw_content'], 'partial')
                self.assertIsNone(result['goal'])
                self.assertTrue(disconnected.is_set())
            finally:
                pause.set()
                self.assertTrue(finished.wait(1.))
