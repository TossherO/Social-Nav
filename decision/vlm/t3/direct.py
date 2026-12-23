"""Source-bound visual pose selection for the hosted T3 model."""
import base64
from dataclasses import dataclass, field, replace
from functools import cached_property
import io
import json
import math
from threading import Event, Thread
import time

import httpx
import jsonschema
import numpy as np
from PIL import Image, ImageDraw

from decision.agent.core import responses_api
from decision.agent.core.model import (
    ApiError, cache_usage, http_client, input_estimate, interrupt_http_tail, stream_payloads,
)
from decision.agent.core.model_settings import GPT_MODEL, credentials_for
from decision.agent.core.store import encode, shared_budget
from perception.environment.context import fingerprint
from ..project_config import ROOT, load_config, project_path
from ..scene_inputs import font


API_CONFIG = ROOT / 'configs/agent_api.local.json'
BEV_SIZE = 640
BEV_RECT = (768, 34, 768 + BEV_SIZE, 34 + BEV_SIZE)
MAX_HISTORY = 2
MAX_OUTPUT_TOKENS = 768
REASONING_EFFORT = 'low'
T3_DECISION_TIMEOUT_S = 60.
PROVIDER_ERROR_CODES = responses_api.TEMPORARY_ERROR_CODES | frozenset((
    'authentication_error', 'context_length_exceeded', 'content_filter', 'insufficient_quota',
    'invalid_api_key', 'invalid_image', 'invalid_image_format', 'invalid_json_schema',
    'invalid_request_error', 'invalid_value', 'model_not_found', 'permission_denied',
    'rate_limit_error', 'unauthorized', 'unsupported_parameter', 'unsupported_value',
))
POINT = dict(type=['object', 'null'], properties={axis: dict(type='number', minimum=0, maximum=1)
              for axis in ('u', 'v')}, required=['u', 'v'], additionalProperties=False)
RESPONSE_SCHEMA = dict(type='object', properties=dict(
    decision=dict(type='string', enum=['observe', 'park', 'insufficient']), center=POINT, facing=POINT),
    required=['decision', 'center', 'facing'], additionalProperties=False)
VALIDATOR = jsonschema.Draft202012Validator(RESPONSE_SCHEMA)


@dataclass(frozen=True)
class DirectInput:
    """One stopped observation with its original action constraints and prior views."""

    _source_json: str
    bounds_xy_m: tuple
    system_prompt: str = field(repr=False)
    instruction: str
    view_text: str = field(repr=False)
    view_jpeg: bytes = field(repr=False)
    rgb_bytes: bytes = field(repr=False)
    bev_bytes: bytes = field(repr=False)
    history: tuple = field(repr=False)
    feedback_json: str
    allow_observe: bool

    @property
    def source(self):
        return json.loads(self._source_json)

    @cached_property
    def input_binding(self):
        return fingerprint(dict(request=_body(self)[1],
                                sources=[view.source for view in (*self.history, self)]))

    def visual_message(self):
        return dict(role='user', content=[
            dict(type='text', text=self.view_text),
            dict(type='image_url', image_url=dict(url=self._view_url)),
        ])

    @cached_property
    def _view_url(self):
        return 'data:image/jpeg;base64,' + base64.b64encode(self.view_jpeg).decode('ascii')


def _encode_image(image, encoding, **settings):
    out = io.BytesIO()
    image.save(out, format=encoding, **settings)
    return out.getvalue()


def _render_rgb(data, roi):
    with Image.open(io.BytesIO(data)) as decoded:
        rgb = decoded.convert('RGB')
    rgb.thumbnail((768, 512))
    if roi is not None:
        if (len(roi) != 4 or any(type(value) not in (float, int) for value in roi) or
                not (0 <= roi[0] < roi[2] <= 1 and 0 <= roi[1] < roi[3] <= 1)):
            raise ValueError('Invalid T3 table ROI')
        pixels = [round(value * (rgb.size[index % 2] - 1)) for index, value in enumerate(roi)]
        ImageDraw.Draw(rgb).rectangle(pixels, outline='#11835c', width=4)
    return rgb


def _render_bev(grid, ego, vehicle, table):
    cells = grid.layers['occupancy']
    origin = np.asarray(grid.metadata['origin_xy'])
    resolution = grid.metadata['resolution']
    anchors = np.array([ego[:2]])
    if table is not None:
        center, radius = table['center_xy_m'], table['radius_m']
        anchors = np.vstack((anchors, np.asarray(center)-radius, np.asarray(center)+radius))
    low, high = anchors.min(axis=0), anchors.max(axis=0)
    span = max(6., float(max(high-low)) + 3.)
    middle = (low+high)*.5
    lower = middle - span*.5
    upper = middle + span*.5
    fractions = (np.arange(BEV_SIZE) + .5) / BEV_SIZE
    ix = np.floor((lower[0] + fractions*span - origin[0])/resolution).astype(int)
    iy = np.floor((upper[1] - fractions*span - origin[1])/resolution).astype(int)
    width, height = cells.shape[::-1]
    outside = ((iy[:, None] < 0) | (iy[:, None] >= height) |
               (ix[None, :] < 0) | (ix[None, :] >= width))
    sampled = cells[np.clip(iy, 0, height-1)[:, None], np.clip(ix, 0, width-1)[None, :]]
    colors = np.empty((BEV_SIZE, BEV_SIZE, 3), dtype=np.uint8)
    colors[:] = (182, 192, 201)
    colors[(sampled == 0) & ~outside] = (248, 248, 248)
    colors[(sampled == 100) & ~outside] = (52, 65, 77)
    image = Image.fromarray(colors)
    draw = ImageDraw.Draw(image)

    def pixel(x, y):
        return ((x-lower[0])/span*BEV_SIZE, (upper[1]-y)/span*BEV_SIZE)

    if table is not None:
        x, y = center
        draw.ellipse((*pixel(x-radius, y+radius), *pixel(x+radius, y-radius)),
                     outline='#11835c', width=3)
    polygon = [pixel(x, y) for x, y in vehicle.polygon(ego)]
    draw.line([*polygon, polygon[0]], fill='#dd5219', width=3)
    x, y, yaw = ego
    center_px = pixel(x, y)
    draw.line([center_px, pixel(x+.45*math.cos(yaw), y+.45*math.sin(yaw))],
              fill='#dd5219', width=4)
    draw.ellipse((center_px[0]-4, center_px[1]-4, center_px[0]+4, center_px[1]+4), fill='#dd5219')
    return image, (*lower.tolist(), *upper.tolist())


def _compose(rgb, bev, span):
    left, top, right, bottom = BEV_RECT
    image = Image.new('RGB', (right+43, bottom+54), '#eaf0f4')
    draw = ImageDraw.Draw(image)
    draw.text((12, 6), 'RGB', font=font(19), fill='#213448')
    draw.text((774, 6), 'Local BEV | +x right, +y up', font=font(19), fill='#213448')
    for index, label in enumerate(('0', '.25', '.5', '.75', '1')):
        offset = index*BEV_SIZE//4
        x, y = left+offset, top+offset
        draw.line((x, bottom, x, bottom+5), fill='#213448')
        draw.line((right, y, right+5, y), fill='#213448')
        draw.text((x, bottom+8), label, font=font(15), anchor='mt', fill='#213448')
        draw.text((right+8, y), label, font=font(15), anchor='lm', fill='#213448')
    ruler_x, ruler_y = left, bottom+38
    meter_pixels = BEV_SIZE/span
    draw.line((ruler_x, ruler_y, ruler_x+meter_pixels, ruler_y), fill='#213448', width=2)
    for x in (ruler_x, ruler_x+meter_pixels):
        draw.line((x, ruler_y-4, x, ruler_y+4), fill='#213448', width=2)
    draw.text((ruler_x+meter_pixels+7, ruler_y), '1 m', font=font(15), anchor='lm', fill='#213448')
    rgb_x, rgb_y = (left-rgb.width)//2, top+(BEV_SIZE-rgb.height)//2
    image.paste(rgb, (rgb_x, rgb_y))
    image.paste(bev, (left, top))
    return image


def prepare_direct(scene, observation, vehicle, *, selection_id, instruction, table=None,
                   roi=None, history=(), feedback=None, allow_observe=True, task_binding=None):
    """Freeze one causal, localized RGB and geometry view with its exact BEV transform."""
    if task_binding is None:
        task_binding = selection_id
    if (any(not isinstance(v, str) or not 0 < len(v) <= 2048
            for v in (selection_id, task_binding, instruction)) or type(allow_observe) is not bool):
        raise ValueError('Invalid T3 task context')
    grid = scene.verify_navigation()
    observation.verify()
    record, obs = scene.record, observation.record
    identity = [record[key] for key in ('session_id', 'generation', 'frame_id')]
    rgb_stamp_s = obs['rgb'].get('stamp_s')
    if (record['geometry']['status'] != 'valid' or record['localization']['status'] != 'valid' or
            obs['rgb']['status'] != 'valid' or obs['scene_binding'] != record['input_fingerprint'] or
            obs['observation_id'] != record['observation_id'] or obs.get('stamp_ns') != record.get('stamp_ns') or
            obs['stamp_s'] != record['as_of'] or obs['clock_domain'] != record['clock_domain'] or
            obs['local_identity'] != identity or type(rgb_stamp_s) not in (float, int) or
            not math.isfinite(rgb_stamp_s) or rgb_stamp_s > record['as_of'] or vehicle.assumed):
        raise ValueError('T3 requires bound RGB, localization, geometry and calibrated vehicle')
    source = dict(selection_id=selection_id, task_binding=task_binding,
                  scene_binding=record['input_fingerprint'], observation_binding=obs['input_fingerprint'],
                  stamp_s=record['as_of'], rgb_stamp_s=rgb_stamp_s, local_identity=identity,
                  clock_domain=record['clock_domain'], observation_id=record['observation_id'])
    if table is not None:
        if roi is not None:
            raise ValueError('T3 accepts a table annotation or an RGB ROI')
        center, radius = table['center_xy_m'], table['radius_m']
        if (len(center) != 2 or any(type(v) not in (int, float) or not math.isfinite(v)
                for v in (*center, radius)) or radius <= 0):
            raise ValueError('Invalid T3 round table')
        clearance = table.get('park_gap_min_m')
        table = dict(center_xy_m=list(center), radius_m=radius)
        if clearance is not None:
            if type(clearance) not in (int, float) or not math.isfinite(clearance) or clearance < 0:
                raise ValueError('Invalid minimum table clearance')
            table['park_gap_min_m'] = clearance
    history = tuple(history)
    if len(history) > MAX_HISTORY:
        raise ValueError('Too many T3 keyframes')
    previous_stamp = previous_rgb_stamp = -math.inf
    prompt = project_path(load_config()['tasks']['seating']['prompt'])
    system = prompt.read_text(encoding='utf-8').strip()
    for view in history:
        if not isinstance(view, DirectInput):
            raise ValueError('Invalid T3 keyframe')
        past = view.source
        if (any(past[key] != source[key] for key in ('task_binding', 'local_identity', 'clock_domain')) or
                view.instruction != instruction or view.system_prompt != system or
                not previous_stamp < past['stamp_s'] < source['stamp_s'] or
                not previous_rgb_stamp < past['rgb_stamp_s'] < source['rgb_stamp_s']):
            raise ValueError('T3 keyframes must be distinct, causal and from the same task and localization')
        previous_stamp, previous_rgb_stamp = past['stamp_s'], past['rgb_stamp_s']

    feedback_json = encode(_rounded_geometry(feedback))
    if len(feedback_json.encode()) > 8192:
        raise ValueError('T3 feedback exceeds local input limit')
    ego = vehicle.pose(record['localization']['world_from_lidar'])
    rgb = _render_rgb(observation.image, roi)
    bev, bounds = _render_bev(grid, ego, vehicle, table)
    composite = _compose(rgb, bev, bounds[2]-bounds[0])
    geometry = dict(ego_base_pose=ego.tolist(), vehicle_footprint_xy_m=vehicle.footprint.tolist(),
                    bounds_xy_m=list(bounds), round_table=table)
    if record.get('prior', {}).get('valid'):
        from navigation.planning.footprint import parking_geometry
        body = parking_geometry(vehicle)
        if body is not vehicle:
            geometry['parking_footprint_xy_m'] = body.footprint.tolist()
    # Keep source identities local. Round only the model's explanatory metadata.
    view_text = encode(dict(source='rgb_and_local_bev',
                            geometry=_rounded_geometry(geometry), rgb_table_roi=roi is not None))
    keyframes = tuple(replace(view, history=()) for view in history)
    return DirectInput(encode(source), bounds, system, instruction,
                       view_text, _encode_image(composite, 'JPEG', quality=95, subsampling=0),
                       observation.image, _encode_image(bev, 'PNG', compress_level=1),
                       keyframes, feedback_json, allow_observe)


def _rounded_geometry(value):
    if isinstance(value, dict):
        return {key: _rounded_geometry(part) for key, part in value.items()}
    if isinstance(value, list):
        return [_rounded_geometry(part) for part in value]
    return round(value, 3) if isinstance(value, float) else value


def _body(prepared):
    messages = [
        dict(role='system', content=prepared.system_prompt),
        dict(role='user', content=encode(dict(source='task_instruction', instruction=prepared.instruction))),
    ]
    # End each user message at a complete stopped observation. Its original
    # feedback stays with it when another view is appended in the next request.
    for view in (*prepared.history, prepared):
        feedback = json.loads(view.feedback_json)
        if isinstance(feedback, dict) and 'visited_xy_m' in feedback:
            feedback['dispatched_observation_targets_xy_m'] = feedback.pop('visited_xy_m')
        message = view.visual_message()
        message['content'].append(dict(type='text', text=encode(dict(
            allow_observe=view.allow_observe, feedback=feedback,
            feedback_coordinates='this view: local x/y in meters, yaw in radians'))))
        messages.append(message)
    format_spec = dict(type='json_schema', name='t3_direct_pose', strict=True, schema=RESPONSE_SCHEMA)
    return messages, dict(model=GPT_MODEL, input=responses_api.response_input(messages),
                          text=dict(format=format_spec), reasoning=dict(effort=REASONING_EFFORT),
                          max_output_tokens=MAX_OUTPUT_TOKENS, stream=True, store=False)


def _unique_pairs(pairs):
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError('Duplicate model JSON key')
    return value


def _decode(prepared, raw):
    value = json.loads(raw, object_pairs_hook=_unique_pairs)
    VALIDATOR.validate(value)
    decision, center, facing = (value[key] for key in ('decision', 'center', 'facing'))
    if decision == 'insufficient':
        if center is not None or facing is not None:
            raise ValueError('Insufficient evidence requires null pose points')
        return decision, None
    if center is None or facing is None or (decision == 'observe' and not prepared.allow_observe):
        raise ValueError('Pose evidence is missing or observation is disabled')
    if any(not math.isfinite(v) for point in (center, facing) for v in point.values()):
        raise ValueError('Non-finite pose point')
    left, bottom, right, top = prepared.bounds_xy_m
    x = left + center['u']*(right-left)
    y = top - center['v']*(top-bottom)
    dx = (facing['u']-center['u'])*(right-left)
    dy = (center['v']-facing['v'])*(top-bottom)
    if math.hypot(dx, dy) < .15:
        raise ValueError('Facing point must be at least 0.15 m from the base center')
    return decision, [x, y, math.atan2(dy, dx)]


class RequestSignal:
    """One selection. Completion, task cancellation and the deadline wake the same waiter."""
    def __init__(self):
        self.wake = Event()
        self.cancelled = False

    def cancel(self):
        self.cancelled = True
        self.wake.set()


def request_direct(prepared, *, timeout_s=T3_DECISION_TIMEOUT_S, private_config=API_CONFIG,
                   budget_factory=shared_budget, transport=None, signal=None):
    """Call the selected hosted model once and retain source, wire output and usage."""
    if type(timeout_s) not in (int, float) or not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError('T3 request timeout must be finite and positive')
    began = time.perf_counter()
    deadline = began + timeout_s
    result = dict(status='unavailable', decision=None, goal=None, source=prepared.source,
                  bounds_xy_m=list(prepared.bounds_xy_m), input_binding=None,
                  requested_model=GPT_MODEL, raw_content=None, usage=None, automatically_retried=False)
    signal = signal or RequestSignal()
    progress = dict(connection=None, first_token_s=None, partial_output=[])

    def work():
        try:
            _perform_request(prepared, deadline, began, private_config, budget_factory,
                             transport, signal, progress, result)
        except Exception as error:
            result.update(status='unavailable', decision=None, goal=None,
                          reason='hosted_t3_' + type(error).__name__)
        finally:
            signal.wake.set()

    if not signal.cancelled:
        Thread(target=work, name='t3-hosted-transport', daemon=True).start()
    finished = signal.wake.wait(max(0., deadline-time.perf_counter()))
    if finished and not signal.cancelled:
        return result

    reason = 'hosted_t3_cancelled' if signal.cancelled else 'hosted_t3_timeout'
    signal.cancel()
    connection = progress['connection']
    if connection is not None:
        interrupt_http_tail(connection)
    snapshot = dict(result)
    snapshot.update(status='unavailable', decision=None, goal=None, reason=reason,
                    timing=dict(first_token_s=progress['first_token_s'],
                                full_return_s=time.perf_counter()-began))
    if snapshot['raw_content'] is None and progress['partial_output']:
        snapshot['raw_content'] = ''.join(progress['partial_output'])
    snapshot['cache'] = cache_usage(snapshot['usage'], 'implicit')
    return snapshot


def _provider_code(error):
    if not isinstance(error, dict):
        return None
    for field in ('code', 'type'):
        value = error.get(field)
        if isinstance(value, str) and value in PROVIDER_ERROR_CODES:
            return value
    return None


def _http_provider_code(response):
    # An HTTP error may carry credentials in free-form diagnostics.
    body = bytearray()
    for part in response.iter_bytes(chunk_size=4096):
        body.extend(part)
        if len(body) >= 8192:
            return None
    try:
        payload = json.loads(body)
    except (UnicodeError, ValueError):
        return None
    return _provider_code(payload.get('error')) if isinstance(payload, dict) else None


def _perform_request(prepared, deadline, began, private_config, budget_factory,
                     transport, signal, progress, result):
    def remaining():
        seconds = deadline-time.perf_counter()
        if signal.cancelled or seconds <= 0:
            raise httpx.TimeoutException('T3 request deadline exceeded')
        return seconds

    def trace(event, info):
        # A service can stall before response headers expose the network stream.
        if event.endswith(('connect_tcp.complete', 'start_tls.complete')):
            stream = info.get('return_value')
            if stream is not None:
                connection = stream.get_extra_info('socket')
                progress['connection'] = connection
                if signal.cancelled and connection is not None:
                    interrupt_http_tail(connection)
        elif event.endswith('send_request_headers.started'):
            remaining()

    stream_timing = {}
    budget = call_id = None
    terminal = None
    partial_output = progress['partial_output']
    try:
        remaining()
        messages, body = _body(prepared)
        result['input_binding'] = prepared.input_binding
        remaining()
        try:
            endpoint, key = credentials_for(GPT_MODEL, private_config)
        except (ValueError, OSError):
            result['reason'] = 'hosted_t3_credentials_unavailable'
            return
        estimate = input_estimate(messages, [body['text']['format']])
        remaining()
        budget = budget_factory()
        call_id = budget.reserve(estimate, budget.estimate_output(GPT_MODEL, REASONING_EFFORT, MAX_OUTPUT_TOKENS))
        result['call_id'] = call_id
        with http_client(transport, trust_env=True) as client:
            timeout_s = remaining()
            with client.stream('POST', endpoint, headers={'Authorization': 'Bearer ' + key}, json=body,
                               extensions={'trace': trace},
                               timeout=httpx.Timeout(timeout_s, connect=min(10., timeout_s))) as response:
                stream = response.extensions.get('network_stream')
                progress['connection'] = stream.get_extra_info('socket') if stream is not None else None
                remaining()
                result['http_status'] = response.status_code
                if response.status_code != 200:
                    result['provider_error_code'] = _http_provider_code(response)
                    raise ValueError('Hosted T3 HTTP failure')
                for event in stream_payloads(response, stream_timing, responses=True):
                    remaining()
                    kind = event.get('type')
                    if progress['first_token_s'] is None and responses_api.has_output_delta(event):
                        progress['first_token_s'] = time.perf_counter() - began
                    if kind == 'response.output_text.delta':
                        if not isinstance(event.get('delta'), str):
                            raise ValueError('Malformed hosted T3 text delta')
                        partial_output.append(event['delta'])
                    if kind in responses_api.TERMINAL_EVENTS:
                        terminal = event
        if terminal is None:
            raise ValueError('Missing hosted T3 terminal event')
        reply = terminal.get('response') or {}
        if not isinstance(reply, dict):
            raise ValueError('Malformed hosted T3 terminal response')
        # Preserve final provider output even when it is incomplete or refused.
        result.update(server_model=reply.get('model'), finish_reason=reply.get('status'),
                      terminal_event=terminal['type'], raw_output=reply.get('output'))
        error = terminal.get('error', terminal) if terminal['type'] == 'error' else reply.get('error')
        result['provider_error_code'] = _provider_code(error)
        result['usage'] = responses_api.normalized_usage(reply)
        if terminal['type'] != 'response.completed' or reply.get('model') != GPT_MODEL:
            raise ValueError('Unexpected hosted T3 completion metadata')
        content, tools, _ = responses_api.completed_message(reply)
        if tools or len(content) != 1:
            raise ValueError('Expected one direct T3 structured response')
        result['raw_content'] = content[0]
        decision, goal = _decode(prepared, content[0])
        remaining()
        result.update(status='complete', decision=decision, goal=goal)
    except (ApiError, OSError, RuntimeError, ValueError, TypeError, KeyError, httpx.HTTPError,
            jsonschema.ValidationError) as error:
        http_status = result.get('http_status')
        provider_code = result.get('provider_error_code')
        if isinstance(error, httpx.TimeoutException) or signal.cancelled:
            result['reason'] = 'hosted_t3_timeout'
        elif http_status not in (None, 200):
            result['reason'] = f'hosted_t3_http_{http_status}'
        elif result.get('terminal_event') in ('response.failed', 'response.incomplete', 'error'):
            result['reason'] = 'hosted_t3_' + result['terminal_event'].replace('.', '_')
        else:
            result['reason'] = 'hosted_t3_' + type(error).__name__
        if provider_code:
            result['reason'] += '_' + provider_code
        if result['raw_content'] is None and partial_output:
            result['raw_content'] = ''.join(partial_output)
    finally:
        progress['connection'] = None
        result['timing'] = dict(first_token_s=progress['first_token_s'],
                                full_return_s=time.perf_counter()-began)
        completed_at = stream_timing.get('transport_complete_s')
        if completed_at is not None:
            result['timing']['transport_complete_s'] = completed_at-began
        result['cache'] = cache_usage(result['usage'], 'implicit')
        if budget is not None:
            try:
                if call_id is not None:
                    budget.finish(call_id, dict(requested_model=GPT_MODEL, returned_model=result.get('server_model'),
                                  thinking_mode=REASONING_EFFORT, usage=result['usage'], cache=result['cache'], purpose='t3_direct',
                                  finish_reason=result.get('finish_reason'), **result['timing']))
            finally:
                budget.close()
