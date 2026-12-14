"""Bounded offline diagnostics for one recorded navigation runtime."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import Path


_MAX_LINE = 1 << 20
_LOW_SPEED_MPS = 0.10
# Chassis normally writes every 0.05 s. Allow bounded scheduling jitter.
_MAX_WIRE_GAP_S = 0.15
_FILES = {
    'control': 'control.jsonl',
    'localization': 'localization.jsonl',
    'reference': 'reference.jsonl',
    'planning_cycles': 'planning/cycles.jsonl',
    'safety': 'safety.jsonl',
    'chassis': 'chassis/events.jsonl',
}
_TARGET_FIELDS = ('task_id', 'goal_revision', 'request_id')
_PROPOSAL_FIELDS = (
    'control_mode', 'request_binding', 'reference_binding', 'trajectory_binding',
    'candidate_count', 'ranked_candidates', 'ranked_forward_candidates', 'valid_candidates', 'certification_attempts',
    'unattempted_candidates', 'selection_stopped_early', 'compute_ms',
)


def _finite(value):
    return type(value) is int or type(value) is float and math.isfinite(value)


def _object(value):
    return value if isinstance(value, dict) else {}


def _label(value):
    return value[:240] if isinstance(value, str) and value else None


def _identifier(value):
    return value if isinstance(value, str) and 0 < len(value) <= 240 else None


def _compact(row, fields):
    return {key: value for key in fields if
            (value := row.get(key)) is not None and
            (type(value) is bool or _finite(value) or isinstance(value, str) and len(value) <= 240)}


def _velocity(value):
    if isinstance(value, list) and len(value) >= 2 and all(map(_finite, value[:2])):
        return value[:2]
    return None


def _motion(velocity):
    if velocity is None:
        return 'unknown'
    linear, angular = velocity
    if linear == 0:
        return 'stationary' if angular == 0 else 'rotation_only'
    return 'low_linear_speed' if abs(linear) <= _LOW_SPEED_MPS else 'translation'


@dataclass(frozen=True)
class _Target:
    task_id: str | None
    goal_revision: int | None
    request_id: str | None

    @classmethod
    def read(cls, row):
        revision = row.get('goal_revision')
        return cls(_identifier(row.get('task_id')), revision if type(revision) is int else None,
                   _identifier(row.get('request_id')))

    def json(self):
        return {key: value for key in _TARGET_FIELDS if (value := getattr(self, key)) is not None}


_NO_TARGET = _Target(None, None, None)


@dataclass(frozen=True)
class _Event:
    file: str
    line: int
    clock: str | None
    stamp: float | None
    time_field: str
    target: _Target

    def evidence(self):
        value = dict(file=self.file, line=self.line)
        if self.clock is not None:
            value['clock_domain'] = self.clock
        if self.stamp is not None:
            value.update(source_stamp_s=self.stamp, source_time_field=self.time_field)
        return value


@dataclass(frozen=True)
class _WireWrite:
    event: _Event
    wire_sequence: int
    safety_sequence: int
    mono: float
    nonzero: bool

    def evidence(self):
        return dict(self.event.evidence(), wire_sequence=self.wire_sequence,
                    safety_sequence=self.safety_sequence, mono=self.mono)


class _WireStops:
    def __init__(self, limit):
        self.limit = limit
        self.previous = None
        self.current = None
        self.longest = []
        self.total = 0

    def finish(self, *, nonzero_after=False):
        span, self.current = self.current, None
        if span is None or span['writes'] < 2:
            return
        span['adjacent_nonzero_after'] = nonzero_after
        span['duration_s'] = span['last']['mono'] - span['first']['mono']
        self.total += 1
        self.longest.append(span)
        self.longest.sort(key=lambda value: (-value['duration_s'], value['first']['line']))
        del self.longest[self.limit:]

    def observe(self, write=None, reason=None):
        previous, self.previous = self.previous, write
        consecutive = (
            write is not None and previous is not None and
            write.event.target == previous.event.target and write.event.clock == previous.event.clock and
            write.event.stamp >= previous.event.stamp and write.wire_sequence == previous.wire_sequence + 1 and
            0 < write.mono - previous.mono <= _MAX_WIRE_GAP_S
        )
        if not consecutive or write.nonzero:
            self.finish(nonzero_after=bool(consecutive and write.nonzero))
        if write is None or write.nonzero:
            return
        endpoint = write.evidence()
        if self.current is None:
            self.current = dict(first=endpoint, target=write.event.target.json(), writes=0,
                                reason_counts={}, adjacent_nonzero_before=bool(consecutive and previous.nonzero))
        self.current['last'] = endpoint
        self.current['writes'] += 1
        reasons = self.current['reason_counts']
        key = reason or 'reason_unavailable'
        reasons[key] = reasons.get(key, 0) + 1


class _Groups:
    def __init__(self, path):
        self.path = path
        self.rows = 0
        self.selected = 0
        self.source_window_context = 0
        self.by_category = Counter()
        self.by_reason = Counter()
        self.groups = {}

    def add(self, event, category, reason, details, *, priority=0, context=None, scope='selection'):
        self.selected += 1
        self.source_window_context += int(scope == 'source_window_context')
        self.by_category[category] += 1
        if reason is not None:
            self.by_reason[reason] += 1
        key = (event.clock, event.target, category, reason, context, scope)
        evidence = dict(event.evidence(), **details)
        if key not in self.groups:
            self.groups[key] = dict(category=category, reason=reason, clock_domain=event.clock, scope=scope,
                                    target=event.target.json(), count=0, first=evidence,
                                    min_source_stamp_s=event.stamp, max_source_stamp_s=event.stamp)
        group = self.groups[key]
        if context is not None:
            group['context'] = context
        group['count'] += 1
        group['last'] = evidence
        group['_priority'] = priority
        if event.stamp is not None:
            for key, compare in (('min_source_stamp_s', min), ('max_source_stamp_s', max)):
                previous = group[key]
                group[key] = event.stamp if previous is None else compare(previous, event.stamp)

    def report(self, limit):
        order = sorted(self.groups.values(), key=lambda g: (g['scope'] == 'source_window_context',
            -g['_priority'], -g['count'], g['first']['line']))
        return dict(
            file=self.path, rows_read=self.rows, selected_rows=self.selected,
            source_window_context_rows=self.source_window_context,
            category_counts=dict(self.by_category.most_common(limit)),
            omitted_categories=max(0, len(self.by_category) - limit),
            reason_counts=dict(self.by_reason.most_common(limit)),
            omitted_reasons=max(0, len(self.by_reason) - limit),
            groups=[{k: v for k, v in group.items() if k != '_priority'} for group in order[:limit]],
            omitted_groups=max(0, len(order) - limit),
        )


def _insert_unique(index, key, value):
    if key is not None:
        index[key] = None if key in index else value


def _insert_consistent(index, key, value):
    if key in index and index[key] != value:
        index[key] = None
    else:
        index[key] = value


class _Review:
    def __init__(self, root, start, end, revision, request_id, limit):
        self.root = root
        self.start, self.end, self.revision = start, end, revision
        self.request_id = request_id
        self.limit = limit
        self.timed = start is not None or end is not None
        self.filtered = self.timed or revision is not None or request_id is not None
        self.gaps = Counter()
        self.gap_examples = {}
        self.stages = {name: _Groups(path) for name, path in _FILES.items()}
        self.manifest = self.metadata('run.json')
        self.summary = self.metadata('summary.json')
        self.clock = _identifier(self.manifest.get('clock_domain'))
        self.clocks = set()
        self.controls = {}
        self.requests = {}
        self.reference_bindings = {}
        self.feedback_stamps = {}
        self.safety_sequences = {}
        self.query_targets = {}
        self.has_queries = (root / 'planning/queries').is_dir()
        self.safety_drops = 0
        self.chassis_quality = {}
        self.wire_stops = _WireStops(limit)

    def gap(self, kind, file, line=None):
        key = (kind, file)
        self.gaps[key] += 1
        if line is not None:
            self.gap_examples.setdefault(key, line)

    def metadata(self, path, *, required=True):
        try:
            with (self.root / path).open('rb') as stream:
                data = stream.read(_MAX_LINE + 1)
        except FileNotFoundError:
            if required:
                self.gap('missing_file', path)
            return {}
        except OSError:
            self.gap('unreadable_file', path)
            return {}
        if len(data) > _MAX_LINE:
            self.gap('oversized_metadata', path)
            return {}
        try:
            row = json.loads(data)
        except (ValueError, RecursionError):
            row = None
        if not isinstance(row, dict):
            self.gap('invalid_json_object', path)
            return {}
        return row

    def rows(self, name, *, required=True):
        stage = self.stages[name]
        path = stage.path
        try:
            with (self.root / path).open('rb') as stream:
                line = 0
                while raw := stream.readline(_MAX_LINE + 1):
                    line += 1
                    if len(raw) > _MAX_LINE:
                        self.gap('oversized_line', path, line)
                        while raw and not raw.endswith(b'\n'):
                            raw = stream.readline(_MAX_LINE + 1)
                        continue
                    if not raw.strip():
                        continue
                    try:
                        row = json.loads(raw)
                    except (ValueError, RecursionError):
                        row = None
                    if not isinstance(row, dict):
                        self.gap('invalid_json_object', path, line)
                        continue
                    stage.rows += 1
                    yield line, row
        except FileNotFoundError:
            if required:
                self.gap('missing_file', path)
        except OSError:
            self.gap('unreadable_file', path)

    def source_clock(self, row, *, default=False):
        clock = _identifier(row.get('clock_domain'))
        if clock:
            self.clocks.add(clock)
        if clock is None and default and (not self.clocks or self.clocks == {self.clock}):
            return self.clock
        return clock

    def event(self, name, line, row, *, target, clock, time_field='stamp_s'):
        stamp = row.get(time_field)
        return _Event(_FILES[name], line, clock, stamp if _finite(stamp) else None, time_field, target)

    def selection(self, event, *, background=False, reference_request_only=False):
        if self.timed:
            if event.stamp is None or event.clock is None:
                self.gap('source_time_unavailable', event.file, event.line)
                return None
            if (self.start is not None and event.stamp < self.start or
                    self.end is not None and event.stamp > self.end):
                return None
        target = event.target
        if (self.revision is not None and target.goal_revision not in (None, self.revision) or
                self.request_id is not None and target.request_id not in (None, self.request_id)):
            return None
        missing_request = self.request_id is not None and target.request_id is None
        missing_revision = self.revision is not None and target.goal_revision is None
        if missing_revision and reference_request_only and self.request_id and not missing_request:
            if (event.clock, self.request_id) not in self.requests:
                return 'request_id_only'
        if missing_request or missing_revision:
            if background and self.timed:
                return 'source_window_context'
            self.gap('goal_identity_unavailable', event.file, event.line)
            return None
        return 'selection'

    def control(self):
        for line, row in self.rows('control'):
            request = _object(row.get('request'))
            target = _Target.read(request)
            clock = self.source_clock(row)
            event = self.event('control', line, row, target=target, clock=clock)
            proposal = _object(row.get('proposal'))
            feedback = _object(row.get('feedback'))
            packet = _identifier(row.get('packet_binding'))
            reference = _identifier(proposal.get('reference_binding'))
            chosen = target != _NO_TARGET
            if clock is not None:
                if packet:
                    _insert_unique(self.controls, (clock, packet), event)
                if target.request_id:
                    _insert_consistent(self.requests, (clock, target.request_id), target)
                if reference and chosen:
                    _insert_consistent(self.reference_bindings, (clock, reference), target)
                identity = feedback.get('local_identity')
                if (chosen and feedback.get('clock_domain') == clock and _finite(feedback.get('stamp_s')) and
                        isinstance(identity, list) and len(identity) == 3 and _identifier(identity[0]) and
                        type(identity[1]) is int and _identifier(identity[2])):
                    _insert_consistent(self.feedback_stamps, (clock, feedback['stamp_s'], *identity), target)
            if not self.selection(event):
                continue
            velocity = _velocity(proposal.get('velocity'))
            status = _label(proposal.get('status'))
            motion = _motion(velocity)
            reason = _label(row.get('reason')) or _label(proposal.get('reason'))
            category = ('idle' if reason == 'no_active_goal' else
                        'unavailable' if status == 'unavailable' or not proposal else motion)
            details = _compact(row, ('sequence_id', 'packet_binding', 'scene_binding', 'scope', 'compute_ms'))
            details.update(_compact(request, ('source', 'mode', 'map_snapshot_id', 'source_intent_stamp_s')))
            details.update(_compact(proposal, _PROPOSAL_FIELDS))
            details.update(_compact(_object(proposal.get('certification')), ('cpu_fallbacks', 'gpu_refinement_batches', 'exact_checks')))
            measured = _velocity(feedback.get('velocity'))
            if measured is not None:
                details['measured_velocity'] = measured
            details.update(status=status, proposed_velocity=velocity, motion=motion,
                           feedback=_compact(feedback, ('status', 'source', 'reason', 'stamp_s', 'clock_domain')))
            goal = _velocity(request.get('goal'))
            if goal is not None:
                details['goal'] = goal + ([request['goal'][2]]
                    if len(request['goal']) > 2 and _finite(request['goal'][2]) else [])
            rejections = _object(proposal.get('rejections'))
            if rejections:
                ranked = [(k, n) for k, n in rejections.items() if len(k) <= 240 and type(n) is int and n >= 0]
                details['candidate_rejections'] = dict(sorted(ranked, key=lambda pair: -pair[1])[:self.limit])
            priority = 2 if category in ('unavailable', 'stationary', 'low_linear_speed', 'rotation_only') else 0
            self.stages['control'].add(event, category, reason, details, priority=priority)

    def localization(self):
        for line, row in self.rows('localization'):
            clock = self.source_clock(row)
            key = None
            if _finite(row.get('stamp_s')) and type(row.get('generation')) is int:
                key = (clock, row['stamp_s'], _identifier(row.get('session_id')), row['generation'],
                       _identifier(row.get('frame_id')))
            target = (self.feedback_stamps.get(key) or _NO_TARGET) if (
                self.revision is not None or self.request_id is not None) else _NO_TARGET
            event = self.event('localization', line, row, target=target, clock=clock)
            scope = self.selection(event, background=True)
            if scope is None:
                continue
            status = _label(row.get('status')) or 'unknown'
            details = _compact(row, ('stamp_ns', 'source_mono', 'source_clock_s', 'source', 'health',
                                     'session_id', 'generation', 'frame_id', 'map_frame', 'map_revision',
                                     'has_map_pose'))
            context = tuple(details.get(k) for k in ('session_id', 'generation', 'map_frame', 'map_revision'))
            self.stages['localization'].add(event, status, _label(row.get('reason')), details,
                                           priority=int(status != 'PRIOR_ASSOCIATED'), context=context, scope=scope)

    def query_target(self, row):
        job, epoch = row.get('job_id'), row.get('epoch')
        if not self.has_queries or type(job) is not int or job < 0 or type(epoch) is not int:
            return _NO_TARGET
        key = (job, epoch)
        if key not in self.query_targets:
            query = self.metadata(f'planning/queries/{job}.json', required=False)
            target = _Target.read(_object(query.get('request')))
            if query.get('job_id') != job or query.get('epoch') != epoch:
                target = _NO_TARGET
            self.query_targets[key] = target
        return self.query_targets[key]

    def reference(self):
        for line, row in self.rows('reference'):
            kind = _label(row.get('event')) or 'unknown'
            clock = self.source_clock(row, default=True)
            target = _Target.read(_object(row.get('request')))
            request_id = _identifier(row.get('request_id'))
            binding = _identifier(row.get('reference_binding'))
            context = None
            from_query = False
            if target == _NO_TARGET:
                query = self.query_target(row) if clock is not None and clock == self.clock else _NO_TARGET
                raw = _Target.read(row)
                if (query != _NO_TARGET and raw.goal_revision in (None, query.goal_revision) and
                        raw.request_id in (None, query.request_id)):
                    target = query
                    from_query = True
                else:
                    linked = self.requests.get((clock, request_id)) or self.reference_bindings.get((clock, binding))
                    if (linked is not None and raw.goal_revision in (None, linked.goal_revision) and
                            raw.request_id in (None, linked.request_id) and raw.task_id in (None, linked.task_id)):
                        target = linked
                    else:
                        target = raw
                    if target.task_id is None and type(row.get('epoch')) is int:
                        context = row['epoch']
            time_field = 'stamp_s' if _finite(row.get('stamp_s')) else 'as_of'
            event = self.event('reference', line, row, target=target, clock=clock, time_field=time_field)
            scope = self.selection(event, reference_request_only=True)
            if scope is None:
                continue
            reason = _label(row.get('result_reason')) or _label(row.get('reason'))
            details = _compact(row, ('reason', 'source', 'request_id', 'epoch', 'monotonic_s', 'stamp_mono',
                                     'job_id', 'reference_binding', 'scene', 'scene_binding', 'blocked',
                                     'result_status', 'result_reason', 'reference_search_frame',
                                     'elapsed_ms', 'compute_ms'))
            details['start_evidence'] = _compact(_object(row.get('start_evidence')),
                ('status', 'unknown', 'occupied', 'occupied_intersecting_footprint',
                 'unknown_fully_inside_footprint', 'source_stamp_s', 'scene_binding'))
            if from_query:
                details['planning_query_file'] = f"planning/queries/{row['job_id']}.json"
            if kind == 'direct_goal_completed':
                details['goal_observation'] = _compact(_object(row.get('goal_observation')),
                    ('status', 'held_s', 'feedback_stamp_s', 'execution_feedback', 'physical_acceptance'))
            priority = 3 if kind in ('discarded', 'reference_withdrawn') or row.get('blocked') else (
                1 if kind in ('status', 'reference_ready', 'direct_goal_completed') else 0)
            self.stages['reference'].add(event, kind, reason, details, priority=priority, context=context, scope=scope)

    def planning_cycles(self):
        if not (self.root / _FILES['planning_cycles']).is_file() and self.summary.get('planning_record') is None:
            return
        for line, row in self.rows('planning_cycles'):
            trajectory = _object(row.get('trajectory'))
            clock = self.source_clock(_object(trajectory.get('input_binding')), default=True)
            packet = _identifier(row.get('packet_binding'))
            control = self.controls.get((clock, packet))
            target = _Target.read(_object(trajectory.get('request')))
            if control is not None and target == _NO_TARGET:
                target = control.target
            elif control is not None and control.target != target:
                self.gap('planning_control_target_mismatch', _FILES['planning_cycles'], line)
                control = None
            event = self.event('planning_cycles', line, row, target=target, clock=clock)
            if not self.selection(event):
                continue
            timing = _compact(_object(row.get('timing')),
                ('scene_age_s', 'association_age_s', 'feedback_age_s', 'control_started_mono', 'scene_offered_mono'))
            details = dict(_compact(row, ('sequence_id', 'packet_binding', 'scene_binding',
                                          'reference_binding', 'saved_scene')), timing=timing)
            details.update(_compact(trajectory, ('status', 'result_binding', 'reference_binding')))
            if control is not None:
                details['linked_control'] = control.evidence()
            category = 'trajectory' if trajectory else 'scene_without_trajectory' if row.get('scene_binding') else 'no_scene'
            reason = _label(trajectory.get('reason'))
            self.stages['planning_cycles'].add(event, category, reason, details, priority=int(bool(reason)))

    def safety(self):
        for line, row in self.rows('safety'):
            clock = self.source_clock(row)
            binding = _identifier(row.get('proposal_binding'))
            control = self.controls.get((clock, binding))
            target = _Target.read(_object(row.get('request')))
            if control is not None and target == _NO_TARGET:
                target = control.target
            elif control is not None and control.target != target:
                self.gap('safety_control_target_mismatch', _FILES['safety'], line)
                control = None
            if binding and control is None:
                self.gap('safety_proposal_unlinked', _FILES['safety'], line)
            event = self.event('safety', line, row, target=target, clock=clock)
            seq = row.get('sequence_id')
            if type(seq) is int:
                _insert_unique(self.safety_sequences, seq, event)
            if type(row.get('telemetry_dropped')) is int:
                self.safety_drops = max(self.safety_drops, row['telemetry_dropped'])
            scope = self.selection(event, background=True)
            if scope is None:
                continue
            state = _label(row.get('state')) or 'unknown'
            reason = _label(row.get('reason'))
            details = _compact(row, ('sequence_id', 'proposal_binding', 'request_binding', 'scene_binding',
                'as_of', 'grid_snapshot_id', 'grid_layer_binding', 'trajectory_binding', 'trajectory_as_of',
                'controller_reason', 'remaining_validity_s', 'remaining_association_validity_s',
                'decision_started_mono', 'decision_complete_mono', 'scope'))
            details['checked_velocity'] = _velocity(row.get('velocity'))
            details['proposed_velocity'] = _velocity(row.get('proposed_velocity'))
            details['check'] = _compact(_object(row.get('check')), ('status', 'reason', 'checked_samples', 'valid_distance_m'))
            if control is not None:
                details['linked_control'] = control.evidence()
            priority = 2 if reason and reason not in ('no_active_goal', 'controller_no_active_goal') else 0
            self.stages['safety'].add(event, state, reason, details, priority=priority, scope=scope)

    def chassis(self):
        path = _FILES['chassis']
        if self.execution_requested is False:
            if (self.root / path).is_file():
                self.gap('chassis_log_in_observation_run', path)
            return
        if (self.root / path).is_file():
            telemetry_path = 'chassis/telemetry_summary.json'
            telemetry = self.metadata(telemetry_path)
            self.chassis_quality = _compact(telemetry, ('complete', 'finalized', 'written', 'queued', 'error'))
            dropped = _compact(_object(telemetry.get('dropped')), ('wire_target', 'state', 'feedback', 'authorization'))
            self.chassis_quality['dropped'] = dropped
            if telemetry.get('complete') is False:
                self.gap('chassis_telemetry_incomplete', telemetry_path)
        authorizations = {}
        for line, row in self.rows('chassis', required=self.execution_requested is True):
            kind = _label(row.get('kind')) or 'unknown'
            packet = _object(row.get('packet'))
            diag = _object(packet.get('diagnostics'))
            sequence = diag.get('safety_sequence') if kind == 'authorization' else row.get('safety_sequence')
            sequence = sequence if type(sequence) is int else None
            linked = self.safety_sequences.get(sequence)
            clock = _identifier(diag.get('clock_domain'))
            stamp = diag.get('decision_stamp_s')
            if linked is not None and (clock is not None and clock != linked.clock or
                                      _finite(stamp) and stamp != linked.stamp):
                self.gap('chassis_safety_source_mismatch', _FILES['chassis'], line)
                linked = None
                clock, stamp = None, None
            elif sequence is not None and linked is None:
                self.gap('chassis_safety_sequence_unlinked', _FILES['chassis'], line)
            if linked is not None:
                clock, stamp = linked.clock, linked.stamp
            event = _Event(_FILES['chassis'], line, clock, stamp if _finite(stamp) else None,
                           'linked safety.stamp_s' if linked is not None else 'packet.diagnostics.decision_stamp_s',
                           linked.target if linked is not None else _NO_TARGET)
            if kind == 'wire_target' and sequence is None:
                self.gap('wire_target_without_safety_sequence', _FILES['chassis'], line)
            scope = self.selection(event, background=True)
            if scope is None:
                if kind == 'wire_target':
                    self.wire_stops.observe()
                continue
            details = _compact(row, ('mono', 'write_started_mono', 'command_checked_mono',
                'wire_sequence', 'changed', 'safety_reason', 'state', 'arm_revision', 'timestamp_source',
                'device_measurement_stamp_s'))
            if sequence is not None:
                details['safety_sequence'] = sequence
            if linked is not None:
                details['linked_safety'] = linked.evidence()
            reason = _label(row.get('reason'))
            priority = 0
            context = None
            if kind == 'authorization':
                details.update(_compact(packet, ('arm', 'arm_revision', 'allowed', 'expires_mono')))
                if _finite(packet.get('mono')):
                    details['sent_mono'] = packet['mono']
                details['units'] = _velocity(packet.get('units'))
                reason = _label(diag.get('reason'))
                category = ('authorization_allowed' if packet.get('allowed') is True else
                            'authorization_denied' if packet.get('allowed') is False else 'authorization_unknown')
                if sequence is not None:
                    link = {k: details[k] for k in ('mono', 'allowed', 'expires_mono', 'units') if k in details}
                    _insert_unique(authorizations, (event.clock, sequence), dict(file=path, line=line, **link))
            elif kind == 'wire_target':
                reason = _label(row.get('command_reason'))
                units = _velocity(row.get('units'))
                velocity = _velocity(row.get('velocity_mps_rps'))
                details['units'] = units
                if units and len(row['units']) > 2 and type(row['units'][2]) is int:
                    details['wire_mode'] = row['units'][2]
                details['velocity_mps_rps'] = velocity
                primary = units if units is not None else velocity
                category = 'wire_unknown' if primary is None else 'wire_nonzero' if any(primary) else 'wire_zero'
                wire_seq, mono = row.get('wire_sequence'), row.get('mono')
                target = event.target
                write = None
                if (scope == 'selection' and linked is not None and event.clock and event.stamp is not None and
                        target.goal_revision is not None and (target.request_id or target.task_id) and
                        units is not None and (velocity is None or any(units) == any(velocity)) and
                        type(wire_seq) is int and wire_seq > 0 and _finite(mono)):
                    write = _WireWrite(event, wire_seq, sequence, mono, any(units))
                self.wire_stops.observe(write, reason)
                priority = (3 if reason in ('authorization_expired', 'authorization_missing', 'authorization_invalid_expiry')
                            else 2 if category == 'wire_zero' and reason not in ('operator_disarmed', 'shutdown') else 1)
                authorization = authorizations.get((event.clock, sequence))
                if authorization is not None and _finite(authorization.get('mono')) and _finite(row.get('mono')) and (
                        authorization['mono'] <= row['mono']):
                    details['linked_authorization'] = authorization
            elif kind == 'feedback':
                category = 'chassis_feedback'
                feedback = _object(row.get('feedback'))
                details.update(_compact(feedback, ('mode_raw', 'checksum_verified', 'candidate_checksum_matches',
                                                   'execution_feedback')))
                details['velocity_mps_rps'] = _velocity(feedback.get('velocity_mps_rps'))
                details['joystick_mps_rps'] = _velocity(feedback.get('joystick_mps_rps'))
                joystick = details['joystick_mps_rps']
                context = 'joystick_input' if joystick is not None and any(joystick) else None
            else:
                category = kind
                context = _label(row.get('state'))
            self.stages['chassis'].add(event, category, reason, details, priority=priority, context=context,
                                       scope=scope)
        self.wire_stops.finish()

    @property
    def execution_requested(self):
        value = _object(self.manifest.get('interactive')).get('execution_requested')
        return value if type(value) is bool else None

    def report(self):
        self.control()
        self.localization()
        self.safety()
        self.planning_cycles()
        self.reference()
        self.chassis()
        if self.execution_requested is False:
            self.gap('execution_not_requested', 'run.json')
        if self.safety_drops:
            self.gap('safety_telemetry_dropped', _FILES['safety'])
        if _object(self.summary.get('planning_record')).get('complete') is False:
            self.gap('planning_record_incomplete', 'summary.json')
        if self.filtered and not self.stages['chassis'].selected and self.stages['chassis'].rows:
            self.gap('no_chassis_rows_linked_to_selection', _FILES['chassis'])
        if len(self.clocks) > 1:
            self.gap('multiple_source_clock_domains', 'run.json')
        context = dict(_compact(self.manifest, ('source', 'clock_domain', 'termination')),
                       execution_requested=self.execution_requested,
                       **_compact(self.summary, ('success', 'error', 'scope', 'last_environment_fault')))
        for key, fields in (
            ('association_delivery', ('received', 'used', 'rejected')),
            ('static_support_counts', ('active', 'association_unavailable')),
            ('map_scheduling', ('published', 'invalidated', 'faults', 'discarded')),
            ('planning_record', ('complete', 'written', 'dropped', 'safety_scenes_dropped', 'error')),
        ):
            context[key] = _compact(_object(self.summary.get(key)), fields)
        context['static_navigation'] = _compact(_object(self.manifest.get('static_navigation')),
                                                ('snapshot_id', 'time_policy'))
        context['safety_telemetry_dropped_max'] = self.safety_drops
        context['chassis_telemetry'] = self.chassis_quality
        stages = {name: stage.report(self.limit) for name, stage in self.stages.items()}
        stages['chassis'].update(zero_wire_segments=self.wire_stops.longest,
            omitted_zero_wire_segments=self.wire_stops.total - len(self.wire_stops.longest),
            zero_wire_max_gap_s=_MAX_WIRE_GAP_S)
        return dict(
            run_dir=str(self.root),
            selection=dict(start=self.start, end=self.end, revision=self.revision,
                           request_id=self.request_id, clock_domains=sorted(self.clocks),
                           low_linear_speed_mps=_LOW_SPEED_MPS),
            run_context=context,
            stages=stages,
            gaps=[dict(kind=kind, file=file, count=count, first_line=self.gap_examples.get((kind, file)))
                  for (kind, file), count in sorted(self.gaps.items())],
            notes=[
                '筛选端点包含在内。源时间采用各记录显式的 stamp_s 或 as_of，证据列出实际字段。主机单调时间单独保留。',
                '定位按控制反馈的同域、同戳和定位会话身份关联，串口按独立安全序号关联。同窗背景项标为 source_window_context，只有请求标识的参考记录标为 request_id_only。',
                '同类记录按目标与时钟汇总，首末行与时间范围可能跨过重复发生的间隔。',
                'DWA 速度是控制提议，独立安全结果是复核。wire_target 记录串口写入，车辆状态另看底盘反馈和定位。',
                '零速写入段按同一目标的连续写入序号和主机单调时间计算。段长从首条量到末条，车辆是否停住需结合反馈判断。',
                'run_context 汇总整次运行。参考路径、人工驾驶观察和定位到达条件各有独立证据。',
                '诊断读取运行日志与小型元数据。超长行、日志缺失或丢包会限制诊断结论。',
            ],
        )


def analyze_run(run_dir: Path, *, start: float | None = None, end: float | None = None,
                revision: int | None = None, request_id: str | None = None, limit: int = 12) -> dict:
    """Summarize recorded stages using inclusive absolute source timestamps."""
    if (start is not None and not _finite(start)) or (end is not None and not _finite(end)):
        raise ValueError('start and end must be finite absolute source seconds')
    if start is not None and end is not None and start > end:
        raise ValueError('start must be at or before end')
    if revision is not None and (type(revision) is not int or revision < 0):
        raise ValueError('revision must be a nonnegative integer')
    if request_id is not None and _identifier(request_id) != request_id:
        raise ValueError('request_id must be a nonempty request identifier of at most 240 characters')
    if type(limit) is not int or limit < 1:
        raise ValueError('limit must be a positive integer')
    root = Path(run_dir).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise ValueError('run_dir must be a directory')
    if (root / 'run').is_dir() and not (root / 'control.jsonl').is_file():
        root = root / 'run'
    return _Review(root, start, end, revision, request_id, limit).report()
