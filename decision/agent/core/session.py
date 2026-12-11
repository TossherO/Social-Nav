"""One task record, tool dispatch, user events and model context."""
import copy
import math
from time import perf_counter
import uuid
from .memory import EvidenceMemory
from .tasks import EXACT_POINT_TOLERANCE_M, TaskGoals, angle_error, goal_requires_heading, inside, next_unfinished_goal, user_quoted
from .conversation import Conversation
from .keyframes import Keyframes
from .trajectory import Trajectory
from .route import route_replacement_evidence
from .monitor import TaskMonitor
from .completion import elevator_departure_evidence, same_pose, stage_evidence
from . import assisted_passage
from .elevator_links import LIVE_ELEVATOR_DEPARTURES
from .context import robot_context
from .model_projection import ModelReferenceNames
from .store import encode
from ..adapters.shadow import observation_rgb_key
from ..passage_site import RIDGE_ID, passage_sites, passage_waiting_area, passage_waiting_pose
from ..tools.framework import FOLLOW_RESTART_TOOLS, TOOL_SPECS, follow_supervision_active, validate_call
from ..tools.navigation import NavigationSkill, spatial_context
from ..tools.spatial import SpatialView, ReferenceMap, spatial_source_binding, layer_binding, static_sightline
from perception.environment.context import fingerprint

TERMINAL = {'succeeded', 'partial', 'failed', 'cancelled'}
CANDIDATE_POSITION_TOLERANCE_M = .05
CANDIDATE_YAW_TOLERANCE_RAD = .05


class AgentSession:
    def __init__(self, instruction, catalog, navigation, store, *, use_memory=True, floor_catalogs=None):
        self.store, self.navigation = store, navigation
        self.model_reference_names = ModelReferenceNames()
        self.elevator = None
        self._pending_model_review = None
        self.memory = EvidenceMemory() if use_memory else None
        self.observation = None
        self.follow_reference = None
        self.saved_follow_references = {}
        self.follow_preview_stage = None
        self.follow_reference_reuse_unsupported = False
        self.follow_loss = None
        self.spatial_view = None
        self.reference_map = None
        self.reference_catalog = catalog
        self.trajectory = Trajectory()
        self.requested_bounds = None
        self.requested_static_crop = False
        self.candidate_checks = []
        self.candidate_source = None
        self.candidate_space = None
        self.route_preview = None
        self._static_guide_cache = {}
        self.input_status = dict(rgb='not_provided',maps='not_provided')
        self._applying_context = None
        self.presented_completion = None
        self.seating_pending = None
        self.seating_active = None
        self._revalidated_view = None
        self.environment_epoch=0
        task_id = uuid.uuid4().hex
        self.catalog = catalog.bind_start(navigation.snapshot(), task_id)
        self.keyframes = Keyframes(store,task_id)
        if hasattr(navigation, 'catalog'):
            navigation.catalog = self.catalog
        if floor_catalogs is not None:
            if navigation.scope not in ('manual','live'):raise ValueError('Cross-floor task catalogs require a live runtime')
            floor_catalogs=dict(floor_catalogs)
            floor_catalogs[self.catalog.value['floor_id']]=self.catalog
        self.task_goals = TaskGoals(self.catalog, floor_catalogs=floor_catalogs, live_elevator=navigation.scope=='live',
                                    assisted_passage_enabled=navigation.scope in ('manual', 'live'),
                                    follow_passage_enabled=self._follow_passage_enabled())
        self.monitor = TaskMonitor(self.catalog)
        self.conversation = self._new_conversation(instruction)
        self.state = dict(task_id=task_id, revision=1, instruction=instruction, status='ready', reason=None,
                          scope=navigation.scope, history=[], clarifications=[], completed_revisions=[], waiting_binding=None,
                          stop_target=None, pending_instruction=None, task_start=copy.deepcopy(self.catalog.places.get('mission_start')),
                          initial_floor=self.catalog.value.get('floor_id'),catalog_fingerprint=self.catalog.fingerprint, assistant_text=None)
        self.skill = NavigationSkill(navigation, self.catalog, task_id, self._save)
        self.registry = {name: getattr(self, name) for name in TOOL_SPECS}
        self._save('task_created')

    def _save(self, kind, value=None):
        self.state['navigation'] = copy.deepcopy(self.skill.record)
        self.state['evidence_memory'] = [] if self.memory is None else self.memory.snapshot()
        self.state['task_goals'] = self.task_goals.snapshot()
        self.state['task_monitor'] = self.monitor.snapshot()
        self.state['follow_reference'] = copy.deepcopy(self.follow_reference)
        self.state['saved_follow_references'] = copy.deepcopy(list(self.saved_follow_references.values()))
        self.state['follow_loss'] = copy.deepcopy(self.follow_loss)
        self.state['spatial_view'] = None if self.spatial_view is None else copy.deepcopy(self.spatial_view.record)
        self.state['conversation'] = self.conversation.snapshot()
        self.state['candidate_checks'] = copy.deepcopy(self.candidate_checks)
        self.state['route_preview'] = copy.deepcopy(self.route_preview)
        self.store.save(self.state, kind, {} if value is None else value)

    def rebind_manual_floor(self, catalog, navigation, transition):
        """Move an existing task to an independently localized floor.

        The transition owner must invalidate in-flight model work before this
        operation. Nothing here launches a runtime or moves the wheelchair.
        """
        from .elevator_transition import ElevatorTransition
        if not isinstance(transition,ElevatorTransition):
            raise ValueError('A recorded elevator transition is required')
        proof=transition.snapshot()
        if (self.navigation.scope not in ('manual','live') or navigation.scope!=self.navigation.scope or
                self.skill.record['handle'] is not None or navigation.handle is not None or
                proof['status']!='completed' or proof['observations'] or proof['task_id']!=self.state['task_id'] or
                proof['from_floor']!=self.catalog.value.get('floor_id') or
                proof['to_floor']!=catalog.value.get('floor_id') or
                proof['destination_map_id']!=catalog.value.get('localization_map_id')):
            raise ValueError('Floor transition does not match the current task and target catalog')
        stage=self.task_goals.current(proof['goal_id'])
        requirement=stage['requirement']
        if (requirement.get('stage_type')!='elevator' or requirement.get('to_floor')!=proof['to_floor'] or
                requirement.get('floor_id')!=proof['from_floor']):
            raise ValueError('Current task stage is not the matching elevator transition')
        state=navigation.tick()
        if navigation.scope=='live' and (state.get('chassis_state')!='disarmed' or
                                         state.get('chassis_status_fresh') is not True):
            raise ValueError('The destination chassis must be disarmed before switching floors')
        binding=state.get('map_binding') or {}
        mapped=(navigation.value.get('control') or {}).get('agent_mapped_pose') or {}
        association=proof['association']
        if (state.get('input_stale') or state.get('localization_status')!='valid' or
                state.get('origin_pose') is None or state.get('origin_frame_id')!=catalog.value['frame_id'] or
                binding.get('valid') is not True or binding.get('map_id')!=proof['destination_map_id'] or
                association.get('valid') is not True or association.get('map_id')!=proof['destination_map_id'] or
                association.get('map_frame')!=catalog.value['frame_id'] or
                association.get('association_session')!=binding.get('association_session') or
                association.get('association_generation')!=binding.get('association_generation') or
                mapped.get('source')!='current_localization_and_scene_association' or
                type(mapped.get('association_stamp_s')) not in (int,float) or
                not math.isfinite(mapped['association_stamp_s']) or
                mapped['association_stamp_s']<association.get('measurement_stamp_s',float('inf')) or
                mapped.get('local_identity')!=[association.get(k) for k in ('local_session_id','local_generation','local_frame')] or
                mapped.get('map_binding')!=binding):
            raise ValueError('Destination runtime does not match the transition localization evidence')
        # Loading the grid also verifies the static-map and semantic-catalog identity.
        navigation.reference_grid()
        previous=dict(floor_id=self.catalog.value['floor_id'],catalog_fingerprint=self.catalog.fingerprint,
                      navigation=copy.deepcopy(self.skill.record))
        stage['destination_localization'] = proof
        self.navigation,self.catalog,self.reference_catalog=navigation,catalog,catalog
        self.environment_epoch=state.get('environment_epoch',0)
        navigation.catalog=catalog
        self.task_goals.catalog=catalog
        self.task_goals.floor_catalogs[catalog.value['floor_id']]=catalog
        self.monitor=TaskMonitor(catalog)
        self.skill=NavigationSkill(navigation,catalog,self.state['task_id'],self._save)
        self.observation=self.spatial_view=self.reference_map=None
        self.follow_reference = self.follow_loss = None
        self.saved_follow_references.clear()
        self.follow_preview_stage = None
        self.follow_reference_reuse_unsupported = False
        self.requested_bounds=None;self.requested_static_crop=False
        self.route_preview=None;self.candidate_checks=[];self.candidate_source=self.candidate_space=None
        self.trajectory=Trajectory()
        if self.memory is not None:self.memory.invalidate(**spatial_context(state))
        self.input_status=dict(rgb='not_provided',maps='not_provided')
        self.state['catalog_fingerprint']=catalog.fingerprint
        self.conversation.introduction[1]=dict(role='user',content=encode(
            dict(source='initial_map_catalog',catalog=catalog.prompt())))
        self.conversation.notice('floor_changed',from_floor=proof['from_floor'],to_floor=proof['to_floor'],
                                 evidence=proof,previous_navigation=previous['navigation'])
        self.monitor.watch(proof['goal_id'], requirement['description'])
        self._save('manual_floor_rebound',dict(previous=previous,transition=proof))
        return dict(status='rebound',floor_id=proof['to_floor'],task_id=self.state['task_id'])

    def _new_conversation(self,instruction):
        dialogue=Conversation(instruction,self.catalog.prompt(),self.store.event)
        floors=self.task_goals.floor_catalogs
        if len(floors)>1:
            dialogue.introduction.append(dict(role='user',content=encode(dict(
                source='cross_floor_catalogs',catalogs={floor:catalog.prompt() for floor,catalog in floors.items()}))))
        return dialogue

    def _history(self, kind, value):
        self.state['history'].append(dict(kind=kind, value=copy.deepcopy(value), revision=self.state['revision']))
        self.state['history'] = self.state['history'][-24:]

    def record_elevator_observation(self, judgment, evidence, retain_observation):
        if not self.state.get('elevator_active') or not self._applying_context:
            return dict(status='refused',reason='elevator_monitor_context_required')
        return self.elevator.observe(judgment,evidence,retain_observation)

    def pause_map_localization(self, goal_id):
        if self.task_goals.current(goal_id).get('destination_localization'):
            return dict(status='refused',reason='destination_localization_already_available')
        if self.elevator is None:
            return dict(status='refused',reason='cross_floor_equipment_unavailable')
        result=self.elevator.start(self,goal_id)
        self.observation=self.spatial_view=None
        self._clear_candidates()
        self.state.update(status='waiting_monitor',elevator_active=True)
        return result

    def restart_map_localization(self,pose,evidence):
        if not self.state.get('elevator_active') or not self._applying_context:
            return dict(status='refused',reason='destination_scan_required')
        return self.elevator.restart(self,pose,evidence)

    def context(self):
        stage = next_unfinished_goal(self.task_goals.goals)
        navigation=self.navigation.snapshot()
        value = dict(task_id=self.state['task_id'], revision=self.state['revision'],
                     current_stage=None if stage is None else stage['binding'],
                     handle=copy.deepcopy(self.skill.record['handle']),
                     follow_reference_id=None if self.follow_reference is None else self.follow_reference['reference_id'],
                     **spatial_context(navigation))
        if self.saved_follow_references:
            value['saved_follow_references'] = list(self.saved_follow_references)
        if navigation.get('environment_epoch'):value['environment_epoch']=navigation['environment_epoch']
        if self.skill.record['status']=='blocked' and self.skill.record.get('blockage'):
            blockage=self.skill.record['blockage']
            value['navigation_blockage']=(blockage['kind'],blockage.get('route_index'),
                                         blockage.get('episode'),blockage.get('first_source_stamp_s'),blockage.get('current'))
        if self.skill.record['association_epoch']:value['association_epoch']=self.skill.record['association_epoch']
        if self.observation is not None:
            r = self.observation.record
            value.update(observation_id=r['observation_id'], observation_binding=r['input_fingerprint'], source_stamp_s=r['stamp_s'])
            value['input_view_binding'] = fingerprint(self.observation.prompt())
        if self.spatial_view is not None:
            self.spatial_view.verify()
            value['spatial_view_id'] = self.spatial_view.record['view_id']
        value['reference_map_id'] = None if self.reference_map is None else self.reference_map.record['reference_map_id']
        value['task_requirements'] = fingerprint([g['requirement'] for g in self.task_goals.goals])
        value['candidate_checks'] = fingerprint(self.candidate_checks)
        value['route_preview'] = fingerprint(self.route_preview)
        value['conversation_revision'] = self.conversation.revision
        value['completion_offer'] = self.presented_completion
        if self.skill.record['stage_type']=='follow':
            follow=self.navigation.snapshot().get('follow_status') or {}
            value['follow_target_identity']=copy.deepcopy(follow.get('target_identity'))
            value['follow_target_generation']=follow.get('target_generation')
        if (self.monitor.settings or {}).get('continuous_region_id') is not None:
            value['conditional_review_epoch']=self.monitor.region_epoch
            if self.monitor.review_phase=='reviewing':value['conditional_review_cycle']=True
        if self.state.get('elevator_active'):
            frame=self.elevator.frame or {}
            value['ride_input']=(self.elevator.transition.status,(frame.get('record') or {}).get('stamp_s'),
                                 (frame.get('scan_record') or {}).get('stamp_s'))
        return value

    def valid_context(self, context, *, tool=None):
        actual=self.context()
        if (not context or self.state['status'] != 'ready' or self.skill.record['context_lost']
                or self.skill.record['association_waiting']):
            return False
        if self.state.get('elevator_active'):
            return context==actual and self.elevator.frame is not None
        current = self.navigation.snapshot()
        if not self.skill.record['connected'] or current.get('input_stale') or current.get('environment_fault'):
            return False
        original_blockage=context.get('navigation_blockage')
        if tool=='cancel_navigation' and original_blockage and original_blockage[-1] is True:
            current_blockage=actual.get('navigation_blockage')
            if (not current_blockage or original_blockage[2] is None or original_blockage[:3]!=current_blockage[:3] or
                    not self.skill.blockage_matches_feedback(self.skill.record['blockage'],current)):
                return False
            # Evidence in the same episode may lose currentness while the model
            # decides to withdraw this call. Every other context field must match.
            actual['navigation_blockage']=original_blockage
        if context!=actual:
            return False
        stamp=context.get('source_stamp_s')
        if stamp is not None and (type(stamp) not in (int,float) or not math.isfinite(stamp) or
                                  stamp > current['stamp_s']):
            return False
        return current.get('localization_status', 'valid') == 'valid'

    def _current_rgb_context(self, context, observation, state):
        if observation is None or not self.valid_context(context):
            return False
        rgb = observation.record['rgb']
        stamp = rgb.get('stamp_s')
        now = state.get('stamp_s')
        return (rgb.get('status') == 'valid' and observation.record['clock_domain'] == state.get('clock_domain') and
                type(stamp) in (int, float) and type(now) in (int, float) and 0 <= now-stamp)

    def revalidate_spatial(self, call, context, *, _timing=None):
        """Apply geometry tools to a fresh view, retaining the model's original view ID."""
        import numpy as np
        tool, args = call['tool'], call['arguments']
        goal = None
        if tool != 'check_candidate':
            try:
                goal = self.task_goals.current(args['goal_id'])['requirement']
            except ValueError:
                return dict(status='refused',reason='goal_is_not_current')
            if goal.get('stage_type','navigation') != 'navigation':
                return dict(status='refused',reason='current_stage_does_not_support_navigation',
                            stage_type=goal['stage_type'])
            expected = 'navigate_route' if goal['kind'] in ('route','sequence') else 'navigate'
            if tool != expected:
                return dict(status='refused',reason='wrong_navigation_tool',expected_tool=expected,
                            goal_kind=goal['kind'])
            if tool == 'navigate_route' and (self.navigation.scope not in ('live','manual','simulation') or
                    not callable(getattr(self.navigation,'start_route',None))):
                return dict(status='refused',reason='route_execution_not_supported_by_adapter')
        old = self.spatial_view
        if old is None or args['view_id'] != old.record['view_id']:
            return dict(status='refused',reason='model_view_not_current')
        if not self.valid_context(context):
            return dict(status='refused',reason='model_input_context_unavailable')
        self.prepare_current_images()
        current, view = self.navigation.snapshot(), self.spatial_view
        if (view is None or spatial_context(current) != {k:context.get(k) for k in ('clock_domain','local_identity','map_binding')}
                or current.get('input_stale') or current.get('localization_status','valid')!='valid'
                or view.record.get('source_stamp_s') is None or not view.current(current['stamp_s'])):
            return dict(status='refused',reason='fresh_navigation_view_unavailable')
        if goal is not None:
            before, after = old.record.get('pose'), view.record.get('pose')
            if before is None or after is None:
                return dict(status='refused',reason='fresh_navigation_view_unavailable')
            if (np.shape(before)!=(3,) or np.shape(after)!=(3,) or not np.isfinite(before).all()
                    or not np.isfinite(after).all() or np.linalg.norm(np.asarray(before[:2])-after[:2])>.3
                    or abs((before[2]-after[2]+math.pi)%(2*math.pi)-math.pi)>.4):
                return dict(status='refused',reason='robot_pose_changed_since_model_input')
        audit=dict(model_view_id=old.record['view_id'],model_source_stamp_s=old.record['source_stamp_s'],
                   checked_view_id=view.record['view_id'],checked_source_stamp_s=view.record['source_stamp_s'])
        if tool=='navigate':
            audit.update(visual_preference_not_verified=bool(goal.get('visual_preferences')),
                         visual_conditions_not_verified=bool(goal.get('semantic_conditions') or goal.get('facing')))
        event={'navigate':'navigation','navigate_route':'route','check_candidate':'candidate'}[tool]
        self.store.event(event+'_revalidation',audit)
        self._revalidated_view=(audit['model_view_id'],audit['checked_view_id'])
        try:
            result=self.call(tool,_context=context,_timing=_timing,**args)
        finally:
            self._revalidated_view=None
        result['revalidation']=audit
        return result

    revalidate_navigation = revalidate_spatial
    revalidate_route = revalidate_spatial
    revalidate_candidate = revalidate_spatial

    def _invoke_tool(self, tool_name, arguments, timing):
        if timing is not None:
            timing['tool_invoked_s'] = perf_counter()
        try:
            return self.registry[tool_name](**arguments)
        finally:
            if timing is not None:
                timing['tool_returned_s'] = perf_counter()

    def call(self, tool_name, *, _context=None, _timing=None, **arguments):
        call = validate_call(dict(tool=tool_name, arguments=arguments))
        if self.state['status'] != 'ready':
            raise ValueError('Task is not ready for another model action')
        if self.skill.record['association_waiting']:
            return dict(status='unavailable',reason='waiting_for_map_association')
        if self.state.get('elevator_active'):
            if tool_name not in ('record_elevator_observation','restart_map_localization','set_navigation_monitor',
                                 'ask_user','wait_for_event'):
                return dict(status='refused',reason='map_localization_paused',
                            expected=self.elevator.transition.status)
            if not _context or not self.valid_context(_context):
                return dict(status='refused',reason='ride_observation_superseded')
            self._applying_context=_context
            try:
                return self._invoke_tool(tool_name,arguments,_timing)
            except (OSError,EOFError,ValueError,KeyError) as error:
                return dict(status='refused',reason=str(error)[:240])
            finally:self._applying_context=None
        self.store.event('tool_intent', call)
        self._applying_context = _context
        try:
            if (_context is not None and tool_name in FOLLOW_RESTART_TOOLS and
                    follow_supervision_active(self.skill.record)):
                value=dict(status='refused',reason='local_follow_owns_recovery',
                           follow_phase=self.skill.follow_phase, guidance='继续监控同一次跟随。用 wait_for_event 等待更新。')
            else:
                value = self._invoke_tool(tool_name,arguments,_timing)
        except (OSError, EOFError, ValueError, KeyError) as error:
            value = dict(status='unavailable', error_type=type(error).__name__,
                         reason=str(error)[:240] if isinstance(error, ValueError) else type(error).__name__,
                         automatically_retried=False)
        finally:
            self._applying_context = None
        if self.follow_preview_stage is not None and tool_name not in (
                'observe_scene', 'wait_for_event', 'select_follow_target'):
            self.follow_preview_stage = None
        if tool_name == 'check_candidate' and value.get('status') == 'available':
            self._remember_candidate(value)
        if tool_name == 'navigate_route' and value.get('status') == 'refused' and value.get('diagnostics'):
            preview_view=arguments['view_id']
            if self._revalidated_view is not None and preview_view==self._revalidated_view[0]:
                preview_view=self._revalidated_view[1]
            self.route_preview = dict(waypoints=copy.deepcopy(arguments['waypoints']),
                goal_id=arguments['goal_id'],view_id=preview_view,
                source_binding=self.spatial_view.record['input_source_binding'],
                diagnostics=copy.deepcopy(value['diagnostics']))
        if tool_name != 'record_task' or value.get('status') != 'recorded':
            self._history('tool', dict(call=call, result=value))
        self._save('tool_result', dict(call=call, value=value))
        return value

    def _remember_candidate(self, result):
        view = self.spatial_view.record
        source = view['input_source_binding']
        if self.candidate_source != source:
            raise ValueError('Candidate source changed before recording')
        camera = result['camera_view']
        entry = dict(pose=copy.deepcopy(result['pose']),view_id=result['view_id'],source_stamp_s=view['source_stamp_s'],
                     source_binding=source,historical_only=False,first_source_stamp_s=view['source_stamp_s'],
                     static_footprint=result['static_footprint']['status'],local_footprint=result['local_footprint']['status'],
                     camera_status=camera['status'],camera_xy_m=copy.deepcopy(camera.get('camera_xy_m')),
                     point_ids=sorted(result['point_ids']),points=copy.deepcopy(camera.get('points',[])),
                     static_sightline_checked=camera.get('static_sightline_checked',False),
                     occlusion_checked=camera.get('occlusion_checked',False),
                     actual_visibility_verified=camera.get('actual_visibility_verified',False),checks=1,checks_on_source=1)
        semantics = ('point_ids','static_footprint','local_footprint','camera_status','static_sightline_checked')

        def point_visibility(points):
            by_point = {}
            for point in points:
                sightline = point.get('static_sightline',{})
                by_point[point['point_id']] = (point['in_horizontal_fov'],sightline.get('status'),
                    sightline.get('endpoint_status'),sightline.get('first_unknown_distance_m') is not None)
            return by_point

        visibility = point_visibility(entry['points'])
        for index in range(len(self.candidate_checks)-1,-1,-1):
            old = self.candidate_checks[index]
            if len(old['pose']) != len(entry['pose']) or any(old.get(key) != entry[key] for key in semantics):
                continue
            if visibility != point_visibility(old['points']):
                continue
            if math.dist(old['pose'][:2],entry['pose'][:2]) > CANDIDATE_POSITION_TOLERANCE_M:
                continue
            if len(entry['pose']) == 3 and angle_error(old['pose'][2],entry['pose'][2]) > CANDIDATE_YAW_TOLERANCE_RAD:
                continue
            # A new measurement supplies all current evidence. Only counts and
            # the first measurement time can carry across source bindings.
            self.candidate_checks.pop(index)
            entry['checks'] = old['checks']+1
            entry['first_source_stamp_s'] = old['first_source_stamp_s']
            if old['source_binding'] == source:
                entry['checks_on_source'] = old['checks_on_source']+1
            break
        self.candidate_checks = (self.candidate_checks+[entry])[-8:]

    def _clear_candidates(self):
        self.candidate_checks = []
        self.candidate_source = self.candidate_space = None
        self.route_preview = None

    def complete_subtask(self, goal_id, evidence):
        goal = self.task_goals.current(goal_id)
        context = self._applying_context
        if not evidence.strip() or not context or not self.valid_context(context):
            return dict(status='refused',reason='current_decision_context_required')
        facts, proof = stage_evidence(self,goal,presented_seating_rgb=bool(context.get('completion_offer')))
        if not context.get('completion_offer') or facts['missing']:
            return dict(status='unproven',missing=facts['missing'],reason='completion_evidence_unavailable')
        if context['completion_offer'] != self._offer_identity(goal,proof,facts):
            return dict(status='unproven',reason='completion_evidence_changed')
        stage_type=goal['requirement'].get('stage_type')
        if stage_type=='seating' and (
                facts['rgb']['input_fingerprint']!=context.get('observation_binding') or
                not self._current_rgb_context(context,self.observation,self.navigation.snapshot())):
            return dict(status='unproven',reason='current_post_stop_rgb_required')
        if stage_type=='follow':
            outcome = self.finish_local_task(goal_id,context.get('observation_id'),evidence)
            if outcome['status']=='stopping' and self.skill.record.get('pending_completion'):
                self.skill.record['pending_completion']['agent_decision'] = evidence.strip()
                if facts.get('completion_region') is not None:
                    self.skill.record['pending_completion']['semantic']['completion_region']=copy.deepcopy(facts['completion_region'])
                self.monitor.note_review(goal_id,'satisfied',evidence.strip(),source_stamp_s=facts['rgb']['source_stamp_s'])
            return outcome
        semantic = dict(source='agent_decision',evidence=evidence.strip(),rgb=facts.get('rgb'),map_view=facts.get('map_view'))
        self.monitor.note_review(goal_id,'satisfied',evidence.strip(),source_stamp_s=facts['measurement_stamp_s'])
        checks=dict(facts.get('checks',{}))
        checks.update({k:copy.deepcopy(facts[k]) for k in ('measured_pose','measurement_stamp_s','distance_to_selected_m',
                      'yaw_error_rad','table_selection','destination_association','completion_region',
                      'seating_stop_since_s') if k in facts})
        self._complete_stage(goal_id,proof,checks,semantic)
        return self._close_after_decision(goal_id,evidence.strip())

    def _offer_identity(self, goal, proof, facts):
        offer = dict(binding=goal['binding'],selected=(goal.get('selected') or {}).get('handle'),
                                proof_handle=proof.get('handle'),arrival_stamp=proof.get('stamp_s') if proof.get('handle') else None,
                                association=proof.get('association'))
        if goal['requirement'].get('stage_type')=='seating':
            offer.update(rgb=facts['rgb']['input_fingerprint'], seating_stop_since_s=facts.get('seating_stop_since_s'))
        return fingerprint(offer)

    def _close_after_decision(self, goal_id, evidence):
        self.presented_completion = None
        if self.state.get('pending_continue'):
            return dict(status='completed',goal_id=goal_id,task_status='waiting_user')
        if self.task_goals.resolved():
            result = self.finish_task('succeeded',evidence)
            if result['status'] not in ('succeeded','partial'):
                self.state.update(status='waiting_navigation',reason='awaiting_final_stop')
                self._save('awaiting_final_stop')
            return dict(status='completed',goal_id=goal_id,task_status=self.state['status'])
        return dict(status='completed',goal_id=goal_id,task_status='ready')

    def _complete_stage(self, goal_id, proof, checks, semantic):
        """Retain completion evidence, then discard only stage-scoped working state."""
        goal = self.task_goals.current(goal_id)
        if goal['requirement'].get('stage_type')=='seating':
            from .seating import cancel_selection
            cancel_selection(self)
        semantic=copy.deepcopy(semantic)
        if self.monitor.last_review is not None:
            semantic['agent_task_review']=copy.deepcopy(self.monitor.last_review)
        if (self.navigation.scope=='manual' and goal['requirement'].get('stage_type','navigation') in ('navigation','seating') and
                proof.get('handle') is not None):
            self.navigation.release_target(proof['handle'])
        self.task_goals.complete(goal_id, proof, checks, semantic)
        self.monitor = TaskMonitor(self.catalog)
        if goal['requirement'].get('stage_type') == 'follow':
            self.follow_reference = None
            self.follow_loss = None
        self.observation = self.spatial_view = None
        self.requested_bounds = None
        self.requested_static_crop = False
        self._clear_candidates()
        if goal['requirement'].get('wait_after'):
            self._wait_for_continue(goal['requirement']['wait_after'],after_goal=goal_id)
        else:
            self._enter_current_stage()

    def _enter_current_stage(self):
        stage = next_unfinished_goal(self.task_goals.goals)
        if stage is not None:
            state = self.navigation.snapshot()
            stage['entered'] = dict(stamp_s=state['stamp_s'], clock_domain=state['clock_domain'])
            requirement=stage['requirement']
            focus = requirement['description']
            options = self.task_goals.monitor_for(requirement)
            triggers = {key:value for key,value in options.items() if key != 'focus' and value != []}
            if triggers:
                self.monitor.configure(requirement['goal_id'],options.get('focus',focus),**triggers)
            else:
                self.monitor.watch(requirement['goal_id'],options.get('focus',focus))
            if requirement.get('stage_type') == 'assisted_passage':
                assisted_passage.start(self, stage)

    def _sync_candidates(self, inputs):
        source = spatial_source_binding(inputs)
        space = fingerprint(dict(context=spatial_context(self.navigation.snapshot()),
                                 global_binding=layer_binding(inputs['global_grid'])))
        if self.candidate_space is not None and self.candidate_space != space:
            self.candidate_checks = []
            self.route_preview = None
        elif self.candidate_source is not None and self.candidate_source != source:
            for entry in self.candidate_checks:
                entry['historical_only'] = True
            self.route_preview = None
        self.candidate_space, self.candidate_source = space, source
        return source

    def _candidate_preview(self):
        if self.candidate_checks and not self.candidate_checks[-1]['historical_only']:
            return self.candidate_checks[-1]
        return None

    def lookup_places(self, name, floor_id=None):
        fields = ('place_id', 'name', 'aliases', 'pose', 'reference', 'status')
        catalog=self.catalog if floor_id is None else self.task_goals.floor_catalogs.get(floor_id)
        if catalog is None:return dict(status='unavailable',reason='unknown_floor')
        annotations = catalog.annotations()
        def matches(item, key):
            return not name or name in [item[key],item.get('name'),*item.get('aliases',[])]
        return dict(status='available',floor_id=catalog.value.get('floor_id'),places=[{k:p[k] for k in fields if k in p} for p in catalog.lookup(name)],
                    regions=[r for r in annotations['regions'] if matches(r,'region_id')])

    def record_task(self, goals):
        if self.skill.record['handle'] is not None:
            return dict(status='refused', reason='active_navigation')
        self.task_goals.follow_passage_enabled = self._follow_passage_enabled()
        self.task_goals.record(goals,user_messages=self._user_messages())
        self.conversation.begin_execution(self.task_goals.execution_plan(),
                                          self.state['clarifications'])
        self.state['history'].clear()
        if self.memory is not None:
            self.memory = EvidenceMemory()
        self.observation = self.spatial_view = self.requested_bounds = None
        self.requested_static_crop = False
        self._clear_candidates()
        self._enter_current_stage()
        return dict(status='recorded', goals=self.task_goals.snapshot(),
                    original_instruction=self.state['instruction'], automatically_executed=False)

    def _follow_passage_enabled(self):
        return self.navigation.scope == 'live' and getattr(self.navigation, 'follow_passage_enabled', False) is True

    def query_map(self, bounds=None):
        self.catalog.require_complete()
        inputs = self.navigation.spatial_inputs()
        result = self._build_map(inputs,bounds,static_crop=True)
        self.requested_bounds = copy.deepcopy(bounds)
        self.requested_static_crop = True
        return result

    def check_candidate(self, pose, view_id, point_ids=None):
        import math
        import numpy as np
        from navigation.planning.footprint import footprint_status, footprint_details, goal_obstruction, polygon_status
        from navigation.planning.inputs import load_config
        from navigation.planning.reference import planning_config
        self.catalog.require_complete()
        if self._revalidated_view is not None and view_id == self._revalidated_view[0]:
            view_id = self._revalidated_view[1]
        state = self.navigation.snapshot()
        if (self.spatial_view is None or self.spatial_view.record['view_id'] != view_id or
                not self.spatial_view.current(state['stamp_s']) or state.get('input_stale') or
                state.get('localization_status','valid') != 'valid'):
            return dict(status='refused',reason='query_a_current_spatial_view_first')
        self.spatial_view.verify()
        inputs = self.navigation.spatial_inputs()
        if spatial_source_binding(inputs) != self.spatial_view.record['input_source_binding']:
            return dict(status='refused',reason='spatial_source_changed')
        pose = np.asarray(pose,dtype=float)
        if pose.shape not in ((2,),(3,)) or not np.isfinite(pose).all():
            raise ValueError('Expected finite candidate pose')
        points = point_ids or []
        if len(pose)==2 and points:
            raise ValueError('Candidate yaw is required to check point visibility')
        if len(points) != len(set(points)):
            raise ValueError('Duplicate point IDs')
        for point_id in points:
            if point_id not in self.catalog.places or self.catalog.places[point_id].get('pose') is None:
                raise ValueError('Unknown point ID: '+point_id)
        geometry = inputs.get('geometry')
        if geometry is None:
            return dict(status='unavailable',reason='vehicle_geometry_unavailable')
        margin = float(planning_config(load_config())['safety_margin_m'])
        grid = inputs['global_grid']
        if grid.metadata['frame_id'] != self.catalog.value['frame_id']:
            raise ValueError('Candidate and static map frame mismatch')
        def occupancy_details(snapshot, goal):
            if len(goal)==3:
                return dict(status=footprint_status(snapshot,geometry,goal,margin),
                            details=footprint_details(snapshot,geometry,goal,margin))
            obstruction = goal_obstruction(snapshot,geometry,goal,margin)
            if obstruction is not None:
                return dict(status=obstruction,details=None)
            # This square covers the complete footprint at every yaw.
            square = np.asarray(goal)+geometry.radius*np.array([[-1,-1],[1,-1],[1,1],[-1,1]])
            status = 'free' if polygon_status(snapshot,square,margin)=='free' else 'undetermined'
            return dict(status=status,details=None)
        body = dict(**occupancy_details(grid,pose),margin_m=margin,
                    source='static_prior_only',dynamic_obstacles_checked=False,route_checked=False,
                    geometry_assumed=geometry.assumed)
        local = transform = None
        scene = inputs.get('scene')
        if scene is not None and scene.record['geometry']['status'] == 'valid':
            from ..tools.spatial import se2
            local = scene.geometry
            if local.metadata['frame_id'] == self.catalog.value['frame_id']:
                transform = np.eye(3)
            elif inputs.get('pose') is not None and inputs.get('local_pose') is not None:
                transform = se2(inputs['pose'])@np.linalg.inv(se2(inputs['local_pose']))
        elif inputs.get('local_grid') is not None:
            matrix = np.asarray(inputs.get('local_grid_map_from_local'),dtype=float)
            if matrix.shape == (4,4) and np.isfinite(matrix).all():
                local = inputs['local_grid']
                transform = matrix[np.ix_([0,1,3],[0,1,3])]
        local_result = dict(status='unavailable',reason='no_bound_local_grid')
        if local is not None and transform is not None:
            inverse = np.linalg.inv(transform)
            xy = inverse@np.array([pose[0],pose[1],1.])
            local_pose = xy[:2].tolist()
            if len(pose)==3:
                local_pose.append(float(pose[2]-math.atan2(transform[1,0],transform[0,0])))
            local_result = dict(**occupancy_details(local,local_pose),
                                source='bound_local_occupancy',source_stamp_s=inputs.get('stamp_s'))
            if local_result['status']=='outside':local_result['status']='not_covered'
        sensors = inputs.get('sensors') or {}
        camera = sensors.get('camera') or {}
        view = camera.get('view') or {}
        has_fov = view.get('status') == 'approximate_pinhole'
        fov = dict(status='unavailable',reason='matching_camera_geometry_unavailable',points=[],
                   static_sightline_checked=False,occlusion_checked=False,actual_visibility_verified=False)
        if len(pose)==2:
            fov['reason'] = 'candidate_heading_unspecified'
        elif sensors.get('status') == 'configured' and (has_fov or (points and 'position_m' in camera)):
            position = np.asarray(camera['position_m'][:2],float)
            if position.shape != (2,) or not np.isfinite(position).all():
                raise ValueError('Invalid camera geometry')
            c,s = math.cos(pose[2]),math.sin(pose[2])
            camera_xy = pose[:2]+np.array([[c,-s],[s,c]])@position
            wrap = lambda x: (x+math.pi)%(2*math.pi)-math.pi
            if has_fov:
                edges = np.asarray(view['edge_yaw_rad'],float)
                if edges.shape != (2,) or not np.isfinite(edges).all():
                    raise ValueError('Invalid camera geometry')
                middle = edges[0]+wrap(edges[1]-edges[0])/2
                half = abs(wrap(edges[1]-edges[0]))/2
                fov.pop('reason')
                fov.update(status='approximate_pinhole',edge_yaw_from_base_rad=edges.tolist())
            else:
                fov['reason'] = view.get('reason','matching_camera_info_required')
            results=[]
            for point_id in points:
                point_xy=np.asarray(self.catalog.places[point_id]['pose'][:2],float)
                delta=point_xy-camera_xy
                distance=float(np.linalg.norm(delta))
                bearing=None if distance < 1e-9 else wrap(math.atan2(delta[1],delta[0])-pose[2])
                in_fov = bool(abs(wrap(bearing-middle)) <= half) if has_fov and bearing is not None else None
                results.append(dict(point_id=point_id,distance_m=distance,bearing_from_base_rad=bearing,
                                    in_horizontal_fov=in_fov,
                                    static_sightline=static_sightline(grid,camera_xy,point_xy)))
            fov.update(camera_xy_m=camera_xy.tolist(),points=results,static_sightline_checked=bool(results),
                       vertical_extent_checked=False)
        return dict(status='available',view_id=view_id,pose=pose.tolist(),static_footprint=body,
                    local_footprint=local_result,camera_view=fov,point_ids=list(points),
                    executable=False,execution_feedback=False)

    def _build_map(self, inputs, bounds, *, static_crop=False):
        self.prepare_reference(inputs['global_grid'])
        now = self.navigation.snapshot()
        self.trajectory.update(now,self.catalog.value['frame_id'],map_snapshot_id=self.catalog.value.get('map_snapshot_id'),
                               localization_map_id=self.catalog.value.get('localization_map_id'))
        trajectory = [] if inputs['stamp_s'] is None else self.trajectory.snapshot(
            frame_id=self.catalog.value['frame_id'],clock_domain=inputs['clock_domain'],now=inputs['stamp_s'])
        self._sync_candidates(inputs)
        preview = self._candidate_preview()
        self.spatial_view = SpatialView.build(self.catalog,inputs,bounds,trajectory=trajectory,
                                              static_crop=static_crop,candidate_preview=preview,
                                              route_preview=self.route_preview,trajectory_truncated=self.trajectory.truncated,
                                              trajectory_sample_interval_s=self.trajectory.sample_interval)
        self.store.spatial_view(self.spatial_view)
        self.store.event('trajectory_snapshot',dict(view_id=self.spatial_view.record['view_id'],segments=trajectory))
        return dict(status='available', view=self.spatial_view.record, target_candidates_generated=False)

    def prepare_reference(self, grid=None):
        if self.reference_map is not None or self.catalog.condition!='complete':
            return
        if grid is None:
            if not hasattr(self.navigation,'reference_grid'):
                return
            grid = self.navigation.reference_grid()
        self.reference_map = ReferenceMap.build(self.reference_catalog,grid)
        self.store.reference_map(self.reference_map)

    def prepare_current_images(self):
        if hasattr(self.navigation,'observe'):
            self.observation = None
            result = self.observe_scene()
            self.input_status['rgb'] = result.get('reason')
        if self.catalog.condition=='complete' and hasattr(self.navigation,'spatial_inputs'):
            current = self.navigation.snapshot()
            if (current.get('localization_status','valid')!='valid' or current.get('input_stale') or
                    self.skill.record['context_lost']):
                self.spatial_view = None
                self._clear_candidates()
                self.input_status['maps'] = 'localization_invalid_or_stale'
                return
            # Keep an explicitly requested crop while its source observation is
            # unchanged; otherwise regenerate both current maps from the source.
            try:
                inputs = self.navigation.spatial_inputs()
                source = self._sync_candidates(inputs)
                if self.spatial_view is not None:
                    self.spatial_view.verify()
                    preview = self._candidate_preview()
                    if (self.spatial_view.record.get('input_source_binding') == source and
                            self.spatial_view.record.get('candidate_preview') == preview and
                            self.spatial_view.record.get('route_preview') == self.route_preview):
                        return
                self._build_map(inputs,self.requested_bounds,static_crop=self.requested_static_crop)
                self.input_status['maps'] = None
            except (OSError,ValueError,KeyError) as error:
                self.spatial_view = None
                self._clear_candidates()
                self.input_status['maps'] = 'current_map_source_unavailable'
                self.store.event('current_maps_unavailable',dict(error_type=type(error).__name__))

    def _can_preview_follow_target(self, stage):
        if stage is None:
            return False
        stage_type = stage['requirement'].get('stage_type', 'navigation')
        return (stage_type in ('navigation', 'observation', 'seating') and
                not self.follow_reference_reuse_unsupported and
                callable(getattr(self.navigation, 'save_follow_reference', None)) and
                any(goal['status'] not in ('completed', 'skipped') and
                    goal['requirement'].get('stage_type') == 'follow'
                    for goal in self.task_goals.goals))

    def observe_scene(self, with_follow_candidates=False):
        if with_follow_candidates:
            stage = next_unfinished_goal(self.task_goals.goals)
            follow_stage = stage is not None and stage['requirement'].get('stage_type') == 'follow'
            if (not (follow_stage or self._can_preview_follow_target(stage)) or
                    follow_supervision_active(self.skill.record)):
                return dict(status='refused', reason='numbered_people_preview_unavailable')
            self.follow_preview_stage = stage['binding']
            self.navigation.want_follow_candidates = True
        observation = self.navigation.observe() if hasattr(self.navigation, 'observe') else None
        current = self.navigation.snapshot()
        if observation is None:
            return dict(status='unavailable', reason='no_current_rgb', observation_id=None)
        observation.verify()
        r = observation.record
        if (r['rgb']['status'] != 'valid' or r['clock_domain'] != current['clock_domain'] or
                r['local_identity'] != spatial_context(current)['local_identity'] or
                current.get('map_binding') is not None and r['map_binding'] != current['map_binding'] or
                current.get('input_stale') or current.get('localization_status', 'valid') != 'valid' or
                not 0 <= current['stamp_s']-r['stamp_s'] <= 3):
            return dict(status='unavailable', reason='observation_not_current_or_localization_invalid')
        self.observation = observation
        if with_follow_candidates and not (r.get('follow_candidates') or {}).get('candidates'):
            return dict(status='unavailable', reason='no_numbered_people_in_current_rgb')
        return dict(status='available', observation=observation.prompt())

    def select_follow_target(self,goal_id,observation_id,candidate_id,target_description):
        current=self.task_goals.current(goal_id)
        follow_stage = current['requirement'].get('stage_type') == 'follow'
        if current['requirement'].get('follow_passage') and (current.get('selected') or {}).get('follow_reference_id'):
            return dict(status='refused', reason='follow_passage_requires_original_person')
        if not follow_stage and not self._can_preview_follow_target(current):
            return dict(status='refused',reason='current_stage_is_not_follow')
        if follow_stage and self.skill.record.get('handle') is not None and not self._confirmed_live_hold(self.navigation.snapshot()):
            return dict(status='refused',reason='cancel_and_confirm_existing_call_first')
        context=self._applying_context or {};observation=self.observation
        if (observation is None or not self.valid_context(context) or
                context.get('observation_id')!=observation_id or
                observation.record.get('observation_id')!=observation_id or
                context.get('observation_binding')!=observation.record.get('input_fingerprint') or
                context.get('input_view_binding')!=fingerprint(observation.prompt()) or
                'follow_candidates' not in observation.record):
            return dict(status='refused',reason='current_model_observation_with_follow_candidates_required')
        from decision.vlm.t2.target import reference
        record,image,crop=reference(observation,candidate_id,target_description,
            task_id=self.state['task_id'],revision=self.state['revision'],goal_id=goal_id)
        register = getattr(self.navigation, 'save_follow_reference', None)
        try:
            reusable = register(record) if callable(register) else False
        except ValueError as error:
            reason = str(error)
            result = dict(status='refused', reason=reason)
            if reason in ('follow_agent_observation_unavailable', 'follow_agent_observation_context_changed',
                          'follow_agent_reference_crop_unusable'):
                result['guidance'] = '用 observe_scene 重新获取带编号的当前 RGB，再选择看得清楚的同一人物。'
            return result
        if callable(register) and not reusable:
            self.follow_reference_reuse_unsupported = True
        if not follow_stage and not reusable:
            self.follow_preview_stage = None
            self.navigation.want_follow_candidates = False
            return dict(status='refused', reason='cross_stage_person_reference_not_supported_by_follow_backend')
        self.store.follow_reference(record,image,crop)
        if reusable:
            self.saved_follow_references[record['reference_id']] = record
        if follow_stage:
            self.follow_reference=record
        else:
            self.follow_preview_stage = None
            self.navigation.want_follow_candidates = False
        self._save('follow_target_confirmed',dict(reference=record,executable=False))
        return dict(status='selected',reference_id=record['reference_id'],candidate_id=candidate_id,
                    description=record['description'], historical_only=True, reusable=reusable,
                    has_3d_track=record['track'] is not None,executable=False,execution_completed=False)

    def start_local_task(self, goal_id, task_type, target_description=None, table_roi=None, reference_id=None,
                         table_id=None):
        current=self.task_goals.current(goal_id)
        if current['requirement'].get('stage_type')!=task_type:
            return dict(status='refused',reason='local_task_type_does_not_match_stage')
        if task_type=='seating':
            requirement = current['requirement']
            if registered_table := requirement.get('table_id'):
                if table_roi is not None or table_id not in (None, registered_table):
                    return dict(status='refused',reason='seating_use_registered_table',table_id=registered_table)
                table_id = registered_table
            if target_description is not None and (not isinstance(target_description,str) or not target_description.strip()):
                return dict(status='refused',reason='seating_description_invalid')
            clauses = [requirement['description'], *requirement.get('semantic_conditions', ())]
            if target_description is not None:
                clauses.append(target_description.strip())
            if preferences := requirement.get('visual_preferences'):
                clauses.extend(f'尽量满足：{preference}' for preference in preferences)
            from .seating import start_selection
            return start_selection(self,current,'；'.join(dict.fromkeys(clauses)),table_roi,table_id=table_id)
        if table_roi is not None:
            return dict(status='refused',reason='table_roi_only_applies_to_seating')
        if table_id is not None:
            return dict(status='refused',reason='table_id_only_applies_to_seating')
        passage = current['requirement'].get('follow_passage')
        selected_reference = (current.get('selected') or {}).get('follow_reference_id')
        if passage and not self._follow_passage_enabled():
            return dict(status='refused', reason='follow_passage_requires_live_osnet')
        if passage and selected_reference is not None and reference_id != selected_reference:
            return dict(status='refused', reason='follow_passage_requires_original_person')
        reusable = isinstance(reference_id, str) and reference_id in self.saved_follow_references
        ref = self.saved_follow_references[reference_id] if reusable else self.follow_reference
        if (not isinstance(ref,dict) or not isinstance(reference_id,str) or not reference_id or
                reference_id!=ref.get('reference_id') or not reusable and ref.get('goal_id')!=goal_id or
                ref.get('task_id')!=self.state['task_id'] or ref.get('task_revision')!=self.state['revision'] or
                not isinstance(ref.get('description'),str) or not ref['description'].strip() or
                ref.get('reference_id')!=fingerprint({k:v for k,v in ref.items() if k!='reference_id'})):
            return dict(status='refused',reason='agent_confirmed_follow_reference_required')
        saved=self.store.read_follow_reference(self.state['task_id'],self.state['revision'],ref['goal_id'],reference_id)
        if saved is None or saved[0]!=ref:
            return dict(status='refused',reason='agent_confirmed_follow_reference_unavailable')
        intent=dict(target_description=ref['description'],reference=copy.deepcopy(ref))
        if reusable:
            intent['use_saved_reference'] = True
        if passage and current.get('follow_passage_proof') is None:
            intent['follow_passage'] = {key: passage[key] for key in ('target_id','exit_side') if key in passage}
        result=self.skill.start_follow(goal_id,intent,self.state['revision'],current['requirement'])
        if reusable and result.get('reason') == 'follow_agent_saved_reference_unavailable':
            del self.saved_follow_references[reference_id]
            if self.follow_reference == ref:
                self.follow_reference = None
            result['guidance'] = '先用当前带编号的 RGB 重新保存目标人物，再尝试启动跟随。'
            self._save('follow_reference_unavailable', dict(reference_id=reference_id))
        if result['status'] in ('accepted','uncertain'):
            self.follow_reference = ref
            self.follow_loss=None
            current['selected']=dict(handle=copy.deepcopy(result['handle']),follow_reference_id=ref['reference_id'],
                                     pose=None,orientation_source=None,view_id=None)
            self.observation=self.spatial_view=None;self._clear_candidates()
        return result

    def _remember_follow_loss(self, goal_id):
        navigation=self.navigation.snapshot();follow=navigation.get('follow_status') or {}
        if (follow.get('status')=='failed' and (follow.get('handle') or {}).get('goal_id')==goal_id and
                (follow.get('handle') or {}).get('task_id')==self.state['task_id']):
            last=follow.get('last_evidence')
            if last is not None and last.get('binding')!=fingerprint({k:v for k,v in last.items() if k!='binding'}):
                raise ValueError('Last follow evidence changed')
            if self.follow_loss is None or self.follow_loss['follow']['handle']!=follow['handle']:
                loss=dict(goal_id=goal_id,task_id=self.state['task_id'],task_revision=self.state['revision'],
                          observed_stamp_s=navigation['stamp_s'],context=spatial_context(navigation),follow=copy.deepcopy(follow))
                loss['binding']=fingerprint(loss);self.follow_loss=loss
                self.store.event('follow_loss',loss)
        if self.follow_loss is None or self.follow_loss['goal_id']!=goal_id:
            return None
        if (self.follow_loss['binding']!=fingerprint({k:v for k,v in self.follow_loss.items() if k!='binding'}) or
                self.follow_loss['context']!=spatial_context(navigation)):
            raise ValueError('Follow loss context changed')
        return self.follow_loss

    def _observed_follow_target(self, follow):
        identity=follow.get('target_identity')
        generation=follow.get('target_generation')
        if not identity or type(generation) is not int or self.observation is None:
            return None
        record=self.observation.record
        candidates=record.get('follow_candidates') or {}
        matched=[item for item in candidates.get('candidates',[]) if item.get('track') and
                 item['track']['identity']==identity and item['track']['lifecycle_generation']==generation]
        if len(matched)!=1:
            return None
        # Verify who was confirmed in the RGB used for this semantic decision.
        source=record['rgb'].get('source')
        reid=source.get('reid') if isinstance(source,dict) else None
        vlm=source.get('vlm') if isinstance(source,dict) else None
        if vlm is not None or 'vlm_confirmation' in follow:
            latest=follow.get('vlm_confirmation')
            call=(follow.get('handle') or {}).get('call_id')
            if not isinstance(vlm,dict) or not isinstance(latest,dict) or not call:
                return None
            if any((proof.get('call_id'),proof.get('target_identity'),proof.get('target_generation'))!=
                   (call,identity,generation) for proof in (vlm,latest)):
                return None
            stamp=record['rgb'].get('stamp_ns')
            pixels=record['rgb'].get('pixel_sha256')
            if (not vlm.get('t2_request_binding') or not record.get('scene_binding') or
                    vlm.get('scene_binding')!=record['scene_binding'] or
                    type(stamp) is not int or vlm.get('rgb_stamp_ns')!=stamp or
                    type(latest.get('rgb_stamp_ns')) is not int or not 0<stamp<=latest['rgb_stamp_ns'] or
                    stamp==latest['rgb_stamp_ns'] and vlm!=latest or
                    not pixels or vlm.get('rgb_pixel_sha256')!=pixels or
                    candidates.get('association_status')!='complete'):
                return None
        elif reid is not None or 'visual_stamp_ns' in follow:
            stamp=record['rgb'].get('stamp_ns')
            accepted=follow.get('visual_stamp_ns')
            if (not isinstance(reid,dict) or not reid.get('call_id') or
                    reid['call_id']!=(follow.get('handle') or {}).get('call_id') or
                    type(reid.get('confirmed_candidate_id')) is not int or
                    reid['confirmed_candidate_id']!=matched[0]['id'] or
                    type(stamp) is not int or type(accepted) is not int or not 0<stamp<=accepted):
                return None
        return dict(target_identity=identity,target_generation=generation,candidate_id=matched[0]['id'],candidate_binding=candidates['binding'],
                    observation_id=record['observation_id'],rgb_stamp_s=record['rgb']['stamp_s'])

    def finish_local_task(self, goal_id, observation_id=None, evidence=None):
        current=self.task_goals.current(goal_id)
        stage_type=current['requirement'].get('stage_type')
        if stage_type=='seating':
            return dict(status='unavailable',reason='stage_skill_not_available',stage_type=stage_type)
        if stage_type!='follow' or self.skill.record['goal_id']!=goal_id:
            return dict(status='refused',reason='current_stage_is_not_active_local_task')
        if current['requirement'].get('follow_passage') and current.get('follow_passage_proof') is None:
            return dict(status='refused', reason='awaiting_local_follow_passage_handoff')
        context=self._applying_context or {};observation=self.observation
        state=self.navigation.snapshot()
        if (observation is None or observation_id!=observation.record['observation_id'] or
                context.get('observation_id')!=observation_id or
                not self._current_rgb_context(context,observation,state) or
                not isinstance(evidence,str) or not evidence.strip()):
            return dict(status='refused',reason='current_rgb_and_stage_evidence_required')
        target=self._observed_follow_target(state.get('follow_status') or {})
        if target is None:
            return dict(status='refused',reason='follow_target_not_identified_in_observed_rgb')
        semantic=dict(**target,source_stamp_s=observation.record['rgb']['stamp_s'],
            observation_binding=observation.record['input_fingerprint'],evidence=evidence.strip(),
            source='agent_visual_judgement_not_independent_ground_truth',
            observation_age_s=state['stamp_s']-observation.record['rgb']['stamp_s'],
            current_scene_verified=False)
        return self.skill.finish_follow(semantic)

    def save_keyframe(self, observation_id, reason):
        context = self._applying_context
        if (self.observation is None or context is None or not self.valid_context(context) or
                not 0 <= self.navigation.snapshot()['stamp_s']-self.observation.record['rgb']['stamp_s'] <= 3 or
                observation_id != self.observation.record['observation_id'] or
                context.get('observation_binding') != self.observation.record['input_fingerprint'] or
                context.get('input_view_binding') != fingerprint(self.observation.prompt())):
            return dict(status='refused',reason='save_requires_current_rgb_consumed_in_this_model_request')
        record = self.keyframes.save(self.observation,self.state['revision'],reason)
        return dict(status='saved',keyframe=record)

    def read_keyframe(self, keyframe_id):
        record,_ = self.keyframes.read(keyframe_id,self.state['revision'])
        current = self.navigation.snapshot()
        observation = record['observation']
        if observation['clock_domain'] != current['clock_domain'] or observation['stamp_s'] > current['stamp_s']:
            return dict(status='refused',reason='historical_keyframe_not_causal_in_current_clock')
        return dict(status='available',keyframe=record)

    def _passage_waiting_area(self, goal, feedback):
        crossing_id = goal.get('assisted_passage_for')
        if not crossing_id:
            return None
        crossing = next((g['requirement'] for g in self.task_goals.goals
                         if g['requirement']['goal_id'] == crossing_id), {})
        localized = (not feedback.get('input_stale') and feedback.get('localization_status') == 'valid' and
                     (feedback.get('map_binding') or {}).get('valid') is True and
                     feedback.get('origin_frame_id') == self.catalog.value['frame_id'])
        site = passage_sites(self.catalog)[crossing['target_id']]
        return passage_waiting_area(site, feedback.get('origin_pose') if localized else None,
                                    crossing.get('exit_side'))

    def navigate(self, goal_id, view_id, orientation_source=None, pose=None, point_id=None, yaw=None,
                 point_ids=None):
        self.catalog.require_complete()
        goal = self.task_goals.current(goal_id)
        requirement = goal['requirement']
        stage_type = requirement.get('stage_type', 'navigation')
        if stage_type != 'navigation':
            return dict(status='refused',reason='current_stage_does_not_support_navigation',stage_type=stage_type,
                        explanation='当前阶段不是导航；如需先移动，应重新登记包含导航的任务。')
        if self.skill.record['handle'] is not None and not (self.navigation.scope == 'live' and self.skill.record['status'] == 'held'):
            return dict(status='refused', reason='cancel_and_confirm_existing_call_first')
        gate = self.navigation_replacement_gate(goal)
        if gate is not None:
            return gate
        if self._revalidated_view is not None and view_id == self._revalidated_view[0]:
            view_id = self._revalidated_view[1]
        if requirement['kind'] in ('route','sequence'):
            return dict(status='refused',reason='task_requires_a_route')
        feedback = self.navigation.snapshot()
        now = feedback['stamp_s']
        if self.spatial_view is None or self.spatial_view.record['view_id'] != view_id or not self.spatial_view.current(now):
            return dict(status='refused', reason='query_a_current_spatial_view_first')
        self.spatial_view.verify()
        named_point = requirement['target_id'] if requirement['kind']=='point' else ''
        original = self.task_goals.point_xy(requirement) if requirement['kind']=='point' else None
        if named_point and point_id is not None and point_id != named_point:
            return dict(status='refused',reason='use_registered_annotation_point',point_id=named_point,position=original)
        if original is not None and not named_point and point_id is not None:
            return dict(status='refused',reason='use_registered_exact_position',position=original)
        if point_id is not None:
            point=self.catalog.destination(point_id,self.navigation.scope)
            pose=list(point['pose'][:2])
            if yaw is not None:pose.append(yaw)
        area = self._passage_waiting_area(goal, feedback)
        if area is not None:
            site = passage_sites(self.catalog)[area['target_id']]
            if not passage_waiting_pose(site, area, pose, getattr(self.navigation, 'geometry', None)):
                return dict(status='refused', reason=area.get('reason', 'passage_wait_on_current_side'),
                            waiting_area=area, explanation=f'{site.name}等候点需让整车停在当前一侧。请结合占据图检查建议位置附近的停车空间。')
        old_selection = goal.get('selected')
        adjustment = self.task_goals.visual_adjustment_state(goal)
        visual_adjustment = self._visual_adjustment_requires_review(goal)
        if visual_adjustment:
            refused = self._check_visual_adjustment(goal,pose,adjustment)
            if refused:
                return refused
        if len(pose)==2 and goal_requires_heading(requirement, visual_adjustment=visual_adjustment):
            return dict(status='refused',reason='heading_required_for_current_goal',
                        allowed_orientation_sources=self.task_goals.orientation_sources(
                            requirement, visual_adjustment=visual_adjustment))
        nearby_reason = None
        if original is not None and math.dist(pose[:2],original)>EXACT_POINT_TOLERANCE_M:
            if math.dist(pose[:2],original)>self.task_goals.nearby_stop_distance(requirement):
                reason = ('outside_authorized_nearby_stop' if requirement.get('nearby_stop') else
                          'use_registered_annotation_point' if named_point else 'use_registered_exact_position')
                return dict(status='refused',reason=reason,point_id=named_point or None,position=original)
            if visual_adjustment:
                same_stop = (old_selection.get('nearby_stop') and
                             math.dist(pose[:2],old_selection['pose'][:2])<=EXACT_POINT_TOLERANCE_M)
                if same_stop:
                    nearby_reason = old_selection['nearby_stop']
                elif requirement['nearby_stop'].get('allow_visual_reselection') is True:
                    nearby_reason = 'visual_conditions'
                else:
                    return dict(status='refused',reason='nearby_stop_permission_does_not_allow_visual_reselection')
            else:
                blockage = goal.get('recovery_blockage') or {}
                old_handle=(old_selection or {}).get('handle')
                if old_handle is not None and blockage.get('handle')!=old_handle:
                    return dict(status='refused',reason='replacement_requires_confirmed_cancel_and_stop')
                proven_occupied = (blockage.get('kind')=='destination_occupied' and blockage.get('current') is True and
                                   old_selection and
                                   old_handle is not None and
                                   math.dist(old_selection['pose'][:2],original)<=EXACT_POINT_TOLERANCE_M)
                if old_handle is not None and not proven_occupied:
                    view_stamp=self.spatial_view.record.get('source_stamp_s')
                    cancel_stamp=blockage.get('cancel_stamp_s')
                    if (type(view_stamp) not in (int,float) or type(cancel_stamp) not in (int,float) or
                            not view_stamp>cancel_stamp):
                        return dict(status='refused',reason='fresh_occupancy_evidence_required_after_cancel')
                if getattr(self.navigation,'geometry',None) is not None:
                    original_goal=list(original)
                    heading = self.task_goals.heading_field(requirement)
                    if heading in requirement:
                        original_goal.append(requirement[heading])
                    candidate = self.check_candidate(original_goal,view_id)
                    local = candidate.get('local_footprint',{}).get('status')
                    proven_occupied = (candidate.get('status')=='available' and
                                       (self._candidate_occupied(candidate) or proven_occupied and local!='free'))
                if not proven_occupied:
                    return dict(status='refused',reason='original_stop_has_priority',point_id=named_point or None,
                                position=original)
                nearby_reason = 'destination_occupied'
        region = requirement.get('robot_inside_region_id')
        if (visual_adjustment or nearby_reason) and region and not inside(pose[:2],self.catalog.regions[region]['polygon']):
            return dict(status='refused',reason='selected_pose_outside_completion_region')
        # Check the submitted pose itself, even if the model checked a different
        # candidate earlier. A current local free observation can supersede a
        # static occupied cell; unknown evidence is left to the planner.
        camera_view = None
        if point_ids and not (requirement.get('semantic_conditions') or requirement.get('visual_preferences')):
            return dict(status='refused',reason='camera_targets_require_a_visual_navigation_goal')
        if point_ids or getattr(self.navigation,'geometry',None) is not None:
            candidate = (self.check_candidate(pose,view_id,point_ids) if point_ids
                         else self.check_candidate(pose,view_id))
            if candidate['status'] != 'available':
                return dict(status='refused',reason='candidate_geometry_unavailable',candidate=candidate)
            if self._candidate_occupied(candidate):
                return dict(status='refused',reason='candidate_footprint_occupied',candidate=candidate)
            if visual_adjustment or nearby_reason:
                # XY-only checks can rule out every yaw but cannot certify a particular orientation.
                covered=('free','undetermined') if len(pose)==2 else ('free',)
                if not any(candidate[k]['status'] in covered for k in ('static_footprint','local_footprint')):
                    return dict(status='refused',reason='replacement_footprint_not_supported_by_map',candidate=candidate)
            if point_ids:
                camera_view = candidate['camera_view']
                # A specified first stop must be observed even when its view is poor.
                # Mixed priorities do not identify which landmarks are mandatory.
                check_all = (requirement.get('semantic_conditions') and not requirement.get('visual_preferences')
                             and (original is None or visual_adjustment))
                outside = [p['point_id'] for p in camera_view['points'] if p['in_horizontal_fov'] is False]
                if check_all and outside:
                    self._remember_candidate(candidate)
                    return dict(status='refused',reason='candidate_points_outside_horizontal_fov',
                                outside_point_ids=outside,candidate=candidate,
                                guidance='这些标注点超出所选位姿的水平视野。请在许可范围内换位置或朝向再提交。')
        selected = self.task_goals.select(goal_id,pose,orientation_source,view_id,
                                          nearby_stop=nearby_reason,visual_adjustment=visual_adjustment)
        if selected['status'] != 'selected':
            return selected
        if point_id is not None:
            selected['destination']['selected_point_id']=point_id
            goal['selected']['selected_point_id']=point_id
        active_before = self.skill.record['handle']
        try:
            result = self.skill.start(selected['destination'],self.state['revision'])
        finally:
            if self.skill.record['handle']==active_before:
                goal['selected'] = old_selection
        if result['status'] in ('accepted', 'uncertain'):
            goal['selected'] = dict(selected['destination'],handle=copy.deepcopy(result['handle']))
            if visual_adjustment:
                goal.setdefault('visual_adjustments',[]).append(dict(pose=list(pose),handle=copy.deepcopy(result['handle']),
                                                                     review=copy.deepcopy(adjustment['review'])))
                goal.setdefault('visual_tried_poses',[]).append(list(pose))
            self.spatial_view = self.observation = None
            self.presented_completion = None
            self.requested_bounds = None
            self.requested_static_crop = False
            self._clear_candidates()
        return dict(result,camera_view=camera_view) if camera_view is not None else result

    @staticmethod
    def _candidate_occupied(candidate):
        if candidate['status']!='available':
            return False
        static = candidate['static_footprint']['status']
        local = candidate['local_footprint']['status']
        return local=='occupied' or static=='occupied' and local!='free'

    def _visual_adjustment_requires_review(self,goal):
        requirement=goal['requirement']
        if not (requirement.get('semantic_conditions') or requirement.get('visual_preferences')):
            return False
        handle=(goal.get('selected') or {}).get('handle')
        return bool(goal.get('visual_adjustments') or handle is not None and
                    any(proof['handle']==handle for proof in self.skill.record['completed']))

    def _check_visual_adjustment(self,goal,pose,state):
        if state['remaining']<=0:
            actions=['wait_for_event','ask_user','fail_task']
            if not goal['requirement'].get('semantic_conditions') and not stage_evidence(self,goal)[0]['missing']:
                actions.append('complete_subtask')
            return dict(status='refused',reason='visual_adjustment_limit_reached',remaining=0,
                        allowed_next_actions=actions)
        review = state['review']
        if not review or review['result'] not in ('not_satisfied','partly_satisfied'):
            return dict(status='refused',reason='post_arrival_visual_review_required',remaining=state['remaining'],
                        allowed_next_actions=['record_monitor_review','wait_for_event'])
        now = self.navigation.snapshot()
        facts, proof = stage_evidence(self,goal)
        if (not self.observation_stop(now) or now.get('environment_fault') or
                not self.skill.record['connected'] or self.skill.record['context_lost'] or
                self.skill.record['association_waiting'] or proof.get('handle')!=review['handle'] or
                review['context']!=spatial_context(now) or
                review.get('environment_epoch',0)!=now.get('environment_epoch',0) or
                review.get('association_epoch',0)!=self.skill.record['association_epoch'] or
                not same_pose(facts.get('measured_pose'),review['pose'],self.task_goals.settings)):
            return dict(status='refused',reason='visual_adjustment_requires_current_stop',remaining=state['remaining'],
                        allowed_next_actions=['wait_for_event','ask_user','fail_task'])
        if any(same_pose(pose,tried,self.task_goals.settings) for tried in state['tried_poses']):
            return dict(status='refused',reason='visual_adjustment_pose_already_tried',remaining=state['remaining'],
                        allowed_next_actions=['check_candidate','navigate','wait_for_event','ask_user'])

    def navigate_route(self, goal_id, view_id, orientation_source, waypoints, final_yaw=None, waypoint_reason=None):
        current=self.task_goals.current(goal_id)
        requirement=current['requirement']
        stage_type=requirement.get('stage_type', 'navigation')
        if stage_type != 'navigation':
            return dict(status='refused', reason='stage_skill_not_available', stage_type=stage_type)
        if self.navigation.scope not in ('live','manual','simulation') or not callable(getattr(self.navigation,'start_route',None)):
            return dict(status='refused',reason='route_execution_not_supported_by_adapter')
        gate=self.navigation_replacement_gate(current)
        if gate is not None:
            return gate
        if self.skill.record['handle'] is not None and not (
                self.navigation.scope=='live' and self.skill.record['status']=='held'):
            return dict(status='refused', reason='cancel_and_confirm_existing_call_first')
        import numpy as np
        from .route import repeated_route_segment, visited_checkpoints, waypoint_occupancy_diagnostics
        self.catalog.require_complete()
        state=self.navigation.snapshot()
        if self._revalidated_view is not None and view_id == self._revalidated_view[0]:
            view_id=self._revalidated_view[1]
        if (self.spatial_view is None or self.spatial_view.record['view_id']!=view_id or
                self.spatial_view.record.get('pose') is None or self.spatial_view.record.get('source_stamp_s') is None or
                not self.spatial_view.current(state['stamp_s'])):
            return dict(status='refused',reason='query_a_current_spatial_view_first')
        self.spatial_view.verify()
        inputs=self.navigation.spatial_inputs()
        if spatial_source_binding(inputs)!=self.spatial_view.record['input_source_binding']:
            return dict(status='refused',reason='spatial_source_changed')
        points=np.asarray(waypoints,dtype=float)
        if (points.ndim!=2 or points.shape[1]!=2 or not 2<=len(points)<=32 or not np.isfinite(points).all() or
                final_yaw is not None and not math.isfinite(final_yaw)):
            return dict(status='refused',reason='route_waypoints_must_be_finite')
        if np.any(np.linalg.norm(np.diff(points,axis=0),axis=1)<1e-6):
            return dict(status='refused',reason='route_has_duplicate_consecutive_points')
        if requirement['kind'] not in ('route','sequence'):
            return dict(status='refused',reason='task_does_not_require_a_route')
        previous=current['selected']
        original=(previous or {}).get('route')
        blockage=route_replacement_evidence(current)
        prior_handle=(previous or {}).get('handle')
        replacing=blockage is not None
        attempts=current.get('route_attempts',[])
        if original and prior_handle is not None:
            end=original['waypoints'][-1]
            if math.dist(points[-1],end)>1e-6:
                return dict(status='refused',reason='route_replacement_changed_final_position',final_position=end)
            points[-1]=end
            if goal_requires_heading(requirement) and original['final_yaw'] is not None:
                old_yaw=original['final_yaw']
                if final_yaw is not None and abs(math.remainder(final_yaw-old_yaw,2*math.pi))>1e-6:
                    return dict(status='refused',reason='route_replacement_changed_required_final_yaw',final_yaw=old_yaw)
                final_yaw=old_yaw
        if replacing:
            attempts=self._archive_route_attempt(current,previous,state,blockage)
            origin=self.spatial_view.record['pose'][:2]
            tolerance=self.task_goals.settings['goal_position_tolerance_m']
            if repeated_route_segment(points,origin,attempts,tolerance):
                return dict(status='refused',reason='route_replacement_repeats_blocked_segment',
                            failed_index=attempts[-1]['failed_index'],
                            guidance='保留终点，并根据当前地图和本次受阻路段选择不同的首段途经点。')
            obstruction=attempts[-1]['blocked_position']
            if obstruction is not None and any(math.dist(point,obstruction)<=tolerance for point in points):
                return dict(status='refused',reason='route_replacement_uses_blocked_position',
                            blocked_position=obstruction)
        elif original and prior_handle is not None and (original['waypoints']!=points.tolist() or
                original['final_yaw']!=final_yaw):
            return dict(status='refused',reason='route_replacement_requires_confirmed_blockage')
        if final_yaw is None and any(requirement.get(key) for key in ('facing','semantic_conditions','visual_preferences')):
            return dict(status='refused',reason='route_final_yaw_required_for_semantic_goal')
        if final_yaw is None and 'required_yaw' in requirement:
            final_yaw=float(requirement['required_yaw'])
        checkpoint_waypoint_indices=[]
        if requirement['kind']=='sequence':
            index=visited_checkpoints(attempts,requirement['checkpoints'],self.task_goals.checkpoint_met,
                                      context=spatial_context(state),handle=prior_handle)
            for waypoint_index,point in enumerate(points):
                if index<len(requirement['checkpoints']) and self.task_goals.checkpoint_met(requirement['checkpoints'][index],point):
                    checkpoint_waypoint_indices.append(waypoint_index)
                    index+=1
            if index!=len(requirement['checkpoints']) or not self.task_goals.checkpoint_met(requirement['checkpoints'][-1],points[-1]):
                return dict(status='refused',reason='route_does_not_include_ordered_user_checkpoints')
        from navigation.planning.inputs import load_config
        from navigation.planning.reference import planning_config
        planning=planning_config(load_config())
        rolling=planning if (self.navigation.scope in ('live','manual') and
                             'rolling_horizon_m' in planning['reference']) else None
        waypoint_check=waypoint_occupancy_diagnostics(inputs,points,float(planning['safety_margin_m']),
                                                      rolling_config=rolling, static_guide_cache=self._static_guide_cache)
        distinct=len({tuple(point) for point in points.tolist()})
        review_threshold=max(3,len(requirement.get('checkpoints',[]))+2)
        guidance = None
        if distinct > review_threshold:
            guidance = ('按顺序保留用户指定的全部检查点，核对额外途经点。' if requirement['kind']=='sequence'
                        else '先考虑用三个以内的已知空闲位置表达路线。')
            guidance += '修正占据检查拒绝的位置。确需更多点时在 waypoint_reason 说明具体依据。'
        blocked=next((item['reason'] for item in waypoint_check['waypoints'] if item['reason']),None)
        if blocked:
            result=dict(status='refused',reason=blocked,diagnostics=waypoint_check)
            if blocked=='route_terminal_insufficient_guide_clearance' and replacing:
                result['guidance']='末点附近的空闲范围不足以接入滚动规划。请保留原终点并说明受阻。'
            elif blocked=='route_terminal_insufficient_guide_clearance':
                result['guidance']=('末点附近的空闲范围不足以接入滚动规划。若末点是区域内自选坐标，'
                                    '请在同一区域的空闲内部重选，只修改末点。若用户指定了具体位置，请保留该要求并说明受阻。')
            elif guidance is not None:result.update(distinct_waypoints=distinct,guidance=guidance)
            return result
        if distinct>review_threshold and not (isinstance(waypoint_reason,str) and waypoint_reason.strip()):
            return dict(status='refused',reason='route_waypoints_review_required',distinct_waypoints=distinct,
                explanation=guidance,
                diagnostics=waypoint_check)
        selected_yaw=float(self.spatial_view.record['pose'][2] if final_yaw is None else final_yaw)
        selected=self.task_goals.select(goal_id,[*points[-1].tolist(),selected_yaw],orientation_source,view_id)
        if selected['status']!='selected':return selected
        route=dict(waypoints=points.tolist(),final_yaw=None if final_yaw is None else float(final_yaw),
                   yaw_required=final_yaw is not None,waypoint_reason=None if waypoint_reason is None else waypoint_reason.strip())
        if checkpoint_waypoint_indices:
            route['checkpoint_waypoint_indices']=checkpoint_waypoint_indices
        selected['destination']['route']=route
        current['selected']['route']=copy.deepcopy(route)
        blockage_check=None
        if replacing and obstruction is not None:
            blockage_check=dict(position=obstruction,frame_id=self.catalog.value['frame_id'],tolerance_m=tolerance)
            selected['destination']['route_blocked_position_check']=blockage_check
        try:
            result=self.skill.start(selected['destination'],self.state['revision'])
        finally:
            if self.skill.record['handle'] is None:
                current['selected']=previous
        result['waypoint_checks']=waypoint_check
        if blockage_check is not None and self.navigation.scope=='manual':
            result['blocked_position_check']=dict(status='waypoints_clear',scope='submitted_waypoints',
                                                   reference_path_checked=False,**blockage_check)
        if result['status'] in ('accepted','uncertain'):
            current['selected']['handle']=copy.deepcopy(result['handle'])
            current['selected']['route_dispatched_stamp_s']=state['stamp_s']
            self.spatial_view=self.observation=None
            self.requested_bounds=None
            self.requested_static_crop=False
            self._clear_candidates()
        return result

    def _archive_route_attempt(self,current,selected,state,blockage):
        from .route import route_attempt_evidence
        attempts=current.setdefault('route_attempts',[])
        if not attempts or attempts[-1]['handle']!=selected['handle']:
            trajectory=self.trajectory.snapshot(frame_id=selected['frame_id'],clock_domain=state['clock_domain'],
                                                now=state['stamp_s'])
            attempt=route_attempt_evidence(selected,state,trajectory,blockage)
            attempt['trajectory_truncated']=self.trajectory.truncated
            attempts.append(attempt)
            self.store.event('route_attempt_retired',dict(goal_id=current['requirement']['goal_id'],
                                                           handle=attempt['handle'],reason=attempt['reason']))
        return attempts

    def observation_stop(self, state):
        return (self._confirmed_live_hold(state) or self._confirmed_manual_idle(state) or
                   self.navigation.scope == 'live' and self.skill.record['handle'] is None and
                   state.get('idle_stop_observation') is True and state.get('stopped') is True and
                   state.get('chassis_state') == 'armed' and state.get('chassis_status_fresh') is True and
                   not state.get('input_stale') and state.get('localization_status') == 'valid' or
                   self.navigation.scope == 'simulation' and self.skill.record['handle'] is None and
                   state.get('execution_feedback') is True and state.get('stopped') is True and
                   not state.get('input_stale') and state.get('localization_status', 'valid') == 'valid')

    def check_goal(self, **arguments):
        from ..workflows.scripted_review import check_goal
        return check_goal(self,**arguments)

    def get_navigation_state(self):
        return self.navigation_summary()

    def set_navigation_monitor(self, goal_id, focus, interval_s=None, region_ids=None, progress_interval_s=None,
                               distance_m=None, rotation_rad=None, stopped_s=None, timeout_s=None,
                               continuous_region_id=None,review_mode=None):
        requirement=self.task_goals.current(goal_id)['requirement']
        if requirement.get('stage_type')=='elevator':
            if any(v for v in (region_ids,progress_interval_s,distance_m,rotation_rad,stopped_s,timeout_s,continuous_region_id,review_mode)):
                return dict(status='refused',reason='only_independent_frame_or_periodic_review_available')
            if interval_s is None:
                self.monitor.watch(goal_id,focus)
                return dict(status='configured',monitor=self.monitor.snapshot(),execution_completed=False)
        active = self.skill.record
        if active['handle'] is not None and active['goal_id'] != goal_id:
            return dict(status='refused', reason='another_goal_owns_navigation')
        self.monitor.configure(goal_id, focus, interval_s, region_ids, progress_interval_s,
                               distance_m,rotation_rad,stopped_s,timeout_s,continuous_region_id,review_mode)
        return dict(status='configured', monitor=self.monitor.snapshot(), execution_completed=False)

    def record_monitor_review(self,goal_id,result,evidence,observation_id=None,visual_priority=None):
        goal = self.task_goals.current(goal_id)
        req = goal['requirement']
        monitor = self.monitor.settings or {}
        visual_navigation = (req.get('stage_type','navigation')=='navigation' and
                             req['kind'] in ('point','region','reference') and
                             (req.get('semantic_conditions') or req.get('visual_preferences')))
        if (observation_id is not None or visual_priority is not None or
                visual_navigation and monitor.get('continuous_region_id') is None):
            return self._record_visual_review(goal,result,evidence,observation_id,visual_priority)
        if result=='partly_satisfied':
            return dict(status='refused',reason='partial_result_requires_post_stop_visual_review',
                        allowed_next_actions=['record_monitor_review','wait_for_event'])
        context=self._applying_context or {}
        if (monitor.get('goal_id')!=goal_id or
                self.monitor.conditional_region_state!='inside' or self.monitor.review_phase!='reviewing' or
                not isinstance(evidence,str) or not evidence.strip() or
                not self.valid_context(context) or self.observation is None or
                context.get('observation_binding')!=self.observation.record.get('input_fingerprint')):
            return dict(status='refused',reason='conditional_review_or_observation_unavailable',
                        allowed_next_actions=['wait_for_event'])
        evidence=evidence.strip()
        self.monitor.note_review(goal_id,result,evidence,source_stamp_s=context.get('source_stamp_s'))
        self.monitor.await_next_observation(observation_rgb_key(self.observation.record))
        self.state.update(status='waiting_monitor',waiting_binding=None)
        self._save('monitor_review',dict(goal_id=goal_id,result=result,evidence=evidence,
                                         source_stamp_s=context.get('source_stamp_s')))
        return dict(status='recorded',result=result,execution_completed=False)

    def _record_visual_review(self,goal,result,evidence,observation_id,priority):
        req = goal['requirement']
        priorities = [value for value,key in (('required','semantic_conditions'),('preferred','visual_preferences'))
                      if req.get(key)]
        if (req.get('stage_type','navigation')!='navigation' or
                req['kind'] not in ('point','region','reference') or not priorities):
            return dict(status='refused',reason='registered_visual_review_required')
        if not evidence.strip():
            return dict(status='refused',reason='visual_review_evidence_required',
                        allowed_next_actions=['record_monitor_review'])
        if priority is None and len(priorities)==1:
            priority=priorities[0]
        if priority not in priorities:
            return dict(status='refused',reason='registered_visual_priority_required',visual_priorities=priorities,
                        allowed_next_actions=['record_monitor_review'])
        context = self._applying_context or {}
        facts, proof = stage_evidence(self,goal)
        current = self.navigation.snapshot()
        if not proof or not self.observation_stop(current):
            return dict(status='unproven',reason='visual_review_requires_arrival_and_confirmed_stop',
                        allowed_next_actions=['wait_for_event','fail_task'])
        if observation_id is None:
            observation_id=context.get('observation_id')
        rgb = facts.get('rgb') or {}
        if (not observation_id or rgb.get('observation_id')!=observation_id or
                context.get('observation_id')!=observation_id or proof['context']!=spatial_context(current) or
                not self._current_rgb_context(context,self.observation,current) or
                not same_pose(self.observation.record.get('base_pose'),current.get('pose'),self.task_goals.settings)):
            return dict(status='unproven',reason='current_post_stop_rgb_required',
                        allowed_next_actions=['observe_scene','wait_for_event'])
        previous = goal.get('visual_review')
        if previous and previous['handle']==proof['handle'] and rgb['source_stamp_s']<previous['source_stamp_s']:
            return dict(status='unproven',reason='visual_review_rgb_superseded',
                        allowed_next_actions=['observe_scene','wait_for_event'])
        review = dict(goal_id=req['goal_id'],priority=priority,result=result,evidence=evidence.strip(),
                      condition_met=None if result=='unknown' else False,
                      observation_id=observation_id,source_stamp_s=rgb['source_stamp_s'],
                      input_fingerprint=rgb['input_fingerprint'],context=spatial_context(current),
                      environment_epoch=current.get('environment_epoch',0),
                      association_epoch=self.skill.record['association_epoch'],handle=copy.deepcopy(proof['handle']),
                      pose=copy.deepcopy(facts['measured_pose']))
        goal['visual_review'] = review
        tried = goal.setdefault('visual_tried_poses',[])
        selected_pose = goal['selected']['pose']
        if selected_pose not in tried:
            tried.append(copy.deepcopy(selected_pose))
        if priority=='required':
            goal['required_visual_review'] = review
        self.monitor.note_review(req['goal_id'],result,review['evidence'],source_stamp_s=review['source_stamp_s'])
        remaining=self.task_goals.visual_adjustment_state(goal)['remaining']
        actions=['wait_for_event']
        if result in ('not_satisfied','partly_satisfied') and remaining>0:
            actions.extend(('check_candidate','navigate'))
        if priority=='preferred' and not facts['missing']:
            actions.append('complete_subtask')
        if 'complete_subtask' not in actions and ('navigate' not in actions or priority=='required'):
            actions.extend(('ask_user','fail_task'))
        self._save('visual_review',review)
        return dict(status='recorded',result=result,visual_priority=priority,observation_id=observation_id,
                    condition_met=review['condition_met'],execution_completed=False,remaining=remaining,
                    allowed_next_actions=actions)

    def navigation_replacement_gate(self, goal):
        """A stopped, withdrawn attempt can authorize a replacement only in its original map context."""
        blockage=goal.get('recovery_blockage')
        handle=(goal.get('selected') or {}).get('handle')
        if not blockage or handle is None or blockage.get('handle')!=handle:
            return None
        state=self.navigation.snapshot()
        if (self.skill.record['context_lost'] or self.skill.record['association_waiting'] or not self.skill.record['connected'] or
                state.get('input_stale') or state.get('environment_fault') or state.get('localization_status','valid')!='valid' or
                spatial_context(state)!=blockage.get('cancel_context') or
                state.get('environment_epoch',0)!=blockage.get('cancel_environment_epoch') or
                self.skill.record['association_epoch']!=blockage.get('cancel_association_epoch')):
            return dict(status='refused',reason='recovery_navigation_context_changed')
        stop=self.skill.record.get('recovery_stop') or {}
        if (self.skill.record['handle'] is not None or stop.get('handle')!=handle or
                stop.get('source')!=state.get('source') or stop.get('context')!=spatial_context(state) or
                state.get('stopped') is not True):
            return dict(status='refused',reason='awaiting_confirmed_stop_after_blockage')
        return None

    def _remember_blockage_at_cancel(self):
        record=self.skill.record
        blockage=record.get('blockage') if record['status']=='blocked' else None
        goal=next_unfinished_goal(self.task_goals.goals)
        if (goal is None or record['handle'] is None or (goal.get('selected') or {}).get('handle')!=record['handle'] or
                self.navigation.scope not in ('manual','simulation','live') or record['stage_type']!='navigation' or
                record['status'] not in ('running','blocked') or
                not (blockage or goal['requirement'].get('nearby_stop'))):
            return
        try:
            feedback=self.navigation.snapshot()
        except (OSError,EOFError,ValueError):
            return  # Losing planning evidence must never prevent cancellation.
        stamp=feedback.get('stamp_s')
        if feedback.get('handle')!=record['handle'] or type(stamp) not in (int,float) or not math.isfinite(stamp):
            return
        latest=self.skill.current_planning_observation(feedback) or {}
        same_blockage=blockage is not None and self.skill.blockage_matches_feedback(blockage,feedback)
        proven=(same_blockage and blockage.get('current') is True and
                latest.get('status')=='blocked' and latest.get('kind') in ('destination_occupied','route_blocked') and
                blockage['source_stamp_s']<=latest['source_stamp_s']<=blockage['valid_until_s'])
        if proven:
            frozen=copy.deepcopy(latest)
            frozen.update({k:copy.deepcopy(blockage[k]) for k in ('first_source_stamp_s','observation_count') if k in blockage})
        elif same_blockage and blockage.get('kind')=='route_blocked' and goal['selected'].get('route'):
            # The planner can be between results when the cancellation arrives.
            # Keep the confirmed episode for rerouting without dating it as a new observation.
            frozen=copy.deepcopy(blockage)
        else:
            frozen={}
        frozen.update(handle=copy.deepcopy(record['handle']),current=proven,
                      route_index=feedback.get('route_index'),route_visits=copy.deepcopy(feedback.get('route_visits') or []),
                      route_map_bindings=copy.deepcopy(feedback.get('route_map_bindings')),
                      cancel_stamp_s=stamp,cancel_context=spatial_context(feedback),
                      cancel_environment_epoch=feedback.get('environment_epoch',0),
                      cancel_association_epoch=record['association_epoch'])
        record['recovery_cancel_stamp_s']=stamp
        goal['recovery_blockage']=frozen

    def cancel_navigation(self):
        from .seating import cancel_selection
        if self._applying_context is not None and not self.valid_context(self._applying_context,tool='cancel_navigation'):
            return dict(status='refused',reason='model_input_context_unavailable')
        cancel_selection(self)
        self._remember_blockage_at_cancel()
        result = self.skill.cancel()
        if self.skill.record['handle'] is not None:
            self.state['status'] = 'waiting_navigation'
        return result

    def _observation_key(self):
        if hasattr(self.navigation, 'observation_key'):
            return self.navigation.observation_key()
        if hasattr(self.navigation, 'current'):
            r = self.navigation.current.record
        elif hasattr(self.navigation, 'value'):
            r = self.navigation.value.get('observation') or {}
        else:
            value = self.navigation.observe() if hasattr(self.navigation, 'observe') else None
            r = {} if value is None else value.record
        return r.get('input_fingerprint')

    def _monitor_observation_key(self):
        """Use only a current RGB observation for the next conditional review."""
        if hasattr(self.navigation,'observation_record'):
            r=self.navigation.observation_record()
        elif hasattr(self.navigation,'current'):
            r=self.navigation.current.record
        elif hasattr(self.navigation,'observe'):
            observation=self.navigation.observe()
            r={} if observation is None else observation.record
        else:return None
        state=self.navigation.snapshot();stamp=r.get('stamp_s');now=state.get('stamp_s')
        rgb_stamp=(r.get('rgb') or {}).get('stamp_s')
        if ((r.get('rgb') or {}).get('status')!='valid' or
                r.get('clock_domain')!=state.get('clock_domain') or
                r.get('local_identity')!=spatial_context(state)['local_identity'] or
                state.get('map_binding') is not None and r.get('map_binding')!=state.get('map_binding') or
                state.get('input_stale') or state.get('localization_status','valid')!='valid' or
                type(stamp) not in (int,float) or type(now) not in (int,float) or not 0<=now-stamp<=3 or
                type(rgb_stamp) not in (int,float) or not 0<=now-rgb_stamp<=3):
            return None
        return observation_rgb_key(r)

    def _confirmed_live_hold(self, feedback):
        return (self.navigation.scope == 'live' and self.skill.record['status'] == 'held' and
                self.skill.record['handle'] is not None and feedback.get('handle') == self.skill.record['handle'] and
                feedback.get('stop_observation') is True and feedback.get('stopped') is True and
                feedback.get('chassis_state') == 'armed' and feedback.get('chassis_status_fresh') is True and
                not feedback.get('input_stale') and feedback.get('localization_status') == 'valid')

    def _confirmed_manual_idle(self, feedback):
        return (self.navigation.scope == 'manual' and self.skill.record['handle'] is None and
                feedback.get('stopped') is True and not feedback.get('input_stale') and
                feedback.get('localization_status') == 'valid' and feedback.get('origin_pose') is not None and
                feedback.get('origin_frame_id') == self.catalog.value['frame_id'])

    def _user_messages(self):
        return [self.state['instruction'], *(item['answer'] for item in self.state['clarifications'])]

    def _wait_for_continue(self,quote,*,after_goal=None):
        self.state.update(status='waiting_user',reason=quote,pending_continue=dict(instruction_quote=quote,after_goal=after_goal))

    def wait_for_event(self, event, instruction_quote=None):
        if instruction_quote is not None and event!='user_continue':
            return dict(status='refused',reason='instruction_quote_only_for_user_continue')
        if self.state.get('elevator_active'):
            if event not in ('monitor','observation'):
                return dict(status='refused',reason='independent_sensor_observation_expected')
            self.elevator.frame=None
            self.state['status']='waiting_monitor'
            return dict(status='waiting',event=event)
        if event in ('navigation','observation','monitor') and self.monitor.await_next_observation(
                observation_rgb_key(self.observation.record)
                if self.observation is not None and self._applying_context is not None else None):
            self.state.update(status='waiting_monitor',waiting_binding=None)
            return dict(status='waiting',event='monitor')
        if event == 'navigation':
            if self.skill.record['handle'] is None:
                return dict(status='available', navigation=self.skill.snapshot())
            self.state['status'] = 'waiting_navigation'
        elif event == 'observation':
            self.state.update(status='waiting_observation', waiting_binding=self._observation_key())
        elif event == 'monitor':
            if self.monitor.settings is None or all(self.monitor.settings.get(k) in (None,[]) for k in
                    ('interval_s','region_ids','progress_interval_s','distance_m','rotation_rad','stopped_s','timeout_s','continuous_region_id')):
                return dict(status='refused',reason='configure_monitor_trigger_first')
            self.state['status']='waiting_monitor'
        else:
            stage=next_unfinished_goal(self.task_goals.goals)
            planned_wait=stage['requirement'].get('wait_after') if stage else None
            if planned_wait and instruction_quote in (None,planned_wait):
                return dict(status='refused',reason='registered_wait_starts_after_complete_subtask')
            if not user_quoted(instruction_quote,self._user_messages()):
                return dict(status='refused',reason='user_continue_requires_explicit_user_instruction')
            if not self.observation_stop(self.navigation.snapshot()):
                return dict(status='refused', reason='parking_not_confirmed')
            self._wait_for_continue(instruction_quote)
        return dict(status='waiting', event=event)

    def ask_user(self, question):
        if self.skill.record['handle'] is not None and not self._confirmed_live_hold(self.navigation.snapshot()):
            return dict(status='refused', reason='cancel_and_confirm_navigation_first')
        self.state.update(status='needs_clarification', reason=question)
        return dict(status='waiting_user_answer', question=question)

    def fail_task(self, reason):
        return self.finish_task('failed',reason)

    def _final_passage_proof(self):
        if not self.task_goals.goals:
            return None
        goal = self.task_goals.goals[-1]
        if goal['status'] == 'completed' and goal['requirement'].get('stage_type') == 'assisted_passage':
            proof = (goal.get('completion') or {}).get('proof', {})
            if proof.get('source') == 'localized_passage_stop':
                return proof
        return None

    def finish_task(self, status, evidence):
        r = self.skill.record
        if status == 'failed':
            self.stop('failed', evidence)
            return dict(status=self.state['status'], reason=evidence)
        revision = self.state['revision']
        f = self.navigation.snapshot()
        live_arrival = (self.navigation.scope == 'live' and
                        (f.get('stop_observation') is True or self.skill.record['handle'] is None and
                         f.get('idle_stop_observation') is True) and
                        f.get('chassis_state') == 'armed' and f.get('chassis_status_fresh') is True)
        simulation_arrival = self.navigation.scope == 'simulation' and f.get('execution_feedback') is True
        manual_arrival = (self.navigation.scope == 'manual' and f.get('manual_arrival_observation') is True and
                          bool(r['completed']) and (f.get('manual_arrival_evidence') or f.get('manual_confirmation') or {}).get('handle') == r['completed'][-1]['handle'])
        last_goal=self.task_goals.goals[-1] if self.task_goals.goals else None
        manual_observation = (self._confirmed_manual_idle(f) and last_goal is not None and
                              last_goal['status']=='completed' and
                              last_goal['requirement'].get('stage_type')=='observation' and
                              (last_goal.get('completion') or {}).get('proof',{}).get('scope')=='manual')
        last_proof={} if last_goal is None else (last_goal.get('completion') or {}).get('proof',{})
        manual_elevator=(self._confirmed_manual_idle(f) and last_goal is not None and last_goal['status']=='completed' and
                         last_goal['requirement'].get('stage_type')=='elevator' and last_proof.get('status')=='completed' and
                         last_proof.get('destination_map_id')==(f.get('map_binding') or {}).get('map_id'))
        manual_follow=(self._confirmed_manual_idle(f) and last_goal is not None and
                       last_goal['requirement'].get('stage_type')=='follow' and f.get('stop_observation') and
                       last_proof.get('handle')==f.get('handle') and last_proof.get('agent_decision'))
        passage_idle = (self._confirmed_manual_idle(f) or self.navigation.scope == 'live' and r['handle'] is None and
                        f.get('goal_idle') is True and f.get('chassis_state') == 'disarmed' and
                        f.get('chassis_status_fresh') is True and f.get('origin_pose') is not None and
                        f.get('origin_frame_id') == self.catalog.value['frame_id'])
        passage_proof = self._final_passage_proof()
        passage_arrival = (passage_proof is not None and passage_idle and not f.get('environment_fault') and
                           passage_proof['context'] == spatial_context(f))
        held = self.navigation.scope == 'live' and r['status'] == 'held'
        if (not (simulation_arrival or live_arrival or manual_arrival or manual_observation or manual_elevator or manual_follow or passage_arrival) or (r['handle'] is not None and not held) or r['context_lost'] or
                not r['connected'] or not self.task_goals.resolved() or
                not f.get('stopped') or f.get('input_stale') or
                f.get('localization_status', 'valid') != 'valid'):
            return dict(status='refused', reason='task_execution_not_proven',
                        uncompleted_goals=[g['requirement']['goal_id'] for g in self.task_goals.goals if g['status']!='completed'])
        result_status='succeeded' if self.task_goals.finished() else 'partial'
        self.state.update(status=result_status, reason=evidence)
        if result_status=='succeeded':self.state['completed_revisions'].append(revision)
        manual_source=(f.get('manual_arrival_evidence') or f.get('manual_confirmation') or {}).get('source') if manual_arrival else None
        return dict(status=result_status, scope=self.navigation.scope, real_robot_success=False,
                    evidence_kind=('follow_condition_and_manual_stop' if manual_follow else
                                   'localized_passage_stop' if passage_arrival else
                                   'agent_elevator_judgment_and_destination_localization' if manual_elevator else
                                   'agent_visual_judgement_and_localization_stop_estimate' if manual_observation else
                                   ('automatic_localization_and_stop_estimate' if manual_source=='automatic_localization_and_stop_estimate'
                                    else 'operator_confirmation_and_localization_estimate') if manual_arrival else
                                   'localization_estimate' if live_arrival else 'simulation'),
                    completed_goals=[g['requirement']['goal_id'] for g in self.task_goals.goals if g['status']=='completed'],
                    skipped_goals=[g['requirement']['goal_id'] for g in self.task_goals.goals if g['status']=='skipped'])

    def stop(self, target, reason):
        from .seating import cancel_selection
        cancel_selection(self)
        self._pending_model_review = None
        self.seating_pending=None
        self.state.update(stop_target=target, reason=reason)
        if (self.state.get('assisted_passage') or {}).get('follow'):
            self.state['status'] = 'stopping'
            self._save('task_stop_requested')
            return
        if self.skill.record.get('pending_completion') is not None:
            self.skill.record['pending_completion'] = None
        if (self.skill.record['handle'] is None and self.skill.record['status']=='failed' and
                self.navigation.scope=='live' and getattr(self.navigation,'handle',None) is not None and
                (self.navigation.snapshot().get('follow_status') or {}).get('recovery_available') is True):
            self.skill.record['handle']=copy.deepcopy(self.navigation.handle)
            self.skill.record['status']='stopping';self.state['status']='stopping'
            try:self.navigation.cancel(self.navigation.handle)
            except (OSError,EOFError,ValueError) as error:
                self.store.event('navigation_stop_unconfirmed',dict(error_type=type(error).__name__,automatically_retried=False))
            self._save('task_stop_requested')
            return
        if self.skill.record['handle'] is not None:
            self.state['status'] = 'stopping'
            if self.skill.record['status'] != 'stopping':
                self.skill.cancel(reason=reason)
        else:
            self.state['status'] = target
        self._save('task_stop_requested')

    def event(self, name, text=None):
        s = self.state
        previous_revision = s['revision']
        if s['status'] in TERMINAL:
            raise ValueError('Task already terminal')
        if s.get('assisted_passage') and name != 'cancel':
            assisted_passage.event(self, name)
            return
        if s.get('elevator_active') and name=='replace':
            raise ValueError('Finish or cancel the elevator stage before replacing the task')
        if s.get('elevator_active') and name=='arrived':
            raise ValueError('Map arrival is unavailable while localization is paused')
        if (s.get('elevator_active') and name=='review' and s['status']=='waiting_monitor' and
                self.elevator.standard_attempted):
            self.elevator.reopen_manual_selection(self)
            return
        if (name == 'review' and s['status'] in ('ready','waiting_navigation','waiting_observation','waiting_monitor') and
                not self.skill.record['context_lost'] and self.skill.record['connected']):
            goal=next_unfinished_goal(self.task_goals.goals)
            if goal is None:raise ValueError('No current subtask to review')
            event=dict(goal_id=goal['requirement']['goal_id'],focus=goal['requirement'].get('description'),
                       handle=copy.deepcopy(self.skill.record.get('handle')),
                       reasons=[dict(kind='operator_review_requested',stamp_s=self.navigation.snapshot().get('stamp_s'))])
            self.monitor.note_trigger(event)
            s.update(status='ready',reason=None,waiting_binding=None)
            self._history('task_monitor',event)
            self.conversation.notice('task_monitor',**event)
            self.store.event('task_monitor_event',event)
            self.request_model_review()
        elif name == 'arrived' and self.navigation.scope == 'manual':
            goal=next_unfinished_goal(self.task_goals.goals)
            confirmation=self.navigation.confirm_arrival()
            self._history('user',dict(event='manual_arrival_confirmation',confirmation=confirmation))
            self.conversation.notice('manual_arrival_confirmation',confirmation=confirmation)
            if s['status']=='needs_clarification':s.update(status='ready',reason=None)
            self._save('manual_arrival_confirmation',confirmation)
        elif name in ('pause', 'cancel'):
            self.stop('paused' if name == 'pause' else 'cancelled', name)
        elif name == 'skip' and self.navigation.scope == 'manual':
            if s.get('pending_continue'):
                raise ValueError('Waiting for the requested continue signal before the next subtask')
            goal=next_unfinished_goal(self.task_goals.goals)
            if goal is None:raise ValueError('No current subtask to skip')
            if s.get('elevator_active') or goal['requirement'].get('stage_type')=='elevator':
                raise ValueError('Cannot skip an elevator stage; floor transition must be reconciled')
            if goal.get('assisted_passage_for'):
                raise ValueError('人工通行前需要在当前一侧停稳，不能跳过等候子任务')
            if s['status']=='stopping' or self.skill.record['context_lost']:
                raise ValueError('Cannot skip while navigation is stopping or its context is lost')
            s['pending_skip_goal']=goal['requirement']['goal_id']
            self.stop('skipping','operator_skipped_subtask')
            self._apply_skip()
        elif name == 'resume' and s['status'] == 'paused' and not self.skill.record['context_lost']:
            s.update(status='ready', reason=None)
            self._history('user', dict(event='resume'))
        elif name == 'continue' and s['status'] == 'waiting_user':
            s.update(status='ready', reason=None)
            goal_id=s.pop('pending_continue',{}).get('after_goal')
            if goal_id is not None:
                if self.task_goals.resolved():
                    completed=next(g['completion'] for g in self.task_goals.goals if g['requirement']['goal_id']==goal_id)
                    self._close_after_decision(goal_id,completed['semantic'].get('evidence') or '完成依据已记录，已收到继续口令')
                else:
                    self._enter_current_stage()
            self._history('user', dict(event='continue', source='user_event'))
        elif name == 'answer' and s['status'] == 'needs_clarification' and text and text.strip() and not self.skill.record['context_lost']:
            from .store import encode
            clarifications = [*s['clarifications'],dict(question=s['reason'],answer=text.strip())]
            if len(encode(clarifications).encode())>16384:
                raise ValueError('Clarification context exceeds 16384 bytes; replace with a concise complete instruction')
            s['clarifications'] = clarifications
            s.update(status='ready', reason=None)
            self._history('user', dict(event='answer', text=text.strip()))
        elif name == 'replace' and text and text.strip() and not self.skill.record['context_lost']:
            s['pending_instruction'] = text.strip()
            self.stop('replacing', 'user_replaced_instruction')
        else:
            raise ValueError('Event does not apply to current task')
        self._apply_replacement()
        if s.get('pending_continue') and s['status']=='ready':
            s.update(status='waiting_user',reason=s['pending_continue']['instruction_quote'])
        if s.get('elevator_active') and name in ('pause','resume','answer','review','continue'):
            self.elevator.frame=None
            self.monitor.reset_runtime()
            if s['status']=='ready':
                s['status']='waiting_monitor'
        if s['revision']==previous_revision:
            self.conversation.notice('user_event',event=name,text=text)
        self._save('user_event', dict(name=name, text=text))

    def _apply_replacement(self):
        s = self.state
        if s['status'] == 'replacing':
            s.pop('pending_continue',None)
            s.update(instruction=s['pending_instruction'], pending_instruction=None, revision=s['revision']+1,
                     status='ready', reason=None, clarifications=[])
            self.observation = None
            self.follow_reference = None
            self.saved_follow_references.clear()
            self.follow_preview_stage = None
            self.follow_loss = None
            self.spatial_view = None
            self.requested_bounds = None
            self.requested_static_crop = False
            self._clear_candidates()
            self.task_goals = TaskGoals(self.catalog,floor_catalogs=self.task_goals.floor_catalogs,
                                        live_elevator=self.navigation.scope=='live',
                                        assisted_passage_enabled=self.navigation.scope in ('manual', 'live'),
                                        follow_passage_enabled=self._follow_passage_enabled())
            self.monitor = TaskMonitor(self.catalog)
            self.conversation = self._new_conversation(s['instruction'])
            s['assistant_text'] = None
            self._history('user', dict(event='replacement', instruction=s['instruction']))

    def _apply_skip(self):
        s=self.state
        if s['status']!='skipping':return
        goal_id=s.pop('pending_skip_goal')
        goal=self.task_goals.current(goal_id)
        selected=(goal.get('selected') or {}).get('handle')
        if selected is not None and getattr(self.navigation,'handle',None)==selected:
            self.navigation.release_target(selected)
        self.task_goals.skip(goal_id)
        self.monitor=TaskMonitor(self.catalog)
        self.observation=self.spatial_view=None
        if goal['requirement'].get('stage_type') == 'follow':
            self.follow_reference = self.follow_loss = None
        self.requested_bounds=None;self.requested_static_crop=False
        self.presented_completion=None;self._clear_candidates()
        self._history('user',dict(event='subtask_skipped',goal_id=goal_id))
        self.conversation.notice('subtask_skipped',goal_id=goal_id,operator='user',completed=False)
        s.update(status='partial' if self.task_goals.resolved() else 'ready',
                 reason='operator_skipped_subtask' if self.task_goals.resolved() else None,waiting_binding=None,stop_target=None)
        if s['status']=='ready':self._enter_current_stage()
        self._save('subtask_skipped',dict(goal_id=goal_id,source='operator',completed=False))

    def _drain_manual_arrival_events(self):
        drain=getattr(self.navigation,'drain_arrival_events',None)
        if callable(drain):
            for event in drain():self.store.event(event['event'],event)

    def _start_elevator_observation(self, goal_id):
        ready=getattr(self,'elevator_start_ready',None)
        if ready is not None and not ready():
            return
        try:
            result=self.pause_map_localization(goal_id)
            if result.get('status')!='accepted':
                raise ValueError(result.get('reason','elevator_observation_start_refused'))
            if self.state['reason']=='starting_elevator_observation':
                self.state['reason']=None
            self._save('elevator_observation_started',dict(source='registered_elevator_stage',result=result))
        except (OSError,EOFError,ValueError,KeyError,TypeError) as error:
            self.state.update(status='needs_clarification',reason='elevator_observation_start_failed')
            self._save('elevator_observation_start_failed',dict(error_type=type(error).__name__,
                reason=str(error)[:240],automatically_retried=False))

    def _tick_live_elevator_departure(self, stage, feedback):
        if (stage is None or self.elevator is None or stage.get('destination_localization') or
                self.state['status'] not in ('ready','waiting_navigation','waiting_observation','waiting_monitor')):
            return False
        current = stage['requirement']
        departure_for = stage.get('elevator_departure_for')
        if departure_for:
            ride = next(goal['requirement'] for goal in self.task_goals.goals
                        if goal['requirement']['goal_id'] == departure_for)
        elif current.get('stage_type') == 'elevator':
            ride = current
        else:
            return False
        record = self.skill.record
        if record['handle'] is not None and record['status'] != 'held':
            return False
        evidence = elevator_departure_evidence(self, ride, feedback)
        if departure_for and evidence['status'] == 'outside':
            if self.state['reason'] == 'awaiting_source_elevator_stop':
                self.state.update(status='ready',reason=None)
                self._save('source_elevator_waiting_area_outside',evidence)
            return False
        if evidence['status'] == 'outside':
            self.state.update(status='needs_clarification',reason='outside_source_elevator_waiting_area')
            self._save('source_elevator_waiting_area_outside',evidence)
            return True
        waiting = 'starting_elevator_observation' if evidence['stopped'] else 'awaiting_source_elevator_stop'
        if self.state['reason'] != waiting:
            self.state.update(status='waiting_monitor',reason=waiting)
            self._save('awaiting_source_elevator_departure',evidence)
        if not evidence['stopped']:
            return True
        if departure_for:
            proof = dict(evidence, source='live_elevator_waiting_area', scope='live',physical_acceptance=False)
            if record['goal_id'] == current['goal_id'] and record['status'] == 'held' and record['completed']:
                last = record['completed'][-1]
                if last['goal_id'] == current['goal_id'] and last['handle'] == record['handle']:
                    proof['navigation_arrival'] = last
            self._complete_stage(current['goal_id'],proof,dict(inside_waiting_area=True,stopped=True),
                                 dict(source='measured_source_waiting_area'))
            self._save('elevator_waiting_area_confirmed',proof)
        self._start_elevator_observation(ride['goal_id'])
        return True

    def tick(self):
        s = self.state
        if s.get('assisted_passage') and s['status'] not in TERMINAL:
            assisted_passage.tick(self)
            return s
        if s.get('elevator_active'):
            if s['status'] in ('waiting_monitor','ready'):
                sample=self.elevator.poll(self)
                if sample is not None:
                    self.monitor.update_clock(sample['record']['stamp_s'],first_observation=True)
                    if self._wake_monitor():
                        self.elevator.frame=sample
            return s
        if s.get('waiting_floor_arm') and s['status'] not in TERMINAL:
            if s['status']=='paused':
                return s
            try:
                feedback=self.navigation.tick()
            except (OSError,EOFError,ValueError):
                feedback={}
            if (feedback.get('chassis_state')!='armed' or feedback.get('chassis_status_fresh') is not True or
                    feedback.get('input_stale') or feedback.get('localization_status')!='valid' or
                    feedback.get('origin_pose') is None or feedback.get('idle_stop_observation') is not True or
                    spatial_context(feedback)!=self.skill.context):
                s.update(status='waiting_monitor',reason='awaiting_destination_manual_arm')
                return s
            s.update(waiting_floor_arm=False,status='ready',reason=None)
            self._save('destination_floor_armed')
            return s
        stage=next_unfinished_goal(self.task_goals.goals)
        # In manual mode the operator can already be moving into the lift,
        # where the source-floor map may no longer produce valid localization.
        if (stage is not None and stage['requirement'].get('stage_type')=='elevator' and
                not stage.get('destination_localization') and self.elevator is not None and
                self.navigation.scope=='manual' and self.skill.record.get('handle') is None and
                not self.skill.record['association_waiting'] and
                s['status'] in ('ready','waiting_navigation','waiting_observation','waiting_monitor')):
            self._start_elevator_observation(stage['requirement']['goal_id'])
            return s
        self.navigation.want_follow_candidates = bool(stage and (
            stage['requirement'].get('stage_type') == 'follow' and self.skill.record['handle'] is None or
            self.follow_preview_stage is not None and stage.get('binding') == self.follow_preview_stage and
            self._can_preview_follow_target(stage)))
        association_epoch=self.skill.record['association_epoch']
        was_association_waiting=self.skill.record['association_waiting']
        pending_blockage=self.skill.record.get('blockage') or {}
        awaiting_blockage=(s['status'] in ('waiting_navigation','waiting_monitor','waiting_observation') and
                           pending_blockage.get('current') is False)
        changed = self.skill.tick(allow_disarmed_idle=self._final_passage_proof() is not None)
        updated_blockage=self.skill.record.get('blockage') or {}
        changed=(changed or awaiting_blockage and updated_blockage.get('current') is True and
                 updated_blockage.get('episode')==pending_blockage.get('episode'))
        feedback=self.navigation.snapshot()
        association_waiting=self.skill.record['association_waiting']
        if (association_epoch!=self.skill.record['association_epoch'] or
                was_association_waiting and not association_waiting):
            self.observation=self.spatial_view=self.presented_completion=None
            self._clear_candidates()
            self.monitor.reset_runtime()
            if not association_waiting and not self.skill.record['context_lost']:
                if self.memory is not None:self.memory.invalidate(**spatial_context(feedback))
                self.conversation.notice('navigation_association_recovered',phase_preserved=True,new_evidence_required=True)
                self._save('task_association_recovered')
        if association_waiting and s['status'] not in ('stopping',*TERMINAL):
            return s
        epoch=feedback.get('environment_epoch',0)
        if epoch!=self.environment_epoch:
            self.environment_epoch=epoch
            self.observation=self.spatial_view=self.presented_completion=None
            self._clear_candidates()
            self.monitor.reset_runtime()
            self._save('navigation_environment_reset',dict(epoch=epoch,reason=feedback.get('environment_fault') or 'environment_changed'))
        if (feedback.get('environment_fault') and self.skill.record['connected'] and
                not self.skill.record['context_lost'] and s['status'] not in TERMINAL):
            return s
        if assisted_passage.maybe_start_follow(self, stage, feedback):
            assisted_passage.tick(self)
            return s
        if (self.navigation.scope=='live' and self.skill.record['connected'] and
                not self.skill.record['context_lost'] and self._tick_live_elevator_departure(stage,feedback)):
            return s
        if self.seating_active is not None:
            seating_viewpoint = 'observation_pose' in self.seating_active
            from .seating import poll_navigation
            try:poll_navigation(self)
            except (ValueError,KeyError,TypeError,OSError,EOFError) as error:
                self.stop('needs_clarification','seating_update_unavailable')
                self._save('seating_update_unavailable',dict(error_type=type(error).__name__))
            if seating_viewpoint:
                return s
        if self.seating_pending is not None:
            if s['status']=='waiting_seating' and self.skill.record['connected'] and not self.skill.record['context_lost']:
                from .seating import poll_selection
                try:
                    poll_selection(self)
                except (ValueError,KeyError,TypeError,OSError,EOFError) as error:
                    self.stop('needs_clarification','seating_selection_unavailable')
                    self._save('seating_selection_unavailable',dict(error_type=type(error).__name__))
                return s
            from .seating import cancel_selection
            cancel_selection(self)
            if s['status']=='waiting_seating':
                s.update(status='needs_clarification',reason='seating_navigation_context_lost')
        self._drain_manual_arrival_events()
        self.trajectory.update(self.navigation.snapshot(),self.catalog.value.get('frame_id'),
                               map_snapshot_id=self.catalog.value.get('map_snapshot_id'),
                               localization_map_id=self.catalog.value.get('localization_map_id'))
        r = self.skill.record
        if stage is not None and r['handle'] is None and self.observation_stop(feedback):
            selected=stage.get('selected') or {}
            blockage=route_replacement_evidence(stage)
            if blockage is not None and self.navigation_replacement_gate(stage) is None:
                self._archive_route_attempt(stage,selected,feedback,blockage)
        if r['stage_type']=='follow' and r['status']=='failed' and r['goal_id'] is not None:
            self._remember_follow_loss(r['goal_id'])
        if s['status'] in ('ready','waiting_navigation','waiting_monitor') and not r['context_lost'] and r['connected']:
            stage = next_unfinished_goal(self.task_goals.goals)
            proof = r['completed'][-1] if r['completed'] else {}
            if (stage and proof.get('agent_decision') and stage['requirement']['goal_id']==proof['goal_id'] and
                    (stage.get('selected') or {}).get('handle')==proof['handle'] and
                    proof['handle']['plan_revision']==s['revision'] and self._follow_stop_confirmed(proof)):
                s.update(status='ready',reason=None)
                self._complete_stage(proof['goal_id'],proof,dict(follow_stopped=True),proof['semantic'])
                self._close_after_decision(proof['goal_id'],proof['agent_decision'])
                self._save('follow_stop_confirmed')
                return s
            if s.get('reason')=='awaiting_final_stop' and self.task_goals.resolved():
                semantic=self.task_goals.goals[-1]['completion']['semantic']
                self.finish_task('succeeded',semantic.get('evidence') or '末段完成依据已记录，已确认停稳')
                if s['status'] in ('succeeded','partial'):
                    self._save('final_stop_confirmed')
                return s
        if not r['connected'] and s['status'] == 'ready':
            s.update(status='waiting_navigation' if r['handle'] else 'needs_clarification', reason='navigation_connection_lost')
            self._save('task_connection_lost')
        lost_reason = r.get('reason') if r.get('reason') in ('chassis_disarmed_or_status_unavailable','operator_goal_preempted_agent') else 'spatial_context_changed'
        if r['context_lost'] and s['status'] not in TERMINAL and s.get('reason') != lost_reason:
            if self.memory is not None:
                self.memory.invalidate(**spatial_context(self.navigation.snapshot()))
            # Navigation has already requested cancellation. Never resend it.
            target = 'cancelled' if s.get('stop_target') == 'cancelled' else 'needs_clarification'
            s.update(status='stopping' if r['handle'] else target,
                     stop_target=target, reason=lost_reason)
            self._save('task_context_lost')
        if s['status'] == 'stopping' and r['handle'] is None:
            s['status'] = s['stop_target']
            self._apply_replacement()
            self._apply_skip()
            self._save('task_stop_confirmed')
        elif ((s['status'] in ('waiting_navigation','waiting_monitor') and changed) or
              (s['status']=='waiting_navigation' and r['handle'] is None) or
              (s['status']=='waiting_observation' and changed and r['status']=='blocked')):
            s['status'] = 'ready'
            self._history('navigation', self.skill.snapshot())
            self.conversation.notice('navigation_event',navigation=self.navigation_summary())
            self._save('navigation_event')
        elif s['status'] == 'waiting_observation' and self._observation_key() != s['waiting_binding']:
            s['status'] = 'ready'
            self.observation = None
            self._history('observation_event', dict(binding=self._observation_key()))
            self.conversation.notice('observation_event',binding=self._observation_key())
            self._save('observation_event')
        elif changed:
            self._history('navigation', self.skill.snapshot())
            self.conversation.notice('navigation_event',navigation=self.navigation_summary())
            self._save('navigation_event')
        stage=next_unfinished_goal(self.task_goals.goals)
        if (changed and stage is not None and stage['requirement']['goal_id']==r.get('goal_id') and
                not r.get('context_lost')):
            trigger=dict(goal_id=r['goal_id'],focus=(self.monitor.settings or {}).get('focus'),
                         handle=copy.deepcopy(r.get('handle')),
                         reasons=[dict(kind='navigation_state_changed',status=r['status'],reason=r.get('reason'),
                                       stamp_s=self.navigation.snapshot().get('stamp_s'))])
            if r['stage_type']=='follow' and r['handle'] is not None:
                trigger['reasons'][0]['follow_phase']=self.skill.follow_phase
            if r['status']=='blocked' and r.get('blockage'):
                trigger['reasons'][0]['blockage']=copy.deepcopy(r['blockage'])
            self.monitor.note_trigger(trigger)
            self.conversation.notice('task_monitor',**trigger)
            self.store.event('task_monitor_event',trigger)
            if r['status'] in ('succeeded', 'held'):
                self.request_model_review()
        monitor_feedback = self.navigation.snapshot()
        if (s['status']=='waiting_monitor' and r['handle'] is None and
                (self.monitor.settings or {}).get('goal_id') is not None):
            self.monitor.update_idle(self.monitor.settings['goal_id'],monitor_feedback)
        elif (spatial_context(monitor_feedback) != self.skill.context or
                monitor_feedback.get('source') != self.skill.initial.get('source')):
            self.monitor.reset_runtime()
        else:
            self.monitor.update(r, monitor_feedback)
        if self.monitor.review_phase=='waiting_observation':
            self.monitor.observe(self._monitor_observation_key(),monitor_feedback.get('stamp_s'))
        self._wake_monitor()
        return s

    def _wake_monitor(self):
        if self.state['status'] not in ('waiting_navigation','waiting_observation','waiting_monitor'):
            return False
        event=self.monitor.take()
        if event is None:return False
        self.state.update(status='ready',waiting_binding=None)
        if not self.state.get('elevator_active'):
            self._history('task_monitor',event)
            self.conversation.notice('task_monitor',**event)
            self._save('task_monitor_event',event)
            stage = next_unfinished_goal(self.task_goals.goals)
            if stage is not None and stage['requirement']['goal_id'] == event['goal_id']:
                self.request_model_review()
        return True

    def _model_review_binding(self, stage):
        record = self.skill.record
        return (self.state['revision'], stage['binding'], copy.deepcopy(record['handle']),
                record['status'], record['association_epoch'], self.environment_epoch, self.monitor.region_epoch)

    def request_model_review(self):
        stage = next_unfinished_goal(self.task_goals.goals)
        if stage is not None:
            self._pending_model_review = self._model_review_binding(stage)

    def take_model_phase(self, payload):
        """Choose an effort using current task state and newly triggered reviews."""
        pending, self._pending_model_review = self._pending_model_review, None
        if not self.task_goals.goals:
            return 'registration'
        if payload.get('ride_inputs'):
            return 'monitor'
        stage = next_unfinished_goal(self.task_goals.goals)
        if stage is None:
            return 'execution'
        if pending == self._model_review_binding(stage):
            return 'monitor'
        requirement = stage['requirement']
        goal_id = requirement['goal_id']
        if (self.monitor.review_phase == 'reviewing' and
                (self.monitor.settings or {}).get('goal_id') == goal_id):
            return 'monitor'
        current = payload['current_state']
        record = self.skill.record
        if record['goal_id'] == goal_id and record['follow_ready'] and follow_supervision_active(record):
            feedback = current['navigation']['feedback']
            follow = feedback.get('follow_status') or {}
            if (follow.get('handle') == record['handle'] and follow.get('status') in ('running', 'searching') and
                    not feedback.get('input_stale') and feedback.get('localization_status', 'valid') == 'valid'):
                return 'monitor'
        evidence = current.get('completion_evidence', {})
        if requirement.get('stage_type') == 'observation' and evidence.get('rgb'):
            return 'monitor'
        arrival_handle = evidence.get('handle')
        review = stage.get('visual_review') or {}
        required_review = stage.get('required_visual_review') or {}
        if arrival_handle is not None and evidence.get('rgb'):
            if requirement.get('semantic_conditions'):
                if required_review.get('handle') != arrival_handle:
                    return 'monitor'
                if required_review['result'] != 'satisfied':
                    return 'execution'
            if requirement.get('visual_preferences') and (
                    review.get('handle') != arrival_handle or review.get('priority') != 'preferred'):
                return 'monitor'
        return 'execution'

    def _follow_stop_confirmed(self,proof):
        state=self.navigation.snapshot()
        return (self._confirmed_live_hold(state) or self._confirmed_manual_idle(state) and
                state.get('stop_observation') and state.get('handle')==proof['handle'])

    def navigation_summary(self):
        record = self.skill.record
        feedback = self.navigation.snapshot()
        fields = ('stamp_s','clock_domain','source','session_id','generation','frame_id','pose','velocity',
                  'origin_pose','origin_frame_id','map_binding','localization_status','input_stale','stopped','execution_feedback',
                  'route_index','route_count','manual_arrival_observation','manual_arrival_invalidation',
                  'planning_status','planning_reason','follow_status','environment_fault')
        return dict({key:copy.deepcopy(record[key]) for key in
                    ('status','stage_type','goal_id','handle','selected_pose','reason','context_lost','connected','association_waiting')},
                    follow_phase=self.skill.follow_phase if record['stage_type']=='follow' and record['handle'] is not None else None,
                    blockage=copy.deepcopy(record.get('blockage')) if record['status']=='blocked' else None,
                    feedback={key:copy.deepcopy(feedback[key]) for key in fields if key in feedback},
                    last_completion=copy.deepcopy(record['completed'][-1:]))

    def prompt(self):
        ride=self.elevator if self.state.get('elevator_active') else None
        if ride is None:
            self.prepare_reference()
            self.prepare_current_images()
        s, now = self.state, self.navigation.snapshot()
        goals = self.task_goals.goals
        stage = copy.deepcopy(next_unfinished_goal(goals))
        current = dict(task_id=s['task_id'],revision=s['revision'],status=s['status'],reason=s['reason'],scope=self.navigation.scope,
            clarifications=copy.deepcopy(s['clarifications']),
            task_goals=[dict(goal_id=g['requirement']['goal_id'],status=g['status']) for g in goals],
            next_goal_id=stage['requirement']['goal_id'] if stage else None,
            stage_entered=stage.get('entered') if stage else None,
            navigation=self.navigation_summary(), task_monitor=self.monitor.snapshot(), follow_reference=copy.deepcopy(self.follow_reference),
            follow_loss=copy.deepcopy(self.follow_loss),
            map=dict(condition=self.catalog.condition,frame_id=self.catalog.value['frame_id'],
                     catalog_fingerprint=self.catalog.fingerprint),
            recent_model_tool_choices=[] if self.memory is None else self.memory.recall(
                place_ids=[*self.catalog.places,''],now=now['stamp_s'],clock_domain=now['clock_domain']))
        current['can_preview_follow_target'] = self._can_preview_follow_target(stage)
        current['follow_passage_available'] = self._follow_passage_enabled() and RIDGE_ID in passage_sites(self.catalog)
        current['saved_follow_references'] = [
            dict(reference_id=record['reference_id'], description=record['description'],
                 source_goal_id=record['goal_id'], historical_only=True)
            for record in self.saved_follow_references.values()
        ]
        if self.navigation.scope == 'manual':
            current['execution_mode'] = dict(mode='operator_driven',
                meaning='目标或少量有序途经点交给操作者使用原车手柄移动，程序不控制底盘；中间经过点无须停车或模型逐点决策，终点根据当前定位与持续停稳估计自动检查，人工确认是备用方式；结合途经记录、实际轨迹和当前观察判断任务。')
        elif self.navigation.scope == 'shadow':
            current['execution_mode'] = dict(mode='nonexecuting_shadow',
                meaning='只观察记录或回放并生成建议，不控制底盘；记录中的运动不能证明建议已执行或目标已到达。')
        if len(self.task_goals.floor_catalogs)>1:
            current['cross_floor']=dict(current_floor=self.catalog.value['floor_id'],
                                        available_floors=list(self.task_goals.floor_catalogs))
            if self.navigation.scope=='live':
                current['cross_floor']['supported_elevator_transitions']=[dict(floor_id=source,to_floor=destination,
                    source_waiting_region_id=region) for (source,destination),region in LIVE_ELEVATOR_DEPARTURES.items()
                    if source in self.task_goals.floor_catalogs and destination in self.task_goals.floor_catalogs and
                    region in self.task_goals.floor_catalogs[source].regions]
        current['keyframes'] = self.keyframes.index(s['revision'])
        self.presented_completion = None
        if stage is not None and ride is None:
            facts,proof = stage_evidence(self,stage)
            current['completion_evidence'] = facts
            if not facts['missing']:
                self.presented_completion = self._offer_identity(stage,proof,facts)
        current['recent_candidate_checks'] = copy.deepcopy(self.candidate_checks)
        current['requirements_registered'] = bool(goals)
        current['robot_context'] = robot_context(self.navigation)
        current['selected_goal'] = None
        if stage:
            selected = stage['selected']
            requirement = stage['requirement']
            area = self._passage_waiting_area(stage, now)
            if area is not None:
                current['passage_waiting_area'] = area
            adjustment = self.task_goals.visual_adjustment_state(stage)
            review = adjustment['review']
            after_initial = bool((selected and selected.get('initial_yaw_released')) or
                                 (adjustment['remaining'] > 0 and review and
                                  review['result'] in ('not_satisfied','partly_satisfied')))
            selection = None
            if selected is not None:
                selection = {k:selected[k] for k in ('pose','orientation_source','view_id')}
                if 'route' in selected:
                    selection['route'] = {k:selected['route'].get(k) for k in ('waypoints','final_yaw','waypoint_reason')}
            current['selected_goal'] = dict(goal_id=current['next_goal_id'],selection=selection,
                allowed_orientation_sources=self.task_goals.orientation_sources(requirement,visual_adjustment=after_initial))
            if (requirement.get('stage_type') == 'seating' and self.seating_active is None and
                    self.seating_pending is None):
                current['seating_start'] = dict(table_id=requirement.get('table_id'), stopped=self.observation_stop(now))
            if stage.get('route_attempts'):
                current['selected_goal']['route_attempts'] = [dict(handle=item['handle'],
                    waypoints=item['route']['waypoints'],final_yaw=item['route']['final_yaw'],
                    failed_index=item['failed_index'],blocked_position=item['blocked_position'],
                    reason=item['reason'],visits=[{key:visit[key] for key in ('index','waypoint','pose','stamp_s')}
                                                   for visit in item['visits']]) for item in stage['route_attempts']]
                if stage['requirement']['kind']=='sequence':
                    from .route import visited_checkpoints
                    checkpoints=stage['requirement']['checkpoints']
                    count=visited_checkpoints(stage['route_attempts'],checkpoints,self.task_goals.checkpoint_met,
                                              context=spatial_context(now),
                                              handle=selected.get('handle') if selected is not None else None)
                    current['selected_goal']['historical_checkpoint_count']=count
            if requirement['kind'] in ('point','region','reference'):
                current['selected_goal']['heading_required']=goal_requires_heading(requirement,visual_adjustment=after_initial)
                if requirement['kind']=='point':
                    permission = self.task_goals.nearby_stop_distance(requirement)
                    original = self.task_goals.point_xy(requirement)
                    current['selected_goal']['original_position'] = original
                    heading = self.task_goals.heading_field(requirement)
                    if selection is None and (heading in requirement or not goal_requires_heading(requirement)):
                        current['selected_goal']['initial_pose'] = list(original)
                        if heading in requirement:
                            current['selected_goal']['initial_pose'].append(requirement[heading])
                        if requirement['target_id']:
                            current['selected_goal']['initial_point_id'] = requirement['target_id']
                    current['selected_goal']['nearby_stop_distance_m'] = permission or None
                    current['selected_goal']['nearby_stop_allows_visual_reselection'] = bool(
                        requirement.get('nearby_stop',{}).get('allow_visual_reselection'))
                    if selection is not None and selected.get('nearby_stop'):
                        selection['nearby_stop'] = selected['nearby_stop']
                if requirement.get('semantic_conditions') or requirement.get('visual_preferences'):
                    if review:
                        adjustment['review'] = {k:review[k] for k in ('goal_id','priority','result','evidence','condition_met',
                            'observation_id','source_stamp_s','pose') if k in review}
                    adjustment['requires_review'] = self._visual_adjustment_requires_review(stage)
                    current['selected_goal']['visual_adjustment'] = adjustment
        current['last_tool_feedback'] = None
        for entry in reversed(s['history']):
            if entry['kind']=='tool' and entry['revision']==s['revision']:
                value = entry['value'];result = value['result']
                current['last_tool_feedback'] = dict(tool=value['call']['tool'],
                    **{k:copy.deepcopy(result[k]) for k in ('status','reason','error_type','checks','conditions','diagnostics',
                        'details','guidance','arrival_invalidation','distinct_waypoints','explanation',
                        'allowed_next_actions') if k in result})
                break
        origin = copy.deepcopy(s['task_start']) if self.catalog.condition=='complete' else None
        if origin is not None and s.get('initial_floor')!=self.catalog.value.get('floor_id'):
            origin=None
        if origin is not None:
            origin['display_id'] = next(p['display_id'] for p in self.catalog.annotations()['points'] if p['place_id']=='mission_start')
        current['task_start'] = origin
        messages = self.conversation.messages()
        attachments = self.keyframes.attachments(messages,s['revision'])
        follow_image=None
        if (stage is not None and stage['requirement'].get('stage_type')=='follow' and
                self.follow_reference is not None and
                self.follow_reference['reference_id'] not in self.saved_follow_references):
            saved=self.store.read_follow_reference(s['task_id'],s['revision'],self.follow_reference['goal_id'],self.follow_reference['reference_id'])
            if saved is not None:
                follow_image=(saved[0],saved[2])
                attachments=dict(list(attachments.items())[-1:])
        current['visible_keyframe_ids'] = list(attachments)
        if ride is not None:
            feedback=dict(stamp_s=ride.frame['record']['stamp_s'],clock_domain='ros_time',
                          localization_status='paused',input_stale=True)
            current.update(navigation=dict(feedback=feedback),task_start=None,recent_model_tool_choices=[],
                           ride=dict(status=ride.transition.status,last_attempt=ride.last_attempt,
                                     previous_feedback=getattr(ride,'feedback',None)))
            standard=getattr(ride,'standard',None)
            if standard is not None:
                current['ride']['standard_start']=dict(floor_id=ride.transition.to_floor,reference='rslidar',
                    pose_rpy_xyz=copy.deepcopy(standard['pose_rpy_xyz']),
                    reference_lidar_pose_xyz_yaw=copy.deepcopy(ride.standard_reference[0]['lidar_in_map']),
                    meaning='用户指定的标准起点初值；参考图是历史观察，不能证明当前位置或定位成功。')
            attachments={}
        return dict(messages=messages,current_state=current,reference_map=None if ride else self.reference_map,
                    model_reference_names=self.model_reference_names,
                    ride_inputs=ride.attachments() if ride else None,keyframes=attachments,
                    follow_reference_image=follow_image,input_status=copy.deepcopy(self.input_status))
