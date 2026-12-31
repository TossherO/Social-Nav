"""The four policies share the real session, skill, cancellation and spatial revalidation."""
import copy
import math
from time import perf_counter

from ..core.session import AgentSession, next_unfinished_goal
from ..core.store import encode
from ..core.assisted_passage import reuse_waiting_stop
from .protocol import Projection, RequestPolicy, validate_extended
from .plans import normalized, angle, platform_departure, dining_destination
from ..passage_site import RIDGE_ID
from .data import digest, require
from .batch import SHOP_VIEW_M, shop_distance


def measured(state):
    pose=state.get('origin_pose')
    if (state.get('stopped') and not state.get('input_stale') and state.get('localization_status')=='valid'
            and pose is not None and len(pose)==3 and all(math.isfinite(x) for x in pose)):
        return list(pose)


def permitted(authority, destination):
    from ..core.tasks import inside
    xy=destination['pose'][:2]
    if 'radius_m' in authority and math.dist(xy,authority['center'])>authority['radius_m']:
        return False
    if authority.get('allowed_areas') and not any(inside(xy,p) for p in authority['allowed_areas']):
        return False
    if authority.get('shop_polygons'):
        return 0 < shop_distance(xy,authority['shop_polygons']) <= SHOP_VIEW_M
    return True


class TrialSession(AgentSession):
    validate_tool=staticmethod(validate_extended)

    def __init__(self,*args,profile,authority,freeze=None,clock=perf_counter,max_gap=None,**kwargs):
        require(profile in ('full','basic','incremental','model_only'),'未知策略')
        self.profile=profile
        self.direct=profile in ('basic','model_only')
        self.authority=authority
        self.freeze=freeze
        self.clock=clock
        self.max_gap=max_gap
        self.proposals=[]
        self.specs={}
        self.measured_stops={}
        self.reading_views={}
        self.reading_choice=None
        self.stage_clock=None
        self.appointment=None
        self.last_stage=False
        self.action_number=1
        self.intent=None
        self.revision_text=None
        self.loaded=False
        super().__init__(*args,use_memory=not self.direct,**kwargs)
        # A single visual stage can cover the preferred shop and all alternatives.
        shops = self.authority.get('shop_names')
        if shops:
            self.task_goals.visual_adjustment_limit += len(set(shops)) - 1
        self.ridge_pending=(profile in ('full','basic') and self.navigation.scope in ('live','shadow')
                            and platform_departure(self.catalog))

    def current(self):
        return next_unfinished_goal(self.task_goals.goals)

    def reading_phase(self):
        if self.authority.get('reading_stops'):
            if not self.proposals:
                return 'plan'
            current=self.current()
            for phase,goal in zip(('first','second','compare','return'),self.task_goals.goals):
                if goal is current:
                    return phase

    def _held_stop(self):
        record=self.skill.record
        if self.navigation.scope=='live' and record['status']=='held' and record['completed']:
            proof=record['completed'][-1]
            if proof['handle']==record['handle']:
                return proof.get('stop_stamp_s')

    def ready_for_request(self, _actor):
        """All live profiles see the same post-stop camera evidence."""
        stop=self._held_stop()
        if stop is None:
            return True
        rgb=self.navigation.observation_record().get('rgb') or {}
        stamp=rgb.get('stamp_s')
        now=self.navigation.snapshot()['stamp_s']
        # Keep the trial responsive if the camera stops publishing.
        return now-stop>=3. or (rgb.get('status')=='valid' and type(stamp) in (int,float) and stop<stamp<=now)

    def observe_scene(self, with_follow_candidates=False):
        result=super().observe_scene(with_follow_candidates)
        stop=self._held_stop()
        if stop is not None and result['status']=='available' and self.observation.record['rgb']['stamp_s']<=stop:
            self.observation=None
            return dict(status='unavailable',reason='awaiting_post_stop_rgb')
        return result

    def mode(self):
        if self.direct:
            return 'direct'
        if not self.proposals:
            return 'initial'
        if self.profile=='incremental' and not self.current() and not self.state.get('pending_continue'):
            return 'append'
        return 'execution'

    def request_is_registration(self):
        return self.mode() in ('initial','append')

    def take_model_phase(self,payload):
        if self.direct:
            return 'execution'
        return 'registration' if self.mode() in ('initial','append') else super().take_model_phase(payload)

    def record_task(self, goals, *, last_stage=False, enter=True):
        require(not self.direct and self.mode() in ('initial','append'),'不允许重复登记')
        if self.profile=='incremental':
            require(len(goals)==1,'一次只能提交一项')
        elif last_stage:
            raise ValueError('last_stage only for incremental planning')
        return self._register(goals,last_stage,enter)

    def load_plan(self,plan):
        require(self.profile in ('full','model_only') and not self.proposals and not self.skill.record['handle'],
                '只能向全新会话导入共同计划')
        self.state['clarifications']=copy.deepcopy(plan['known_dialogue'])
        self.loaded=True
        self._register(plan['proposal'],True,True)
        self._save('shared_plan_loaded',dict(digest=plan['plan_digest']))

    def _register(self,goals,last,enter):
        require((self.skill.record['handle'] is None or self.proposals and self.skill.record['status']=='held')
                and not self.state.get('pending_continue'),'尚未允许规划')
        proposals=self.proposals+copy.deepcopy(goals)
        clean,stages,conditions=normalized(self.catalog,proposals,self._user_messages(),
                                          self.authority.get('reading_stops'))
        if any(g['stage']=='assisted_passage' for g in clean):
            require(self.ridge_pending and self.profile=='full','此场次不支持人工通行')
        first=not self.proposals
        if not first:
            require(self.task_goals.finished() and self.mode()=='append' and len(stages)==len(self.proposals)+1,
                    '未完成上一阶段')
        if first:
            result=super().record_task(clean,enter=False)
            if self.freeze and not self.loaded:
                self.freeze(self,proposals,stages,conditions)
        else:
            self.task_goals.goals.append(stages[-1])
            self.state['plan_revision']=len(proposals)
            result=dict(status='recorded',goal=stages[-1]['requirement'])
            self.conversation.notice('stage_added',requirement=stages[-1]['requirement'])
        self.proposals,self.specs,self.last_stage=proposals,conditions,last
        self.state['plan_revision']=len(proposals) if self.profile=='incremental' else 1
        if conditions:
            self.conversation.notice('stage_conditions',conditions=conditions)
        self.store.event('plan_accepted',dict(revision=self.state['plan_revision'],initial=first,
                         proposal=goals,requirements=self.task_goals.execution_plan(),elapsed=self.clock()))
        if enter:
            self._enter_current_stage()
        return result

    def _enter_current_stage(self):
        self.appointment=None
        stage=self.current()
        if stage is None:
            return
        req=stage['requirement']
        spec=self.specs.get(req['goal_id'],{})
        self.stage_clock=None
        self.timer_invalid=False
        self.timer_sent=False
        self.elapsed=None
        self.last_stamp=None
        self.relative_yaw=None
        if 'heading_from' in spec:
            ref=spec['heading_from']
            pose=self.measured_stops.get(ref['goal_id'])
            if pose:
                self.relative_yaw=angle(pose[2]+ref['offset_rad'])
                if not self.direct:
                    req['required_yaw']=self.relative_yaw
        if not self.direct or req.get('stage_type')=='assisted_passage':
            super()._enter_current_stage()
        else:
            f=self.navigation.snapshot()
            stage['entered']=dict(stamp_s=f['stamp_s'],clock_domain=f['clock_domain'])
        self.store.event('stage_entered',dict(goal_id=req['goal_id'],entered=stage['entered']))
        self._update_clock(self.navigation.snapshot())

    def _update_clock(self,f):
        stage=self.current()
        # A preplanned next stage remains pending until the operator says continue.
        if stage is None or not stage.get('entered'):
            return
        stamp=f.get('stamp_s')
        if stamp is None or f.get('input_stale') or f.get('clock_domain')!=stage['entered']['clock_domain']:
            self.elapsed=None
            if self.stage_clock is not None and self.max_gap:
                self.timer_invalid=True
            return
        if self.last_stamp is not None and (stamp<self.last_stamp or (
                self.max_gap and self.stage_clock is not None and stamp-self.last_stamp>self.max_gap)):
            self.timer_invalid=True
        self.last_stamp=stamp
        if self.stage_clock is None and measured(f) and self.observation_stop(f):
            self.stage_clock=stamp
            self.store.event('stage_clock_started',dict(stamp_s=stamp,goal_id=stage['requirement']['goal_id']))
        self.elapsed=None if self.timer_invalid or self.stage_clock is None else stamp-self.stage_clock
        limit=self.specs.get(stage['requirement']['goal_id'],{}).get('wait_s')
        if limit and not self.direct and not self.timer_sent and self.elapsed is not None and self.elapsed>=limit:
            self.timer_sent=True
            if self.state['status']=='waiting_monitor':
                self.state.update(status='ready',waiting_binding=None)
            self.conversation.notice('timed_review',elapsed_s=self.elapsed)
            self.store.event('timed_review_due',dict(source='monitor',stamp_s=stamp,elapsed_s=self.elapsed))

    def _update_monitor(self,changed,feedback):
        self._update_clock(feedback)
        if not self.direct:
            super()._update_monitor(changed,feedback)
        if self.appointment is not None:
            if self.state['status'] not in ('waiting_navigation','waiting_monitor'):
                self.appointment=None
            elif self.clock()>=self.appointment:
                self.appointment=None
                self.state.update(status='ready',waiting_binding=None)
                self.conversation.notice('scheduled_query',stamp_s=feedback.get('stamp_s'))
                self._save('scheduled_query',dict(source='model',stamp_s=feedback.get('stamp_s')))

    def wait_for_event(self,event,instruction_quote=None,seconds=None):
        goal=(self.current() or {}).get('requirement',{}).get('goal_id')
        if not self.direct and event=='monitor' and 'wait_s' in self.specs.get(goal,{}):
            if self.timer_sent:
                return dict(status='available',elapsed_s=self.elapsed)
            self.state['status']='waiting_monitor'
            return dict(status='waiting',event=event)
        if event=='timer':
            self.appointment=self.clock()+seconds
            self.state['status']='waiting_monitor'
            return dict(status='waiting',event=event,seconds=seconds)
        return super().wait_for_event(event,instruction_quote)

    def _close_after_decision(self,goal_id,evidence):
        if self.profile=='basic':
            return dict(status='completed',goal_id=goal_id,task_status=self.state['status'])
        if self.profile=='incremental' and not self.last_stage:
            return dict(status='completed',goal_id=goal_id,task_status=self.state['status'])
        return super()._close_after_decision(goal_id,evidence)

    def _complete_stage(self,goal_id,proof,checks,semantic):
        crossing=self.task_goals.current(goal_id)['requirement'].get('stage_type')=='assisted_passage'
        self._remember_stop(goal_id)
        super()._complete_stage(goal_id,proof,checks,semantic)
        if crossing:
            self.ridge_pending=False
            if self.profile=='basic':
                self.action_number+=1

    def _remember_stop(self,goal_id):
        state=self.navigation.snapshot()
        current=self.current()
        pose=measured(state)
        selected=(current or {}).get('selected') or {}
        handle=selected.get('handle')
        proof=next((p for p in reversed(self.skill.record['completed']) if handle and p['handle']==handle),None)
        if pose and proof and self.observation_stop(state) and proof.get('stopped') and proof.get('pose'):
            self.measured_stops[goal_id]=list(proof['pose'])
        extra={}
        phase=self.reading_phase()
        if phase:
            extra=dict(reading_phase=phase,reading_view=self.reading_views.get(phase),selected_stop=self.reading_choice)
            if phase=='compare' and self.reading_choice=='first':
                target=self.reading_views['first']['pose']
                ident='reading_return'
                while any(g['requirement']['goal_id']==ident for g in self.task_goals.goals):
                    ident+='_1'
                req=dict(goal_id=ident,kind='point',target_id='',position=target[:2],required_yaw=target[2],
                         description='回到第一处实测位置并恢复当时的阅读朝向')
                self.task_goals.goals.append(self.task_goals._pending(req))
        self.store.event('stage_advanced',dict(goal_id=goal_id,handle=handle,measured_pose=pose,**extra,
                         stamp_s=state['stamp_s'],decision=self.state.get('plan_revision')))

    def complete_subtask(self,goal_id,evidence,table_roi=None,selected_stop=None):
        stage=self.task_goals.current(goal_id)
        require(self._applying_context and self.valid_context(self._applying_context),'过期的决策')
        f=self.navigation.snapshot()
        phase=self.reading_phase()
        if phase in ('first','second'):
            pose=measured(f)
            handle=(stage.get('selected') or {}).get('handle')
            stop=self._held_stop()
            rgb=(self.observation.record.get('rgb') or {}) if self.observation else {}
            if not (pose and handle and handle==self.skill.record['handle'] and self.observation_stop(f)
                    and stop is not None and rgb.get('stamp_s') is not None and rgb['stamp_s']>stop):
                return dict(status='refused',reason='awaiting_post_stop_rgb')
            saved=self.save_keyframe(self.observation.record['observation_id'],phase+' 阅读光照')
            if saved['status']!='saved':
                return saved
            self.reading_views[phase]=dict(pose=pose,keyframe_id=saved['keyframe']['keyframe_id'])
        if phase=='compare':
            require(selected_stop in ('first','second') and len(self.reading_views)==2,'请对照两次停车画面选择位姿')
            self.reading_choice=selected_stop
        else:
            require(selected_stop is None,'当前阶段不能选择阅读位置')
        if self.direct:
            self._remember_stop(goal_id)
            stage.update(status='completed',completion=dict(semantic=dict(evidence=evidence),source='model'))
            self._reset_stage_context(stage)
            self._enter_current_stage()
            return dict(status='completed',goal_id=goal_id)
        spec=self.specs.get(goal_id,{})
        if 'wait_s' in spec:
            self._update_clock(f)
            if self.elapsed is None or self.elapsed<spec['wait_s'] or not measured(f) or not self.observation_stop(f):
                return dict(status='refused',reason='wait_not_proven')
            self._complete_stage(goal_id,dict(stamp_s=f['stamp_s'],elapsed_s=self.elapsed),
                                 dict(wait_met=True),dict(evidence=evidence))
            return self._close_after_decision(goal_id,evidence)
        if 'heading_from' in spec and self.relative_yaw is None:
            return dict(status='refused',reason='prior_stop_heading_unavailable')
        return super().complete_subtask(goal_id,evidence,table_roi)

    def finish_task(self,status,evidence):
        if not self.direct or status=='failed':
            return super().finish_task(status,evidence)
        require(self._applying_context and self.valid_context(self._applying_context),'过期的决策')
        self.store.event('end_requested',dict(status=status,evidence=evidence))
        record=self.skill.record
        if record['handle'] and record['status']!='held':
            self.stop('cancelled','model_requested_end_while_active')
            return dict(status=self.state['status'],reason='ending_active_action')
        f=self.navigation.snapshot()
        if not measured(f) or not record['connected'] or record['context_lost'] or not self.observation_stop(f):
            return dict(status='refused',reason='device_stop_not_confirmed')
        self.state.update(status='succeeded',reason=evidence)
        return dict(status='succeeded',source='model',real_robot_success=False)

    def action_goal(self,goal_id,tool):
        if not self.direct:
            return super().action_goal(goal_id,tool)
        require(goal_id==self.action_id(),'动作已过期')
        kind='route' if tool=='navigate_route' else 'reference'
        return dict(requirement=dict(goal_id=goal_id,kind=kind,target_id=''),selected=None)

    def action_id(self):
        return 'move_'+str(self.action_number)

    def select_destination(self,goal_id,pose,orientation_source,view_id,**kwargs):
        if not self.direct:
            return super().select_destination(goal_id,pose,orientation_source,view_id,**kwargs)
        req=self.intent['requirement']
        target=dict(goal_id=goal_id,place_id=goal_id,pose=list(pose),reference='base_link',
                    frame_id=self.catalog.value['frame_id'],orientation_source=orientation_source,
                    view_id=view_id,requirement=req,task_goal_binding=digest([self.state['task_id'],goal_id,req,pose]))
        return dict(status='selected',destination=target)

    def _area_refusal(self, destination):
        if self.ridge_pending and dining_destination(self.catalog,destination['pose']):
            if self.profile=='basic':
                return dict(status='refused',reason='assisted_passage_required')
            return dict(status='refused',reason='assisted_passage_required',
                        guidance='先请求路口1人工通行，再继续原任务。')
        shops=self.authority.get('shop_polygons')
        if not permitted(self.authority,destination):
            result=dict(status='refused',reason='outside_user_authority',layer='common')
            if shops:
                result.update(shop_names=self.authority['shop_names'],
                              guidance=f'请选择店铺轮廓外 {SHOP_VIEW_M:g} 米内的可通行位置。')
            return result
        route=destination.get('route')
        if shops and route:
            for index,xy in enumerate(route['waypoints'][:-1]):
                if shop_distance(xy,shops)==0:
                    return dict(status='refused',reason='outside_user_authority',layer='common',
                                waypoint_index=index,guidance='店铺轮廓不能作为途经点，请改走店外通道。')

    def _dispatch_navigation(self,goal,previous,destination):
        refusal=self._area_refusal(destination)
        if self.reading_phase() in ('first','second','return') and len(destination['pose'])!=3:
            refusal=dict(status='refused',reason='reading_pose_requires_yaw')
        if refusal:
            goal['selected']=previous
            return refusal
        result=super()._dispatch_navigation(goal,previous,destination)
        if self.direct and result['status'] in ('accepted','uncertain'):
            if self.current():
                self.current()['selected']=copy.deepcopy(goal['selected'])
            self.action_number+=1
        return result

    def _invoke_tool(self,name,args,timing):
        if name=='request_passage':
            if not (self.profile=='basic' and self.direct and self.ridge_pending and self.navigation.scope=='live'
                    and not self.current()
                    and self._applying_context and self.valid_context(self._applying_context)
                    and self.skill.record['status']=='held'):
                return dict(status='refused',reason='passage_not_available')
            # The direct policy must have reached the entrance on its own.
            feedback=self.navigation.snapshot()
            self.task_goals.record([dict(goal_id='ridge',stage='assisted_passage',
                target=dict(id=RIDGE_ID),exit_side='northwest',description='人工通过路口1地面凸起')])
            self.task_goals.goals[-1]['resume_after_passage']=True
            if not reuse_waiting_stop(self,self.current(),feedback):
                self.task_goals.goals.clear()
                return dict(status='refused',reason='passage_waiting_stop_not_confirmed')
            return dict(status='accepted',phase='releasing')
        clean=args.copy()
        review=clean.pop('review_s',None)
        if name in ('navigate','navigate_route'):
            self.intent=self.action_goal(clean['goal_id'],name)
            if name=='navigate_route':
                xy=clean['waypoints'][-1]
            elif 'point_id' in clean:
                xy=self.catalog.destination(clean['point_id'],self.navigation.scope)['pose']
            else:
                xy=clean['pose']
            refusal=self._area_refusal(dict(pose=xy))
            if refusal:
                return refusal
        result=super()._invoke_tool(name,clean,timing)
        if result['status']=='accepted' and review is not None:
            self.appointment=self.clock()+review
        return result

    def prompt(self):
        payload=super().prompt()
        state=payload['current_state']
        stage=self.current()
        if self.direct:
            keep=('status','scope','clarifications','navigation','map','keyframes','robot_context',
                  'current_spatial_view','recent_candidate_checks','visible_keyframe_ids','task_start')
            state=payload['current_state']={k:state[k] for k in keep if k in state}
            if self.profile=='model_only':
                state['stages']=[dict(id=s['requirement']['goal_id'],status=s['status']) for s in self.task_goals.goals]
                state['next_goal_id']=stage['requirement']['goal_id'] if stage else None
            self.presented_completion=None
        if not self.direct and self.authority.get('shop_names'):
            state['prior_shop_evidence']=[
                goal['completion']['semantic']['evidence'] for goal in self.task_goals.goals
                if goal['status']=='completed' and goal.get('completion',{}).get('semantic',{}).get('evidence')]
        if stage:
            state.update(elapsed_s=self.elapsed,measured_stops=self.measured_stops,
                         relative_yaw_rad=self.relative_yaw,conditions=self.specs.get(stage['requirement']['goal_id'],{}))
        if self.mode()=='append':
            state.update(requirements_registered=False,original_instruction=self.state['instruction'])
        if self.specs.get((stage or {}).get('requirement',{}).get('goal_id'),{}).get('wait_s') and not self.direct:
            state['completion_evidence']=dict(elapsed_s=self.elapsed,stopped=measured(self.navigation.snapshot()) is not None)
            state['selected_goal']=None
        phase=self.reading_phase()
        if phase:
            state['reading_phase']=phase
        if phase=='compare':
            state['reading_views']=self.reading_views
            messages=list(payload['messages'])
            for view in self.reading_views.values():
                record,_=self.keyframes.read(view['keyframe_id'],self.state['revision'])
                messages.append(dict(role='user',content=encode(dict(source='historical_keyframe',keyframe=record))))
            payload.update(messages=messages,keyframes=self.keyframes.attachments(messages,self.state['revision']))
            state['visible_keyframe_ids']=list(payload['keyframes'])
        elif phase=='return':
            state['reading_target']=self.reading_views['first']['pose']
        payload.update(projection_type=Projection,request_policy=RequestPolicy(
            self.profile,self.mode(),self.action_id(),self.revision_text,
            shop_names=self.authority.get('shop_names',()),ridge=self.ridge_pending,
            elevator_monitoring=self.authority.get('elevator_monitoring',False),
            door_monitoring=self.authority.get('door_monitoring',False),reading_phase=phase),
            tool_reminder='请根据当前事实调用本轮提供的一个工具。')
        return payload
