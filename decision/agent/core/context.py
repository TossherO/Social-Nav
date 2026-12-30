"""Model-facing projections; original observations and bindings stay unchanged."""
import copy
import json
from .store import encode
from .tasks import goal_requires_heading, review_allows_adjustment
from .route import visited_checkpoints
from ..tools.navigation import spatial_context


def selected_goal_context(goals, stage, feedback, *, requires_review):
    """Describe the active choice, past attempts and remaining permissions."""
    requirement = stage['requirement']
    selected = stage['selected']
    adjustment = goals.visual_adjustment_state(stage)
    review = adjustment['review']
    after_initial = bool((selected and selected.get('initial_yaw_released')) or
                         (adjustment['remaining'] > 0 and review and
                          review_allows_adjustment(requirement, review['result'])))
    selection = None
    if selected is not None:
        selection = {key: selected[key] for key in ('pose', 'orientation_source', 'view_id')}
        if 'route' in selected:
            selection['route'] = {key: selected['route'].get(key) for key in ('waypoints', 'final_yaw', 'waypoint_reason')}
    result = dict(goal_id=requirement['goal_id'], selection=selection,
                  allowed_orientation_sources=goals.orientation_sources(requirement, visual_adjustment=after_initial))
    attempts = stage.get('route_attempts')
    if stage.get('resume_checkpoint_count'):
        result['historical_checkpoint_count'] = stage['resume_checkpoint_count']
    if attempts:
        result['route_attempts'] = [dict(handle=item['handle'], waypoints=item['route']['waypoints'],
            final_yaw=item['route']['final_yaw'], failed_index=item['failed_index'],
            blocked_position=item['blocked_position'], reason=item['reason'],
            visits=[{key: visit[key] for key in ('index', 'waypoint', 'pose', 'stamp_s')}
                    for visit in item['visits']]) for item in attempts]
        if requirement['kind'] == 'sequence':
            result['historical_checkpoint_count'] = visited_checkpoints(
                attempts, requirement['checkpoints'], goals.checkpoint_met, context=spatial_context(feedback),
                handle=(selected or {}).get('handle'), start=stage.get('resume_checkpoint_count',0))
    if requirement['kind'] not in ('point', 'region', 'reference'):
        return result
    result['heading_required'] = goal_requires_heading(requirement, visual_adjustment=after_initial)
    if requirement['kind'] == 'point':
        result['original_position'] = goals.point_xy(requirement)
        heading = goals.heading_field(requirement)
        if selection is None and (heading in requirement or not goal_requires_heading(requirement)):
            result['initial_pose'] = list(result['original_position'])
            if heading in requirement:
                result['initial_pose'].append(requirement[heading])
            if requirement['target_id']:
                result['initial_point_id'] = requirement['target_id']
        result['nearby_stop_distance_m'] = goals.nearby_stop_distance(requirement) or None
        result['nearby_stop_allows_visual_reselection'] = bool(
            requirement.get('nearby_stop', {}).get('allow_visual_reselection'))
        if selected and selected.get('nearby_stop'):
            selection['nearby_stop'] = selected['nearby_stop']
    if requirement.get('semantic_conditions') or requirement.get('visual_preferences'):
        if review:
            adjustment['review'] = {key: review[key] for key in ('goal_id', 'priority', 'result', 'evidence',
                'condition_met', 'observation_id', 'source_stamp_s', 'pose') if key in review}
        adjustment['requires_review'] = requires_review
        result['visual_adjustment'] = adjustment
    return result


def robot_context(navigation, current):
    from navigation.kinematics import DIRECTIONAL_RATE_AXES
    geometry = getattr(navigation,'geometry',None)
    motion = getattr(navigation,'motion',None)
    body = dict(status='unavailable')
    if geometry is not None:
        low,high = geometry.footprint.min(axis=0),geometry.footprint.max(axis=0)
        body = dict(status='assumed' if geometry.assumed else 'configured',
                    use='simulation_geometry' if navigation.scope=='simulation' else 'observer_geometry_reference',
                    footprint_xy_m=geometry.footprint.tolist(),length_m=float(high[0]-low[0]),width_m=float(high[1]-low[1]),
                    base_link_x_bounds_m=[float(low[0]),float(high[0])],base_link_y_bounds_m=[float(low[1]),float(high[1])],
                    source_status=geometry.source.get('status') if isinstance(geometry.source,dict) else None)
    keys = ('allow_reverse','allow_in_place_rotation','min_turning_radius_m','max_forward_mps','max_reverse_mps',
            'max_angular_rps','max_acceleration_mps2','max_angular_acceleration_rps2')
    limits = dict(status='adapter_configured' if motion is not None else 'unavailable',
                  source='active_adapter_motion' if motion is not None else 'not_published_by_this_adapter',
                  parameters_assumed=None if motion is None else motion.get('parameters_assumed'),
                  **{key:None if motion is None else motion.get(key) for key in keys})
    if motion and motion.get('allow_in_place_rotation'):
        limits.pop('min_turning_radius_m')
    if motion:
        limits.update((key, motion[key]) for key in DIRECTIONAL_RATE_AXES if key in motion)
        if DIRECTIONAL_RATE_AXES.keys() & motion.keys():
            limits['max_forward_acceleration_mps2'] = limits.pop('max_acceleration_mps2')
    observation = getattr(navigation,'value',{}).get('observation') or getattr(getattr(navigation,'current',None),'record',{}) or {}
    valid = (not current.get('input_stale') and observation.get('clock_domain') == current.get('clock_domain') and
             observation.get('local_identity') == [current.get(k) for k in ('session_id','generation','frame_id')] and
             observation.get('map_binding') == current.get('map_binding') and
             0 <= current.get('stamp_s',0)-observation.get('stamp_s',-float('inf')) <= 3.)
    sensors = copy.deepcopy(observation.get('sensors',dict(status='unavailable',reason='no_bound_sensor_context')) if valid
                            else dict(status='unavailable',reason='sensor_observation_not_current'))
    return dict(type='intelligent_wheelchair',scope=navigation.scope,pose_reference='base_link',kinematics_interface='differential',
                velocity_fields=['forward_mps','yaw_rate_rad_s'],lateral_command_supported=False,
                body=body,motion=limits,sensors=sensors,physical_platform_performance_verified=False)


def same_fixed_annotations(annotations, reference):
    def fixed(value):
        return dict(points=[p for p in value.get('points',[]) if p['place_id']!='mission_start'],
                    regions=value.get('regions',[]))
    return fixed(annotations)==fixed(reference.record['annotations'])


def view_context(record, reference):
    """An explicit projection, not a new record claiming the original hash."""
    value = copy.deepcopy(record)
    if (reference is None or record.get('frame_id')!=reference.record['frame_id'] or
            record.get('global_binding')!=reference.record['global_binding'] or
            not same_fixed_annotations(record.get('annotations',{}),reference)):
        return value
    annotations = value.pop('annotations')
    value['annotation_reference'] = dict(reference_map_id=reference.record['reference_map_id'],
        task_points=[p for p in annotations.get('points',[]) if p['place_id']=='mission_start'])
    value['record_representation'] = 'projection_of_original_view_id'
    return value


def project_dialogue(messages, reference):
    material = copy.deepcopy(messages)
    if reference is None:
        return material
    reference.verify()
    current_catalog = None
    for index, message in enumerate(material):
        if index == 0 or not isinstance(message.get('content'),str):
            continue
        try:
            value = json.loads(message['content'])
        except ValueError:
            continue
        if not isinstance(value,dict):
            continue
        if (message.get('role')=='user' and value.get('source')=='initial_map_catalog' and
                isinstance(value.get('catalog'),dict)):
            catalog = value['catalog']
            current_catalog = catalog.copy()
            if (catalog.get('frame_id')==reference.record['frame_id'] and
                    same_fixed_annotations(catalog.get('annotations',{}),reference)):
                annotations = catalog.pop('annotations')
                catalog['annotation_reference'] = dict(reference_map_id=reference.record['reference_map_id'],
                    task_points=[p for p in annotations.get('points',[]) if p['place_id']=='mission_start'])
                message['content'] = encode(value)
        elif (message.get('role') == 'user' and value.get('source') == 'cross_floor_catalogs'
              and current_catalog and isinstance(value.get('catalogs'), dict)):
            floor = current_catalog.get('floor_id')
            if value['catalogs'].get(floor) == current_catalog:
                value['catalogs'][floor] = dict(source='initial_map_catalog', floor_id=floor)
                message['content'] = encode(value)
        elif message.get('role')=='tool' and isinstance(value.get('view'),dict):
            value['view'] = view_context(value['view'],reference)
            message['content'] = encode(value)
    return material


def visual_inputs(state, observation, spatial_view, reference, keyframes, status):
    feedback = state['navigation']['feedback']
    now = feedback['stamp_s']
    def current(record, identity, stamp):
        if record['clock_domain']!=feedback['clock_domain'] or (stamp is not None and stamp>now):
            raise ValueError('Current image source is future or belongs to another clock')
        return dict(available=True,**{identity:record[identity]},source_stamp_s=stamp,
                    age_s=now-stamp if stamp is not None else None)
    rgb = dict(available=False,reason=status.get('rgb','not_provided'))
    if observation is not None:
        rgb = current(observation.record,'observation_id',observation.record['stamp_s'])
        rgb['rgb_stamp_s'] = observation.record['rgb']['stamp_s']
    maps = dict(available=False,reason=status.get('maps','not_provided'))
    if spatial_view is not None:
        maps = current(spatial_view.record,'view_id',spatial_view.record['source_stamp_s'])
        maps['local_source'] = spatial_view.record['local_source']
    legend=dict(coordinates='地图坐标单位为米；横轴向右为正，纵轴向上为正，车体 yaw 从 +x 逆时针为正。',
        occupancy='附近放大图有当前导航栅格时，青色表示融合后空闲，蓝黑色表示当前导航占据，蓝灰色表示当前导航未知。未覆盖区域及静态图沿用浅色为空闲、深灰为占据、灰色为未知，均属于静态先验。',
        doorway='判断门的开关时，先用标注和视角确认门洞，再看停稳后 RGB 中的门框、门扇和通道，结合雷达点云融合后的导航栅格辅助判断。门扇可能完全打开靠墙。空闲格、未扫到回波或临时占据都不能单独证明开关状态。',
        annotations='红色 P 为标注点，绿色 R 及边界为标注区域；名称和正式身份在标注目录中。',
        robot='橙色空心圆的圆心为 base_link，箭头指向车头，轮廓按地图比例绘制。蓝色为实测定位轨迹。',
        camera='局部图中的紫色标记和两条线表示相机位置及近似水平视野，不证明实际可见或没有遮挡。',
        proposals='洋红色表示候选及与观察目标的连线，蓝色途经点连线只表示顺序，不是实际参考路径。')
    return dict(rgb=rgb,maps=maps,map_legend=legend,reference_map_available=reference is not None,
                historical_keyframe_ids=list(keyframes),historical_images_are_current=False)
