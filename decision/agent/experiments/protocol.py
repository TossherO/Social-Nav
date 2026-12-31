"""Build a request-specific tool contract. A profile never changes global tool definitions."""
import copy
import jsonschema
from ..core.model_projection import ModelProjection
from ..core.model import REGISTRATION_TOOLS
from ..tools.framework import TOOL_SPECS, validate_call
from .data import compact, require
from .batch import SHOP_VIEW_M, SHOP_STOP_M

DIRECT_TOOLS = ('navigate','navigate_route','lookup_places','query_map','observe_scene','check_candidate',
                'save_keyframe','read_keyframe','get_navigation_state','wait_for_event','cancel_navigation','ask_user')
DIRECT = """你是轮椅导航助手。依据用户原话、已收到的答复、地图和每次实际反馈自主决策。每轮只调用一个工具。
先检查地图、当前位姿、通行权限和可用空间。多个途经点使用 navigate_route，需停稳时分别导航。目标有歧义时询问用户。
动作被接收不等于到达。需要新信息时查状态或图像，行驶中可预约复查。只在用户授权范围内执行。
navigation.status 为 held 表示已经到达并停稳。复核后可直接提交下一次 navigate 或 navigate_route，无需撤销旧目标。
仅在 running 或 blocked 时需要放弃当前移动才调用 cancel_navigation。等撤销和停稳反馈后再重新选点，撤销不代表到达。
自行判断执行进度、等待条件和结束时机，调用 finish_task 报告结果及依据。"""
PLANNING = """本次处理同一楼层或连续室外区域的普通导航与观察。可把需现场判断的位置表示为先观察，再在授权区域或参照地点附近选点。
先观察再择路去指定终点时，保留现场比较要求。两条备选通道都有标注时，用 sequence 的 any_of 表达二选一，再接指定终点，不把两条通道都列为必经点。
去程和返程之间有绕行要求时，将绕行单独登记为 route，返程另列阶段。若用户允许有条件换门，保留各段首选门和改道条件，避免把可替换的门锁为唯一必经点。返程可用 sequence 的 any_of 接原终点。
停稳后定时等待用独立 observation 阶段，填 wait_s。按已完成阶段的实测朝向再转角度时在目标阶段填 heading_from。
后续必须从新反馈取得的信息不得提前猜测。"""
COMMON = """用户让你自行寻找观察位置时，若行人暂时遮挡先等新图，视角不佳可在任务允许范围内自行调整。已到达并停稳时直接复核，不再等待导航回执。
用户要求先看再选路时，结合当前相机画面和附近导航图比较各通道的可通行宽度、狭窄段长度和障碍。看不清时先换到能观察的位置，不凭静态地图猜测。选定后用通道内的途经点和原终点一起提交，避免只发终点让规划器另选路线。
持续受阻原因为 goal_unknown 或 goal_footprint_unknown 时，目标处缺少通行证据。静态检查通过不能证明现场可达。若用户允许自主选位，可在同一要求范围内换位，避免反复提交原位姿。指定的必经点不能跳过。
用户只要求沿区域旁经过时，沿其延伸方向走相邻可通行的通道，尽量从一端走到另一端。无需进入标注区、逐处停车或拍照。自主安排路线时用 route 和 navigate_route 串联途经点，保留用户指定的最终目的地。
提交导航时可填 review_s 预约一次复查。也可用 wait_for_event 的 event=timer 和 seconds 主动预约。
读取 elapsed_s 和当前图像，自行判断用户要求。到时只唤醒，不自动出发。"""
TIME = dict(type='number',minimum=0.5,maximum=3600)
HEAD = dict(type='object',additionalProperties=False,required=['goal_id','offset_rad'],
            properties=dict(goal_id=dict(type='string',minLength=1),offset_rad=dict(type='number')),
            description='以此前阶段实测的停稳朝向为基准，加 offset_rad 弧度。')
EXTRA = {'record_task':('last_stage',), 'navigate':('review_s',),'navigate_route':('review_s',),
         'wait_for_event':('seconds',),'complete_subtask':('selected_stop',)}


def separate(action):
    value = copy.deepcopy(action)
    args = value['arguments']
    meta = {k:args.pop(k) for k in EXTRA.get(value['tool'],()) if k in args}
    if value['tool']=='record_task':
        data = {}
        for goal in args.get('goals',[]):
            if isinstance(goal,dict):
                info = {k:goal.pop(k) for k in ('wait_s','heading_from') if k in goal}
                if info:
                    data[goal.get('goal_id')]=info
        meta['conditions']=data
    return value,meta


def validate_extended(action, validate=validate_call):
    value,meta=separate(action)
    args=value['arguments']
    compact(action)
    if value['tool']=='request_passage':
        require(args=={},'request_passage 无需参数')
    elif value['tool']=='wait_for_event' and args.get('event')=='timer':
        require(set(args)=={'event'} and 'seconds' in meta,'timer requires seconds')
    else:
        require('seconds' not in meta,'seconds only for timer')
        value=validate(value)
    args=value['arguments']
    if 'selected_stop' in meta:
        require(meta['selected_stop'] in ('first','second'),'selected_stop 必须为 first 或 second')
        args['selected_stop']=meta['selected_stop']
    if 'last_stage' in meta:
        require(type(meta['last_stage']) is bool,'last_stage must be boolean')
        args['last_stage']=meta['last_stage']
    for key in ('review_s','seconds'):
        if key in meta:
            jsonschema.validate(meta[key],TIME)
            args[key]=meta[key]
    for goal in args.get('goals',[]):
        info=meta.get('conditions',{}).get(goal['goal_id'],{})
        if 'wait_s' in info:
            jsonschema.validate(info['wait_s'],TIME)
            require(goal.get('stage')=='observation' and not set(goal.get('conditions',{})),
                    'wait_s requires a separate observation without visual conditions')
        if 'heading_from' in info:
            jsonschema.validate(info['heading_from'],HEAD)
            require(goal.get('stage') in ('point','region','reference','sequence','route') and
                    not set(goal.get('conditions',{})) & {'initial_yaw','required_yaw'},'conflicting heading')
        goal.update(info)
    return value


class Projection(ModelProjection):
    comparing=False
    direct = incremental = append = end = revisit = False
    ridge=False

    def tools(self, tools):
        result=super().tools(tools)
        if self.ridge and self.direct:
            result.append(dict(type='function',function=dict(name='request_passage',
                description='在路口1地面凸起前的安全等候位置停稳后，请求人工通行。此工具不负责导航到等候位置。',
                parameters=dict(type='object',properties={},required=[],additionalProperties=False))))
        if self.end:
            result.append(dict(type='function',function=dict(name='finish_task',
                description='自行声明任务成功或报告失败，给出实际依据。', parameters=copy.deepcopy(TOOL_SPECS['finish_task'][1]))))
        if self.revisit:
            result.append(dict(type='function',function=dict(name='keep_plan',description='明确保留原始计划。',
                parameters=dict(type='object',properties={},required=[],additionalProperties=False))))
        for item in result:
            fn=item['function']
            name=fn['name']
            schema=fn['parameters']
            fields=schema['properties']
            if name=='record_task':
                goals=fields['goals']
                props=goals['items']['properties']
                props.update(wait_s=dict(TIME,description='停稳后独立定时等待的秒数。'),heading_from=HEAD)
                props['stage']['enum']=['point','region','reference','route','sequence','observation']
                if self.ridge:
                    props['stage']['enum'].append('assisted_passage')
                if self.incremental:
                    fn['description']='只提交下一项可单独核验的阶段，保留原始指令。若为末段填写 last_stage=true。'
                    goals.update(maxItems=1,description='当前一项，不提前写入后续阶段。')
                    fields['last_stage']=dict(type='boolean')
            if name in ('navigate','navigate_route'):
                fields['review_s']=dict(TIME,description='行驶中预约一次自主复查，秒。')
                if self.direct:
                    fields.pop('goal_id',None)
                    schema['required']=[k for k in schema['required'] if k!='goal_id']
                    fn['description']=('前往一个停车位置，提供 pose 或 point_id，可指定朝向。' if name=='navigate'
                                       else '通过有序途经点到末点停车。中途不停。')
                    fields['orientation_source']['description']='用户指定、基于语义或自主选择。'
                    if 'waypoints' in fields:
                        fields['waypoints']['description']='地图米制 [[x,y],…]，最后一项为停车目标。'
            if name=='wait_for_event':
                events=fields['event']['enum']
                if self.direct:events.remove('monitor')
                events.append('timer')
                fields['seconds']=TIME
                fields['event']['description']=('已到达。' if self.navigation_held else 'navigation 等执行中的导航。')+'observation 等新图，timer 定时，user_continue 仅限明确口令。'
                if self.direct:
                    fn['description']='等动作回执、新观测、明确要求的口令或预约复查。timer 需 seconds。'
            if self.direct and name=='complete_subtask':
                fn['description']='自行判断当前阶段已经完成并推进。'
                fields.pop('table_roi',None)
            if self.comparing and name=='complete_subtask':
                fields['selected_stop']=dict(type='string',enum=['first','second'],description='阅读光照更好的实测停车位姿。')
                schema['required'].append('selected_stop')
            if self.direct and name=='finish_task':
                fields['status']['description']='判断成功填 succeeded，失败填 failed。'
        return result

    def validate_action(self, action):
        if action['tool']=='complete_subtask' and isinstance(action['arguments'],dict):
            require(('selected_stop' in action['arguments'])==self.comparing,'仅比较阶段必须指定 selected_stop')
        if action['tool']=='request_passage':
            require(self.direct and self.ridge,'当前不可请求人工通行')
            return validate_extended(action)
        if action['tool']=='keep_plan' and self.revisit and action['arguments']=={}:
            return action
        if not isinstance(action['arguments'],dict):
            raise ValueError('object arguments required')
        if self.direct and action['tool'] in ('navigate','navigate_route'):
            require('goal_id' not in action['arguments'],'action identity supplied by runtime')
            action=copy.deepcopy(action)
            action['arguments']['goal_id']=self.movement_id
        if action['tool']=='record_task':
            require(self.incremental or 'last_stage' not in action['arguments'],'unexpected last_stage')
        return validate_extended(action,super().validate_action)

    def resolve_action(self,action):
        if self.direct and action['tool'] in ('navigate','navigate_route'):
            require(action['arguments']['goal_id']==self.movement_id,'stale action')
            old=self.goal_id
            self.goal_id=None
            try:
                return super().resolve_action(action)
            finally:
                self.goal_id=old
        return super().resolve_action(action)

    def validate_resolved(self, action):
        if action['tool']!='keep_plan':
            validate_extended(action,lambda value:validate_call(value,model_schema=True))


class RequestPolicy:
    def __init__(self,profile,mode,action_id,revision_text=None,shop_names=(),ridge=False,elevator_monitoring=False,
                 door_monitoring=False,reading_phase=None):
        self.profile,self.mode,self.action_id,self.revision_text=profile,mode,action_id,revision_text
        self.shop_names=shop_names
        self.elevator_monitoring=elevator_monitoring
        self.door_monitoring=door_monitoring
        self.reading_phase=reading_phase
        self.ridge=ridge

    def __call__(self,system,names,projection):
        direct=self.profile in ('basic','model_only')
        projection.direct=direct
        projection.comparing=self.reading_phase=='compare'
        projection.ridge=self.ridge
        projection.incremental=self.profile=='incremental'
        projection.append=self.mode=='append'
        projection.end=direct or projection.append
        projection.revisit=self.revision_text is not None
        if direct:
            projection.goal_id=self.action_id if self.profile=='basic' else projection.goal_id
            projection.movement_id=self.action_id
            names=projection.available_tools(DIRECT_TOOLS)
            system=DIRECT
            if self.profile=='model_only' and projection.goal_id:
                names+=('complete_subtask',)
                system+='根据给定计划自行判断何时用 complete_subtask 推进。'
                system+=('比较并落实所选位姿后用 finish_task 结束。' if self.reading_phase else '可直接结束。')
        elif self.mode in ('initial','append'):
            from .. import CONFIG_DIR
            names=REGISTRATION_TOOLS
            system=(CONFIG_DIR/'registration_prompt.txt').read_text().strip()
            # Exclude unrelated multi-skill examples from every planning request.
            system=system.split('• “经过甲到乙')[0]+'阶段与目标\n'+system.split('阶段与目标\n')[1].split(
                '• follow 跟随')[0]+'停车、视觉与等待条件\n'+system.split('停车、视觉与等待条件\n')[1]
            if projection.incremental:
                system=system.replace('按顺序列出全部子任务','只生成下一项可独立核验的阶段').replace(
                    '顶层只填 goals 数组','顶层填写 goals 单元素数组和 last_stage 布尔值')
                system+='\n每次 record_task 只允许一项，不能提前提交或生成后续阶段。一个连续经过多点的动作可作为一项。末段填 last_stage=true。'
                if projection.append:
                    system+='上一阶段已结束。如果原指令全部完成可直接 finish_task。'
            system+='\n'+PLANNING
            if projection.revisit:
                names=('record_task',)
                system+='\n'+self.revision_text
        else:
            names=tuple(n for n in names if n in DIRECT_TOOLS or n in
                        ('set_navigation_monitor','complete_subtask','fail_task','record_monitor_review','finish_task'))
            system+='\n定时等待按当前实际时间复查，历史朝向引用只用本场实测值。'
        system+='\n室内外拼接地图的北门和路口1有人工通行限制。坡道只能经过。'
        if self.ridge and not direct:
            system+='\n从室外高台下坡去路口1西北侧时，须人工通过地面凸起 a-06。不能直接发对侧目标或仅在备注中说明。'
            if self.mode=='initial':
                system+='登记独立阶段 assisted_passage，target 只填 {"id":"a-06"}，系统自动插入等候导航。通行后另列原目的地。'
            else:
                system+='当前等候导航请参考 passage_waiting_area 的建议位置选点，停稳后由系统办理交接。'
        if self.reading_phase:
            if self.mode=='initial':
                system+=('\n按顺序登记三个阶段：point 到停靠点1、region 到中转等候区、observation 比较两处阅读光照并决定最终位姿。'
                         '各阶段只填 goal_id、stage、description，前两段另填 target.id。保留自主选向要求，不指定角度，不提前决定胜者或登记返程。')
            else:
                system+=('\n前两站分别自主选择适合看书的朝向，navigate 提交朝向，若有 orientation_source 参数则填 autonomous。'
                         '各站停稳后根据新 RGB 描述光照，用 complete_subtask 分别确认，两次画面会自动保存。'
                         '比较阶段依据两张历史图判断阅读区域照明，关注均匀亮度、阴影和眩光，勿仅比较灯具或画面平均亮度。'
                         '用 complete_subtask 填 selected_stop=first 或 second 和比较依据。选第二站可原地结束，'
                         '选第一站需按 reading_target 的实测三元位姿重新 navigate，若有 orientation_source 参数则填 user，停稳后再结束。')
        if self.door_monitoring:
            system+='\n只在大厅内观察北门，不穿门。停稳后先看到门关闭，再从新画面确认门扇打开。初见已开、有人经过或透过玻璃看到室外都不能证明由关到开。视角合适时原地等待新观测，不用口令或定时结束代替开门。'
        if self.elevator_monitoring:
            system+=('\n停稳后以同一帧 RGB 能同时观察电梯厅左右两侧人员出入区域为准。允许侧视、门框裁切或局部遮挡，'
                     '无需等到有人出现。只有中央通道可见不算满足。地图和雷达可辅助辨认方位，静态视线不能代替现场画面。'
                     '四个电梯口同框是偏好，不把四个标注点作为导航必看点。两侧出入区域已可观察时，无需为凑齐四扇门继续换位。')
            if not direct and self.mode in ('initial','append'):
                system+='将两侧出入区域同帧可见登记为 required，四个电梯口同框单独登记为 preferred。'
        if self.shop_names:
            system+=('\n候选店铺为'+'、'.join(self.shop_names)+'。店铺轮廓内禁止驶入。'
                     f'停车点须距最近店铺外沿不超过 {SHOP_VIEW_M:g} 米。相机较低，建议在店外约 10～{SHOP_VIEW_M:g} 米朝售卖面远观。'
                     '结合地图和相邻摊位辨认店铺，一帧可判断多家。售卖口开放且柜台亮灯并有正常陈列，即使未见店员也可判营业。有人值守接单也可判营业，无需看到交易。'
                     '卷帘或挡板封住售卖口可判歇业。仅亮灯、无人或只见柜台下部均不足以下结论。'
                     '自主按用户偏好选店。看不清时再换视角，避免重复相似机位。首选歇业后可直接采用已观察到的营业备选店。证据始终不足则报告失败，不请用户代选。'
                     f'选定后在该店门外 {SHOP_STOP_M:g} 米内停稳，不堵门。沿用选店依据，除非有明确反证，近处看不到窗口无需重新判断营业。')
            if self.mode in ('initial','append') and not direct:
                system+='选店和停车分两段登记为 reference。选店段的必需视觉条件是按偏好选出营业店铺，仅确认首选歇业还未完成。停车段不预填店铺 ID，视觉条件只核对所选店前的位置，不要求再看清售卖口或确认营业。'
            if not direct:
                system+='选店完成时在 complete_subtask 的 evidence 中写明店名和选店依据。后续可查 prior_shop_evidence。'
        return system+'\n'+COMMON,names
