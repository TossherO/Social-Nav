"""Native function tools, checked model replies and explicit offline fixtures."""
import copy
from dataclasses import dataclass
import json
import uuid
import jsonschema


def parameters(properties=None, required=()):
    return dict(type='object', properties=properties or {}, required=list(required), additionalProperties=False)


TEXT = dict(type='string', minLength=1, maxLength=2048)
CHECKPOINT = dict(anyOf=[TEXT, parameters({
    'any_of': dict(type='array',items=TEXT,minItems=2,maxItems=16,uniqueItems=True),
}, ['any_of'])],description='地点 ID。用户明确允许任选其一的中途地点可写为 {"any_of":[ID,ID]}。终点须为单个 ID。')
CONTINUE_CLAUSE = dict(TEXT,description='仅用户明确要求等待继续口令时，逐字引用原指令或用户答复中的等待条款。')
NEARBY_STOP = parameters({
    'instruction_quote': dict(TEXT,description='逐字引用用户明确允许在指定点附近另选停车位置的完整条款。'),
    'max_distance_m': dict(type='number',exclusiveMinimum=0,
                           description='用户给出附近停车距离上限时填写，单位为米。'),
    'allow_visual_reselection': dict(type='boolean',
                                    description='仅用户允许因视觉不足改点，或无条件允许在原点附近停车时填写 true。'),
}, ['instruction_quote'])
FOLLOW_PASSAGE = parameters({
    'target_id': dict(type='string', const='a-06', description='路口1护线槽的正式 ID。'),
    'instruction_quote': dict(TEXT, description='逐字引用用户明确要求跟随同一人并通过路口1的条款。'),
    'exit_side': dict(type='string', enum=['southeast', 'northwest'],
                      description='用户明确指定的护线槽对侧。未指定时省略。'),
}, ['target_id', 'instruction_quote'])
XY = dict(type='array', items=dict(type='number'), minItems=2, maxItems=2)
POSE = dict(type='array', items=dict(type='number'), minItems=3, maxItems=3)
GOAL = parameters({
    'goal_id': dict(TEXT,description='登记时为每个子任务分配唯一字符串，如 g1。执行时原样引用。'),
    'kind': dict(type='string',enum=['point','region','reference','route','sequence','skill'],description='point为明确点，region为必须进入的区域，reference为自主选位姿的参考，route为自主选择途经点的多点任务，sequence为用户要求按顺序到达的标注点或区域；skill用于跟随、观察、就座、乘梯或人工通行。'),
    'target_id': dict(type='string',description='正式place_id或region_id，不是P/R显示编号；用户给出匿名坐标或参考无需标注时填空字符串。'),
    'description': dict(TEXT,description='对应原指令的这一子任务，不增加用户未要求的条件。'),
    'stage_type': dict(type='string',enum=['navigation','follow','observation','seating','elevator','assisted_passage'],
        description='独立技能类型。省略时执行导航。'),
    'position': dict(XY,description='仅匿名点需要用户明确给出的地图[x,y]米；命名点可省略，区域不得填写。'),
    'floor_id': dict(TEXT,description='跨楼层任务中该阶段所在楼层；只使用当前任务提供的楼层身份。'),
    'to_floor': dict(TEXT,description='仅乘梯阶段填写目标楼层身份；由用户的跨楼层任务确定。'),
    'exit_side': dict(TEXT,description='仅人工通行阶段使用，取值以地图目录的 exit_sides 为准。未指定方向时省略。'),
    'follow_passage': dict(FOLLOW_PASSAGE, description='仅在支持该功能的现场 OSNet 跟随阶段登记。人工通过路口1护线槽后自动继续跟随同一人。'),
    'follow_until_door': dict(TEXT,description='仅跟随到北门即结束且下一项人工过门时，逐字引用跟随至北门的原话。有其他结束条件时省略。'),
    'person_source_goal_id': dict(TEXT,description='跟随此前观察阶段保存的同一人时，填写该 observation 的 goal_id。多次跟随同一人复用同一来源。'),
    'table_id': dict(TEXT,description='目标桌在本楼层地图上有正式 place_id 时填写。'),
    'initial_yaw': dict(type='number',description='仅点目标使用。用户明确指定的首次停靠地图 yaw，单位为弧度。'),
    'required_yaw': dict(type='number',description='用户硬性指定的完成朝向，使用地图 yaw 弧度。视觉调整仍须遵守。'),
    'facing': dict(type='string',description='仅用户要求面向时填写一个已标注点或区域的正式ID字符串，不是ID数组；依据位置、通道和观察自主判断朝向，不强制指向几何中心。硬性视觉条件使用semantic_conditions，尽力满足的视觉偏好使用visual_preferences。'),
    'max_distance_m': dict(type='number',exclusiveMinimum=0,maximum=50,description='仅用户明确指定参考对象的距离上限时填写，单位为米。'),
    'nearby_stop': dict(NEARBY_STOP,description='仅 point 且用户明确允许附近停车时登记。优先原点。'),
    'checkpoints': dict(type='array',items=CHECKPOINT,minItems=2,maxItems=16,description='sequence 的有序地点要求，最后一项为原终点。'),
    'semantic_conditions': dict(type='array',items=TEXT,maxItems=8,
        description='仅用户明确要求必须满足、需到达后用RGB确认的条件；“尽量”要求只放visual_preferences，不要同时登记为硬条件。'),
    'visual_preferences': dict(type='array',items=TEXT,maxItems=8,
        description='用户提出的尽量满足的视觉偏好；不要把同一要求重复放入semantic_conditions，也不要推断用户要求固定面向或距离。'),
    'robot_inside_region_id': dict(TEXT,description='仅用户明确要求完成时轮椅位于某标注区域内时填写。乘梯使用目标楼层 to_floor 的区域 ID，其他阶段使用本层区域 ID。'),
    'target_seated': dict(type='boolean',const=True,description='仅跟随到目标人物就座并紧接停靠同一桌时使用，依靠视觉判断。'),
    'target_stopped': dict(type='boolean',const=True,description='仅 follow 要求被跟随者停下时填 true。由 Agent 结合画面、历史和运动信息判断，停下本身不再填 visual。'),
}, ['goal_id', 'kind', 'target_id', 'description'])
MONITOR_FIELDS = {
    'focus':dict(type='string',minLength=1,maxLength=512,description='结合原任务简述需要关注的语义条件或进展。'),
    'interval_s':dict(type='number',minimum=5,maximum=300,description='可选语义复核间隔，秒。'),
    'region_ids':dict(type='array',items=TEXT,maxItems=8,description='可选的正式region_id；有效定位进入时产生事件。'),
    'continuous_region_id':dict(TEXT,description='轮椅在该正式区域内时持续复核；进入即复核，离开或定位不可用时停止。'),
    'review_mode':dict(type='string',enum=['after_result'],description='与 continuous_region_id 一起填写 after_result；每次判断结束并收到新观察后再复核。'),
    'progress_interval_s':dict(type='number',minimum=10,maximum=300,description='可选的无测量进展复核间隔，秒；事件本身不表示故障。'),
    'distance_m':dict(type='number',minimum=.5,maximum=50,description='可选累计行驶距离触发阈值，米。'),
    'rotation_rad':dict(type='number',minimum=.2,maximum=6.3,description='可选累计转角触发阈值，弧度。'),
    'stopped_s':dict(type='number',minimum=.5,maximum=300,description='可选连续定位估计停稳后触发，秒。'),
    'timeout_s':dict(type='number',minimum=10,maximum=3600,description='可选活动阶段超时，一次性触发，秒；不自动判失败。'),
}
GOAL['properties'].update(
    wait_after=dict(CONTINUE_CLAUSE,description='本阶段完成并停稳后等待用户继续。逐字引用用户明确要求等待口令的条款，通常省略。'),
    monitor=parameters(MONITOR_FIELDS),
    execution_notes=dict(TEXT,description='本阶段的工具使用注意事项、完成依据或异常处理。'),
    circuit=parameters({'turns':dict(type='integer',minimum=1),
                        'direction':dict(type='string',enum=['either','clockwise','counterclockwise'])},['turns']),
)
GOAL['properties']['circuit']['description']='明确绕标注区域时填写圈数，仅用户指定方向时填写 direction。'
GOAL['properties']['monitor']['description'] = '阶段进入时生效。可组合周期、区域和进展等触发条件；空对象表示只订阅状态事件。'
GOAL['allOf'] = [
    {'if':{'required':['circuit']},'then':{'properties':{'kind':{'const':'route'}}}},
    {'if':{'properties':{'kind':{'const':'sequence'}}},
     'then':{'properties':{'target_id':{'const':''}},'required':['checkpoints']}},
    {'if':{'properties':{'kind':{'const':'skill'}}},
     'then':{'required':['stage_type'],
             'properties':{'stage_type':{'enum':['follow','seating','observation','elevator','assisted_passage']}},
             'if':{'properties':{'stage_type':{'const':'assisted_passage'}}},
             'then':{'properties':{'target_id':TEXT}},
             'else':{'properties':{'target_id':{'const':''}}}}},
    {'if':{'required':['stage_type'],'properties':{'stage_type':{'const':'elevator'}}},
     'then':{'required':['floor_id','to_floor']}},
    {'if':{'required':['exit_side']},
     'then':{'required':['stage_type'],'properties':{'stage_type':{'const':'assisted_passage'}}}},
    {'if':{'required':['follow_passage']},
     'then':{'required':['stage_type'],'properties':{'stage_type':{'const':'follow'},'kind':{'const':'skill'}}}},
]

# The model-facing registration contract groups the target and constraints.
# Legacy recorded actions remain valid for replay, but are not advertised to
# the model. Conversion to the existing internal requirement is explicit.
REGISTRATION_TARGET = parameters({
    'id': dict(TEXT, description='当前任务地图上的正式点或区域 ID。'),
    'position': dict(XY, description='用户明确指定的匿名地图坐标 [x,y]，单位米。'),
    'checkpoints': dict(type='array', items=CHECKPOINT, minItems=2, maxItems=16,
                        description='sequence 使用。按用户要求依次登记中途地点和终点。'),
})
VISUAL_CONDITION = parameters({
    'description': dict(TEXT, description='用户提出的视觉要求。'),
    'priority': dict(type='string', enum=['required','preferred'],
                     description='required 为必须满足；preferred 为尽量满足。'),
}, ['description','priority'])
REGISTRATION_CONDITIONS = parameters({
    'wait_after': GOAL['properties']['wait_after'],
    'initial_yaw': GOAL['properties']['initial_yaw'],
    'required_yaw': GOAL['properties']['required_yaw'],
    'facing': dict(type='string',description='用户要求面向的正式点或区域 ID；结合连通关系判断朝向，不强制指向几何中心。'),
    'max_distance_m': GOAL['properties']['max_distance_m'],
    'nearby_stop': GOAL['properties']['nearby_stop'],
    'robot_inside_region_id': GOAL['properties']['robot_inside_region_id'],
    'target_seated': GOAL['properties']['target_seated'],
    'target_stopped': GOAL['properties']['target_stopped'],
    'visual': dict(type='array', items=VISUAL_CONDITION, maxItems=16,
                   description='必须满足和尽量满足的视觉要求；按用户原意区分。'),
})
REGISTRATION_GOAL = parameters({
    'goal_id': GOAL['properties']['goal_id'],
    'stage': dict(type='string', enum=['point','region','reference','route','sequence',
                                      'follow','observation','seating','elevator','assisted_passage'],
                  description='导航目标类型或独立技能类型；无需额外填写 kind 或 stage_type。'),
    'description': dict(TEXT,description='保留子任务原意，包括“区域中央”“靠某侧”等选点要求，供执行阶段结合地图和观察选点。'),
    'target': dict(REGISTRATION_TARGET, description='point 只填 id 或 position，region 只填 id，sequence 只填 checkpoints。reference、route 有标注对象时填 id。assisted_passage 只填 assisted_passages 列出的正式 id，其他独立技能省略 target。'),
    'table_id': GOAL['properties']['table_id'],
    'conditions': dict(REGISTRATION_CONDITIONS, description='用户明确提出的完成或执行约束，例如朝向、视觉要求或附近停车许可。floor_id 和 execution_notes 若有需要，放在该子任务上，与 conditions 同级。无此类约束时省略 conditions。'),
    'floor_id': GOAL['properties']['floor_id'],
    'to_floor': GOAL['properties']['to_floor'],
    'exit_side': GOAL['properties']['exit_side'],
    'follow_passage': GOAL['properties']['follow_passage'],
    'follow_until_door': GOAL['properties']['follow_until_door'],
    'person_source_goal_id': GOAL['properties']['person_source_goal_id'],
    'monitor': GOAL['properties']['monitor'],
    'execution_notes': GOAL['properties']['execution_notes'],
}, ['goal_id','stage','description'])
REGISTRATION_ARGS = parameters({'goals': dict(type='array', items=REGISTRATION_GOAL,
    minItems=1,maxItems=16,description='按用户顺序登记的阶段数组；先登记要求，再在执行时选点。')}, ['goals'])

TOOL_SPECS = {
    'pause_map_localization': ('启动人工乘梯的独立传感器观察并暂停来源楼层定位。进入乘梯阶段时系统自动调用，monitoring_ride 表示已启动。',
                               parameters({'goal_id':dict(TEXT,description='当前乘梯子任务的 goal_id。')},['goal_id'])),
    'restart_map_localization': ('目标楼层无标准起点且已进入 awaiting_destination_localization 时，比较本轮雷达扫描和目标等候区地图裁剪，提交车体初值。配准失败可用新扫描重选。',
        parameters({'pose':dict(POSE,description='目标地图中的车体中心 [x米,y米,yaw弧度]'),
                    'evidence':dict(TEXT,description='本次扫描与目标地图中的对应结构')},['pose','evidence'])),
    'record_elevator_observation': ('结合任务、当前 RGB、雷达及可选历史观察判断乘梯进展。有标准起点时按固定结构的相对布局判断，允许画面偏移。定位结果由地图配准确认。',
        parameters({'judgment':dict(type='string',enum=['completed','not_completed','unknown'],description='已完成、尚未完成或证据不足。有标准起点时，已出梯且在起点附近、朝向大致一致即可提交 completed 尝试定位。'),
                    'evidence':dict(type='string',minLength=1,maxLength=512,description='简述画面中直接可见的依据。'),
                    'retain_observation':dict(type='boolean',description='当前观察是否值得保留供本次乘梯后续判断参考；乘梯结束后自动清除。')},
                   ['judgment','evidence','retain_observation'])),
    'record_task': ('一次登记 1 至 16 个有序阶段。顶层只传 goals 数组，每项必填 goal_id、stage、description。目标写入 target，完成条件写入 conditions。', REGISTRATION_ARGS),
    'lookup_places': ('检索正式标注点和区域，返回身份与几何；目标名称不清楚时使用，不产生新对象。跨楼层任务可指定楼层。',
                      parameters({'name':dict(type='string',description='名称、别名或正式身份；空字符串返回全部登记对象。'),
                                  'floor_id':dict(TEXT,description='可选楼层身份；省略表示当前楼层。')}, ['name'])),
    'query_map': ('查看指定范围的静态地图，不含实时障碍或行人。后续新观察沿用该范围，可叠加当前局部图。',
                  parameters({'bounds': dict(type='array',items=dict(type='number'),minItems=4,maxItems=4,
                      description='当前地图米制[xmin,ymin,xmax,ymax]，xmin<xmax且ymin<ymax；省略时取自车附近。裁剪远处不代表那里有当前测量。')})),
    'check_candidate': ('比较候选停车位姿。给 [x,y,yaw] 检查该朝向的整车净空。只给 [x,y] 时，free 表示各朝向均空闲，undetermined 表示还需指定朝向。可加 point_ids 估计视野和静态遮挡，实际可见性看 RGB。',
                        parameters({'pose':dict(POSE,minItems=2,description='以 base_link 为参考的地图 [x,y] 或 [x,y,yaw]，单位为米和弧度。'),
                                    'view_id':dict(TEXT,description='原样填写本轮当前空间图提供的短 view_id。'),
                                    'point_ids':dict(type='array',items=TEXT,maxItems=16,description='观察任务中需要估计视野和静态遮挡的标注点 ID，同框对象一起填写，pose 必须含 yaw。普通停车可省略。')}, ['pose','view_id'])),
    'observe_scene': ('读取现有 RGB。若需要下一帧，用 wait_for_event 等待 observation。',
                      parameters({'with_follow_candidates':dict(type='boolean',description='需要保存人物参考时设为 true，请求当前 RGB 的人物编号。')})),
    'select_follow_target': ('用当前 RGB 上的黄色整数 candidate_id 和外观描述保存参考。可提前保存。启动跟随时使用返回的 reference_id。',
                 parameters({'goal_id':dict(TEXT,description='拍摄参考的当前阶段 goal_id。'),
                             'observation_id':dict(TEXT,description='本轮当前 RGB 的 observation_id。'),
                             'candidate_id':dict(type='integer',minimum=0,description='RGB 标注中的人物候选编号。'),
                             'target_description':dict(TEXT,description='与用户要求一致的目标外观描述。')},
                            ['goal_id','observation_id','candidate_id','target_description'])),
    'start_local_task': ('启动当前局部任务。follow 使用已确认人物的 reference_id。seating 使用已登记的桌边停靠要求，停稳后可直接启动。',
        parameters({'goal_id':dict(TEXT,description='当前阶段的goal_id。'),
                    'task_type':dict(type='string',enum=['follow','seating'],description='必须与登记阶段的stage_type一致。'),
                    'target_description':dict(TEXT,description='桌边停靠可补充目标桌在当前画面中的特征，保留原有要求。'),
                    'reference_id':dict(TEXT,description='跟随时明确填写当前任务中该人物的 reference_id；桌边停靠不使用。'),
                    'table_id':dict(TEXT,description='可选，目标桌在本楼层的正式 place_id。'),
                    'table_roi':dict(type='array',minItems=4,maxItems=4,items=dict(type='number',minimum=0,maximum=1),
                        description='可选，目标桌在当前 RGB 中的归一化 [左,上,右,下] 区域。')},
                   ['goal_id','task_type'])),
    'finish_local_task': ('旧脚本回放的跟随结束操作。用本轮 RGB 说明目标满足结束条件，并等待停稳。',
        parameters({'goal_id':dict(TEXT,description='当前局部任务阶段的goal_id。'),
                    'observation_id':dict(TEXT,description='跟随结束时必须提供本轮实际读取并支持判断的当前RGB观察。'),
                    'evidence':dict(TEXT,description='跟随结束时必须提供当前图像如何支持用户指定结束条件的依据。')},
                   ['goal_id'])),
    'save_keyframe': ('重要入口、岔路或任务线索值得后续比较时保存本轮已读RGB，返回历史图片引用。每修订最多24帧，同一观察不重复保存，不用于提前证明到达。',
                      parameters({'observation_id':dict(TEXT,description='当前visual_inputs.rgb所指的原观察身份，必须是本轮实际读过且仍有效的图像。'),
                                  'reason':dict(TEXT,description='简短说明要保留的可见线索及未来用途，不把过去图像写成当前执行证明。')}, ['observation_id','reason'])),
    'read_keyframe': ('根据当前keyframes索引重读过去RGB；最多两张历史图保留在上下文，裁剪不删除已保存记录。不会取得新观察或刷新源时间。',
                      parameters({'keyframe_id':dict(TEXT,description='本任务当前修订已经保存的keyframe_id，不能使用其他任务、其他修订或未来观察。')}, ['keyframe_id'])),
    'navigate': ('提交单个停车目标。按登记的首停要求选点，换点须有相应许可和证据。',
                 parameters({'goal_id':dict(TEXT,description='当前next_goal_id，必须先登记要求。'),
                             'pose':dict(POSE,minItems=2,description='以 base_link 为参考的地图 [x,y] 或 [x,y,yaw]。区域目标在标注范围内选可停车的位置。匿名指定坐标时使用用户给出的 x、y。'),
                             'point_id':dict(TEXT,description='明确导航到的标注点的正式 place_id。采用该点的标注坐标。'),
                             'point_ids':dict(type='array',items=TEXT,minItems=1,maxItems=16,uniqueItems=True,
                                description='可选。观测任务中拟在同一画面看到的标注点 ID。按提交的位姿检查水平视野。'),
                             'yaw':dict(type='number',description='使用point_id时模型明确选择的地图yaw弧度，不自动采用标注朝向。'),
                             'view_id':dict(TEXT,description='原样填写本轮visual_inputs.maps/current_spatial_view给出的短view_id，不是reference_map_id或图片编号。'),
                             'orientation_source': dict(type='string',enum=['user','semantic','autonomous'],
                                description='仅提供 yaw 时填写，从 selected_goal.allowed_orientation_sources 选择。')},
                            ['goal_id', 'view_id'])),
    'navigate_route': ('为 route 或 sequence 提交有序途经点和终点。中途不停，点间路径由导航器规划。被拒时按 diagnostics.waypoints 修正对应点。route 到达停稳后可直接补交剩余路线。受阻撤销后重提时保留原终点和未经过的指定地点。',
                       parameters({'goal_id':dict(TEXT,description='当前next_goal_id。'),
                                   'view_id':dict(TEXT,description='当前地图view_id。'),
                                   'orientation_source':dict(type='string',enum=['user','semantic','autonomous'],description='从 selected_goal.allowed_orientation_sources 选终点朝向来源。'),
                                   'waypoints':dict(type='array',minItems=2,maxItems=32,items=XY,description='地图米制 [[x,y],…]，相邻点须不同。sequence 按顺序覆盖尚未实测经过的 checkpoints，每个 any_of 选一项，并在原终点结束。仅要求返回时才将指定的返回位置列为末点。'),
                                   'final_yaw':dict(type='number',description='终点base_link地图yaw弧度；用户没有朝向或视觉要求时可省略。'),
                                   'waypoint_reason':dict(type='string',minLength=1,maxLength=512,description='不同位置数超过 max(3, 指定检查点数 + 2) 时必填。逐一说明删去额外点后会错过的必经地点或选错的通道。仅为描出圆弧或返回未指定的原点时请删去多余点。')},
                                  ['goal_id','view_id','orientation_source','waypoints'])),
    'check_goal': ('结合当前任务、三图和监控事件判断当前子任务是否完成；提交你的结论和依据。导航或跟随阶段仍须有对应完成和停稳反馈；独立observation阶段须停稳并读取该阶段开始后的RGB。硬性视觉条件必须用当前RGB判断。证据不足选择unknown；completed才可推进。',
                   parameters({'goal_id':dict(TEXT,description='当前未完成子任务的goal_id。'),
                               'review_result':dict(type='string',enum=['satisfied','not_satisfied','unknown'],description='你对整个当前子任务是否完成的判断；证据不足选unknown。'),
                               'review_evidence':dict(TEXT,description='结合实际观察、位置、路线和用户要求说明判断依据，不把导航接收当成到达。'),
                               'observation_id':dict(TEXT,description='判断硬性视觉条件或视觉偏好时填写本轮已读、到达后的当前RGB身份，不能填历史关键帧。'),
                               'semantic_result': dict(type='string',enum=['satisfied','not_satisfied','unknown'],
                                   description='当前RGB对全部已登记视觉条件的判断，证据不足填unknown，不代替几何与执行反馈。'),
                               'evidence':dict(TEXT,description='简短列出当前图像中实际可见的依据；无视觉条件时可省略。'),
                               'preference_result':dict(type='string',enum=['satisfied','partly_satisfied','not_satisfied','unknown'],
                                   description='仅对登记的视觉偏好，根据本轮实际读取的到达后当前RGB判断，不把部分可见说成全部可见。'),
                               'preference_evidence':dict(TEXT,description='本轮当前RGB实际支持的偏好判断，例如哪些目标可见；不要猜测或声称全局最优。'),
                               'facing_result':dict(type='string',enum=['satisfied','not_satisfied','unknown'],
                                   description='仅有facing要求时使用；基于本轮当前地图、位姿及可用观察判断实际朝向是否符合用户意图，证据不足填unknown。'),
                               'facing_evidence':dict(TEXT,description='简述本轮判断朝向的依据，例如相连走廊、入口及当前实际朝向；不要把静态地图当作实时无遮挡证明。')}, ['goal_id'])),
    'get_navigation_state': ('当前摘要不够或收到导航、局部任务事件后读取调用状态和最近完成记录，不刷新源测量时间；等执行结果优先wait_for_event。', parameters()),
    'set_navigation_monitor': ('为当前子任务选择复核触发方式；导航状态事件默认触发，不控制运动。周期、进入区域、无进展、距离、转角、持续停稳和超时可组合；再次调用替换配置。',
        parameters({'goal_id':dict(TEXT,description='当前next_goal_id。'),
                    **MONITOR_FIELDS},
                   ['goal_id','focus'])),
    'record_monitor_review': ('记录未满足、部分满足或证据不足的判断。到达后用本轮有效的停稳 RGB 说明已看见什么和仍缺什么。硬性视觉条件全部满足且完成证据齐全时，直接用 complete_subtask 提交。',
        parameters({'goal_id':dict(TEXT,description='正在复核的当前子任务 ID。'),
                    'result':dict(type='string',enum=['not_satisfied','partly_satisfied','unknown'],description='未满足、部分可见或证据不足。partly_satisfied 用于到达停稳后的硬性视觉条件和视觉偏好。'),
                    'observation_id':dict(TEXT,description='到达停稳后的视觉复核可引用本轮 RGB。未填写时使用本轮已读取的 RGB。'),
                    'visual_priority':dict(type='string',enum=['required','preferred'],description='到达停稳后的视觉复核应指明条件或偏好的优先级。仅登记一种且没有持续区域复核时可以省略。'),
                    'evidence':dict(type='string',minLength=1,maxLength=512,description='简述本轮观察及未满足或无法判断的原因。')},
                   ['goal_id','result','evidence'])),
    'cancel_navigation': ('撤销活动导航或局部任务并等待对应取消或停稳反馈；取消请求本身不证明已经停稳。', parameters()),
    'wait_for_event': ('挂起模型决策，等待明确事件；不把等待当任务完成，也不反复查询同一状态。',
                       parameters({'event': dict(type='string',enum=['navigation','observation','monitor','user_continue'],
                           description='navigation 等活动调用反馈，observation 等新观察，monitor 等监控触发。仅显式人工等待使用 user_continue 并提供 instruction_quote。登记了 wait_after 的阶段在完成后自动等口令。'),
                           'instruction_quote': CONTINUE_CLAUSE}, ['event'])),
    'ask_user': ('目标身份、必要条件或证据无法自行澄清时询问；保留原任务，收到回答再继续。有活动运动目标须先取消；已确认停稳的实机保持状态可以直接询问。',
                 parameters({'question':dict(TEXT,description='只问当前缺少的具体信息，不要求用户反复确认已知条件。')}, ['question'])),
    'complete_subtask': ('completion_evidence 齐全且本轮观察表明子任务已满足时，直接提交完成决定和依据。任务要求到达后观察时，说明本次停稳后 RGB 中哪些内容满足硬性视觉条件。跟随会先请求停车，末段停稳后自动结束整项任务。',
        parameters({'goal_id':dict(TEXT,description='当前 next_goal_id。'),
                    'table_roi':dict(type='array',minItems=4,maxItems=4,items=dict(type='number',minimum=0,maximum=1),
                        description='确认跟随目标已就座时必须框选其桌子，当前 RGB 归一化 [左,上,右,下]。'),
                    'evidence':dict(TEXT,description='用本轮测量和观察说明已满足的要求，包括视觉偏好实际满足的程度。')},
                   ['goal_id','evidence'])),
    'fail_task': ('任务无法继续时说明原因，并处理当前活动目标的停止。',parameters({'reason':dict(TEXT,description='无法继续执行的具体原因。')},['reason'])),
    'finish_task': ('全部登记要求已检查完成且停稳才能succeeded；shadow不能报告执行成功。failed记录不能继续的原因并处理活动调用停止。',
                    parameters({'status':dict(type='string',enum=['succeeded','failed'],description='本次任务结果，不能把接收、路径可行或图像接近目标当成功。'),
                                'evidence':dict(TEXT,description='实际完成依据或具体失败原因，不虚构到达。')}, ['status','evidence'])),
}

ACTION = parameters({'tool': dict(type='string', enum=list(TOOL_SPECS)),
                     'arguments': dict(type='object')}, ['tool', 'arguments'])
ACTION_VALIDATOR=jsonschema.Draft202012Validator(ACTION)
GOAL_VALIDATOR=jsonschema.Draft202012Validator(GOAL)
TOOL_VALIDATORS={name:jsonschema.Draft202012Validator(schema) for name,(_,schema) in TOOL_SPECS.items()}
# Direct programmatic callers and saved fixtures may still use the legacy
# schema; the advertised native tool above only exposes the new contract.
SCRIPTED_REGISTRATION_VALIDATOR = jsonschema.Draft202012Validator(parameters({
    'goals': dict(type='array', items={}, minItems=1, maxItems=16)
}, ['goals']))
REGISTRATION_GOAL_VALIDATOR = jsonschema.Draft202012Validator(REGISTRATION_GOAL)
SCRIPTED_TOOLS={'check_goal','finish_local_task','finish_task'}
EXECUTION_TOOLS=tuple(name for name in TOOL_SPECS if name!='record_task' and name not in SCRIPTED_TOOLS)
FOLLOW_RESTART_TOOLS=frozenset(('select_follow_target','start_local_task','cancel_navigation','fail_task'))


def follow_supervision_active(navigation):
    """The local skill owns recovery for a healthy, active follow call."""
    return (navigation.get('stage_type')=='follow' and navigation.get('handle') is not None and
            navigation.get('status') in ('submitting','shadow_proposed','running','blocked') and
            navigation.get('connected',True) and not navigation.get('context_lost'))


def unique_fields(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError('Duplicate JSON field: '+name)
        result[name] = value
    return result


def validate_call(value, *, model_schema=False):
    ACTION_VALIDATOR.validate(value)
    # Includes overflowed exponents in native replies and non-finite fixture inputs.
    json.dumps(value['arguments'], allow_nan=False)
    if value['tool']=='record_task' and not model_schema:
        SCRIPTED_REGISTRATION_VALIDATOR.validate(value['arguments'])
        for index,goal in enumerate(value['arguments']['goals']):
            validator = GOAL_VALIDATOR if isinstance(goal,dict) and 'kind' in goal and 'stage' not in goal else REGISTRATION_GOAL_VALIDATOR
            try:
                validator.validate(goal)
            except jsonschema.ValidationError as error:
                error.path.appendleft(index)
                error.path.appendleft('goals')
                raise
    else:
        TOOL_VALIDATORS[value['tool']].validate(value['arguments'])
    if value['tool']=='navigate':
        args=value['arguments']
        if ('pose' in args)==('point_id' in args) or ('pose' in args and 'yaw' in args):
            raise jsonschema.ValidationError('navigate requires either pose or point_id with optional yaw')
        has_heading='yaw' in args or len(args.get('pose',()))==3
        if has_heading != ('orientation_source' in args):
            raise jsonschema.ValidationError('orientation_source is required exactly when a heading is provided')
        if 'point_ids' in args and not has_heading:
            raise jsonschema.ValidationError('point_ids requires a candidate heading',path=['point_ids'])
    if value['tool']=='check_candidate':
        args=value['arguments']
        if len(args['pose'])==2 and args.get('point_ids'):
            raise jsonschema.ValidationError('check_candidate requires yaw when checking point visibility',path=['pose'])
    return value


def native_tools(names=None):
    names=('record_task',*EXECUTION_TOOLS) if names is None else tuple(names)
    if len(set(names))!=len(names) or any(name not in TOOL_SPECS or name in SCRIPTED_TOOLS for name in names):
        raise ValueError('Unknown, replay-only or duplicate native tool')
    return [dict(type='function', function=dict(name=name, description=description, parameters=schema))
            for name, (description, schema) in TOOL_SPECS.items() if name in names]


@dataclass(frozen=True)
class Reply:
    message: dict
    action: dict | None
    argument_error: dict | None = None

    @classmethod
    def parse(cls, message, *, report_argument_error=False, model_schema=False, validate_action=None):
        """Validate the native reply without fixing content, arguments or identities."""
        if not isinstance(message,dict) or message.get('role') != 'assistant' or message.get('content') is not None and not isinstance(message['content'], str):
            raise ValueError('Expected an assistant message with optional text')
        calls = message.get('tool_calls') or []
        if not isinstance(calls, list) or len(calls) > 1:
            raise ValueError('Exactly one tool call per decision is supported')
        action = None
        if calls:
            call = calls[0]
            if (not isinstance(call,dict) or call.get('type') != 'function' or not isinstance(call.get('id'), str) or not call['id'] or
                    not isinstance(call.get('function'), dict)):
                raise ValueError('Native function call requires its original identity')
            function = call['function']
            if not isinstance(function.get('arguments'), str):
                raise ValueError('Function arguments must be a JSON string')
            try:
                arguments = json.loads(function['arguments'], object_pairs_hook=unique_fields)
                call = dict(tool=function.get('name'), arguments=arguments)
                action = validate_call(call,model_schema=model_schema) if validate_action is None else validate_action(call)
            except (ValueError,jsonschema.ValidationError) as error:
                if not report_argument_error or function.get('name') not in TOOL_SPECS:
                    raise
                detail = dict(status='refused', reason='invalid_tool_arguments', tool=function['name'],
                              path=list(getattr(error,'absolute_path',())), detail=str(error).splitlines()[0][:500])
                if model_schema and function['name']=='record_task':
                    detail['guidance'] = ('检查 path 指向的字段。顶层只传 goals。每项用 goal_id、stage、description，'
                                          '地点按 stage 写入 target，完成条件写入 conditions。省略未设置的字段。')
                return cls(copy.deepcopy(message),None,detail)
        elif not (message.get('content') or '').strip():
            raise ValueError('Empty model reply')
        return cls(copy.deepcopy(message), action)

    @classmethod
    def fixture(cls, action):
        """Explicit synthetic action source; never adapts a production API reply."""
        validate_call(action)
        return cls.parse(dict(role='assistant', content=None, tool_calls=[dict(
            id='fixture_'+uuid.uuid4().hex, type='function', function=dict(name=action['tool'],
            arguments=json.dumps(action['arguments'], ensure_ascii=False, allow_nan=False)))]))
