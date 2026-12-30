# Agent 长程导航技术实现

Agent 把用户指令登记为一组有序要求。每轮最多提交一次工具调用，具体权限取决于当前阶段。导航适配器返回执行反馈，局部任务工作器处理连续跟随和桌边选点。会话依据这些反馈构造完成证据，模型据此决定是否提交完成。速度指令由导航与安全进程处理。

## 模块与调用关系

| 模块 | 入口 | 读写内容 |
| --- | --- | --- |
| [工作流](../../decision/agent/workflows/common.py) | `make_loop` | 组装目录、导航适配器、会话、模型和请求上限。各运行方式在 [workflows](../../decision/agent/workflows/) 选择反馈来源 |
| [执行循环](../../decision/agent/core/loop.py) | `AgentLoop.run / tick` | 消费用户事件，推动会话，发起或取回一个异步决策，将响应和工具结果写回对话 |
| [任务会话](../../decision/agent/core/session.py) | `AgentSession.tick / prompt / call` | 保存任务修订、当前阶段、活动调用、可用观察、等待原因和完成记录 |
| [任务要求](../../decision/agent/core/tasks.py) | `normalize_registration`、`TaskGoals.record / current / select` | 规范化模型输入，按楼层目录校验要求，分别记录用户目标与本次选点 |
| [选点与提交](../../decision/agent/core/navigation_actions.py) | `submit_point / submit_route` | 检查点位、换位许可、必经点顺序及终点要求，交给会话提交 |
| [导航技能](../../decision/agent/tools/navigation.py) | `NavigationSkill` | 维护活动句柄、导航进度、受阻证据、停止与取消反馈 |
| [任务监控](../../decision/agent/core/monitor.py)与[完成判据](../../decision/agent/core/completion.py) | `TaskMonitor.update / take`、`stage_evidence` | 前者产生复核事件，后者计算当前能证明的事实及缺项 |
| [模型请求](../../decision/agent/core/model.py)与[工具投影](../../decision/agent/core/model_projection.py) | `Model.decide`、`ModelProjection` | 拼装消息和本轮工具定义，缩短引用，解析响应时还原真实编号 |

### 会话状态与反馈

一次指令由 `task_id` 和 `revision` 标识，阶段由 `goal_id` 标识。单次导航另有调用句柄。相同目的地重发后，旧句柄的到达结果不能结束新调用。`AgentLoop.tick` 先执行 `session.tick()`，因此等待模型返回时仍会更新反馈和处理人工事件。

| 会话条件 | 处理及下一状态 |
| --- | --- |
| `ready`，当前没有模型请求 | 生成提示词、图像和决策上下文，提交一次请求。回复到达后校验上下文和调用权限 |
| `waiting_navigation` | 跟踪当前调用的接收、执行、保持、取消和停稳状态。到达或异常可以触发下一次决策 |
| `waiting_observation`、`waiting_monitor` | 保存等待时的观察或监控条件。收到不同的观察或待处理事件后唤醒。等相机时仍处理导航变化 |
| `waiting_user`、`needs_clarification` | 前者等待原指令明确要求的继续口令，后者等待补充信息或故障处理。答复和任务替换分别处理 |
| 停止、接管、跳过或替换 | 先收回活动调用，等待匹配的停止反馈。替换产生新修订，人工跳过未完成阶段只能得到部分完成。停止未确认会保留原因 |

| 运行模式 | 可用反馈与权限 |
|---|---|
| 仿真 | 用参考规划、DWA、独立安全和差速积分生成运动反馈，无实时 RGB 渲染。 |
| 保存观察或运行时影子 | 读取录制场景或当前有效观察，可提交影子目标和取消。 |
| 人工驾驶 | 只读连接观察会话，按有效定位及停稳反馈检查到达，使用短时参考路径供人驾驶。 |
| 自主实机 | 显式授权的运行时接收地图目标、有序路线和跟随意图。人工使能、独立安全、接管和急停继续生效。 |

启用 `--agent-observations` 后，后台限频准备同期 RGB 和占据图。未启用封存时，在线及按实机调度的 bag 回放只保留最新待处理扫描。定位失效或观察所属的会话改变时，旧任务作废。启用 `--agent-follow-candidates` 才会为跟随选人准备二维检测和三维关联。[输入选项](../系统运行手册.md#可选图像与决策输入)

[观测线程](../../decision/agent/adapters/runtime.py)先以压缩级别 1 无损编码 PNG。超过 1,125,000 字节时按默认级别重新压缩，仍超限就丢弃该帧。单帧处理失败后，线程继续接收后续观察。运行报告的 `agent_observations` 记录丢帧数、最近一次失败原因和最近成功发布的场景时间。

不取图的状态请求携带上次观察的指纹 `known_observation`。[运行时](../../runtime/command.py)按请求选择普通观察或跟随候选观察，指纹相同时只确认观察未变。客户端从本地副本恢复这条记录。导航反馈、车辆状态和观察有效性仍由运行时逐次提供。请求图片时返回完整观察，观察失效时清除缓存。[局部图解码](../../decision/agent/tools/observations.py)只缓存最近一份只读栅格字节，每次使用仍核对场景和栅格信息。

[传感器信息](../../decision/agent/tools/sensors.py)按文件内容缓存车辆、相机和 IMU 三份 YAML 的解析结果。文件内容改变后重新解析。每帧仍按当前车辆的外参计算视野，并核对图像尺寸、坐标系、内参和时间戳。

人工驾驶时，Agent 在限定时间内请求参考路径预览，按实测经过的途经点更新。预览线只能帮助操作者驾驶。是否真的经过指定地点，要查[实测路线](../navigation/技术实现-任务与路线.md#agent-有序地图目标)。

## 任务登记与目标约束

[登记提示词](../../decision/agent/configs/registration_prompt.txt)只使用登记工具集。`record_task` 顶层接收 `goals`，共 1 至 16 项。每项必须包含唯一的 `goal_id`、`stage` 和 `description`。字段校验失败时，工具回复包含字段路径、原因和填写提示。程序保留原始调用，任务单不变。下表列出模型提交的字段。会话内部把导航类型写入 `kind`，技能类阶段写入 `kind=skill` 和 `stage_type`，原始要求保存在 `requirement`，本次接受的位姿另存为 `selected`。

| `stage` | 目标字段与验证 | 执行入口 |
| --- | --- | --- |
| `point` | `target.id` 或 `target.position=[x,y]`，坐标单位为米。允许附近停车须在 `conditions.nearby_stop` 引用用户原话，未给上限时取 0.75 m | `navigate` |
| `region`、`reference` | 前者检查区域包含关系。后者按参照物、距离上限和朝向条件检查自主选择的位姿 | `navigate` |
| `route`、`sequence` | 前者由模型选途经点。绕圈提示优先用含终点在内的三个点，允许说明理由后加点。后者的 `target.checkpoints` 有 2 至 16 项，中间项可给 `any_of`，终点必须唯一 | `navigate_route` |
| `observation` | 使用阶段开始后取得的观察。后续跟随指定本阶段为人物来源时，须先保存可复用外观才能完成 | 观察、选人和完成工具 |
| `follow` | 可用 `person_source_goal_id` 指定此前保存人物的观察阶段，只接受该阶段最后确认的参考。通过路口 1 后继续跟随时另登记 `follow_passage` 和原话 | [T2](技术实现-T2行人跟随.md) |
| `seating` | 已标注的桌子可用 `table_id`，目标描述和图像选区在启动时核对 | [T3](技术实现-T3桌边停靠.md) |
| `elevator`、`assisted_passage` | 乘梯记录 `floor_id`、`to_floor`。人工通行记录通行处和可选 `exit_side` | [楼层交接](../../decision/agent/workflows/floor_handoff.py)、[通行状态](../../decision/agent/core/assisted_passage.py) |

`conditions.initial_yaw` 限制首次停靠，`required_yaw` 限制最终朝向，单位均为弧度。`visual` 区分必须满足的条件和偏好。`robot_inside_region_id` 约束完成时轮椅所在区域，乘梯按目标层查找。`wait_after` 必须引用等待指令。`monitor` 管理触发条件，`execution_notes` 记录执行提示。可执行几何约束以 `TaskGoals.geometry`、`checkpoint_met` 和实测进度为准。

## 输入、模型与工具

### 上下文与图像

1. **固定输入**包括用户指令、楼层目录、参考地图和可用的 `vehicle_context`。`mission_start` 来自当前任务有效定位。跨层目录只省略与当前层完全相同的副本。
2. **登记转执行**时，[Conversation.begin_execution](../../decision/agent/core/conversation.py) 清空规划阶段的工具交换及字节计数，将有序要求和澄清答复作为 `registered_task_plan` 加入固定输入。执行和监控共用[执行提示词](../../decision/agent/configs/system_prompt.txt)。`take_model_phase` 选择思考强度。
3. **执行历史**按完整交换组保留。默认最多 32 组、48,000 个编码字节。任一上限超出就移除最旧组，至少保留最新一组。原始任务单独保存。周期观察随当前状态更新，人工保存的关键帧可按需读回。
4. **当前输入**由 `prepare_current_images` 和 `prompt` 生成。`current_state` 包含阶段、反馈、监控、候选检查及 `completion_evidence`。模型请求同时保存生成时的 `context`，供迟到响应校验。

| 视觉输入 | 构造与有效范围 |
| --- | --- |
| [固定图与空间视图](../../decision/agent/tools/spatial.py) | 目录坐标属地图 `frame_id`。概览画当前车姿和实测轨迹，定位中断处分段。局部放大图在导航栅格覆盖处使用融合结果，外侧沿用静态图。`query_map` 返回静态裁剪，新观察沿用范围并按可用数据恢复叠加 |
| 当前 RGB 和编号人物 | [图像编码](../../decision/agent/core/media.py)将当前 RGB 等比缩到长边最多 768 像素，在输出尺寸画青色框和黄色编号，再编码为 JPEG。编号靠近框角，优先选择与已有编号重叠较少的位置。人物号只在对应图像和候选表内有效。外观参考仍从原图裁剪。相机视野估计或静态射线不能证明当前实际可见 |
| 历史 RGB | [关键帧](../../decision/agent/core/keyframes.py)每修订最多 24 帧，同一观察去重。保存时核对任务上下文和本轮模型实际读取的图像，不因推理超过 3 秒拒绝存档。读回保留原采集时间和地图关系，不能用来证明当前已到达或前方可通行 |
| 乘梯 | 暂停来源地图定位时使用独立 RGB 和雷达观察。切换楼层后更新目录和参考图，临时乘梯历史不进入普通执行对话 |

实机导航反馈向模型提供底盘状态、状态是否有效以及有无活动目标。中断后重新决策时，[恢复模块](../../decision/agent/core/recovery.py)将历史中断原因与恢复时的检查结果分开提供。只有确认已使能、停稳、定位有效且没有活动目标时，才提示恢复检查通过。后续动作仍按最新反馈检查。

[SessionTransport](../../decision/agent/core/model.py) 在一次会话内最多保留 6 份固定地图、人物参考或历史关键帧的编码结果。原图字节、目标尺寸和编码格式都相同时，复用图像字符串。每次请求仍核对来源和时间，重新组装消息。当前 RGB、人物编号和实时地图不进这个缓存。会话结束时清空缓存。

`ModelProjection` 将视图、观察、关键帧、人物参考和地图分别映射为 `v/o/k/r/m` 前缀的短编号，轨迹显示用 `p`。原始对应表写入 `api_request.model_references`。只能解析本轮允许且类型一致的引用。模型看不到的 `goal_id`、`view_id` 或 `observation_id` 由本轮确定的上下文补入。

### 工具清单

下表按[工具契约](../../decision/agent/tools/framework.py)列出完整参数。括号内为可选参数。`ModelProjection.tools` 还会隐藏能由当前阶段唯一确定的字段。登记阶段只开放前六项。执行阶段按任务类型、观察和活动调用过滤，乘梯观察和重新定位分别使用独立的工具子集。

| 工具 | 参数 | 结果和状态变化 |
| --- | --- | --- |
| `record_task` | `goals` | 校验并保存完整计划，进入首个未完成阶段 |
| `lookup_places` | `name`（`floor_id`） | 查询正式地点、区域及几何，不能用图上的显示序号代替正式 ID |
| `query_map` | （`bounds`） | 返回静态地图和视图编号，更新裁剪区域 |
| `observe_scene` | （`with_follow_candidates`） | 读取已有观察，可请求编号人物。新一帧要单独等待 |
| `wait_for_event` | `event`（`instruction_quote`） | 选择 `navigation / observation / monitor / user_continue`，最后一种核对原话和停车事实 |
| `ask_user` | `question` | 必要信息缺失时等待答复。活动运动须先撤销，已确认的实机零速保持除外 |
| `check_candidate` | `pose, view_id`（`point_ids`） | 返回静态、局部足迹和可选视线检查。仅 XY 时只在能判定任意朝向的情况下给确定结论 |
| `navigate` | `goal_id, view_id`（`pose, point_id, point_ids, yaw, orientation_source`） | 单点阶段选坐标或引用标注点，校验朝向、用户许可及停车空间，接受后记录调用 |
| `navigate_route` | `goal_id, view_id, orientation_source, waypoints`（`final_yaw, waypoint_reason`） | 提交 2 至 32 个有序 XY 点，检查相邻重复、检查点顺序和终点。实际通过判据见[任务与路线](../navigation/技术实现-任务与路线.md#agent-有序地图目标) |
| `get_navigation_state` | 无 | 返回调用状态与实测进度 |
| `cancel_navigation` | 无 | 发起撤销并等待对应反馈，撤销请求本身不证明已停 |
| `set_navigation_monitor` | `goal_id, focus`（[监控触发字段](#任务监测与异常处理)） | 更新当前阶段监控条件 |
| `record_monitor_review` | `goal_id, result, evidence`（`observation_id, visual_priority`） | 记录不足或部分满足的依据，决定继续观察或允许重新选位 |
| `save_keyframe` | `observation_id, reason` | 保存本轮已读图像，返回帧编号 |
| `read_keyframe` | `keyframe_id` | 从当前修订读回历史画面 |
| `select_follow_target` | `goal_id, observation_id, candidate_id, target_description` | 核对编号并保存人物参考，支持为后续跟随提前准备 |
| `start_local_task` | `goal_id, task_type`（`reference_id, target_description, table_id, table_roi`） | 跟随须有确认的人物参考。停靠须有可用目标和当前停稳观察 |
| `pause_map_localization` | `goal_id` | 进入独立乘梯观察，暂停来源层定位 |
| `record_elevator_observation` | `judgment, evidence, retain_observation` | 记录 `completed / not_completed / unknown` 和是否保留本次临时观察 |
| `restart_map_localization` | `pose, evidence` | 在等待目标层定位且无标准起点时提交地图初值 |
| `complete_subtask` | `goal_id, evidence`，就座交接另需 `table_roi` | 复查本轮完成证据，推进阶段或等待跟随停稳 |
| `fail_task` | `reason` | 记录无法继续的原因，处理活动调用的停止 |

实机到达后，`held` 保留导航句柄以便衔接下一次运动。此时工具不再提供 `navigation` 等待选项，已发出的等待调用直接返回当前状态。若当前停稳证据暂时缺失，或 `missing` 包含 `current_rgb`、`new_rgb_after_unsatisfied_visual_review`，普通完成判断暂时隐藏 `complete_subtask` 和 `record_monitor_review`，提示用 `observation` 等待新观测。区域条件正在单独复核时，仍提供该复核所需的工具。

用户要求自主选择观察位置时，`reference` 阶段允许在停稳复核结果为 `unknown` 时重新选点。临时遮挡优先等新图。调整位置或朝向仍要核对当前停稳证据、可通行空间和剩余次数，最多调整两次。判断门的开关以停稳后的 RGB 为主，可参考附近放大图中融合了雷达扫描的导航栅格。静态先验或单个空闲、占据格不能独立证明门的状态。

单点与多点导航都由 `AgentSession._dispatch_navigation` 更新选点。请求被接受或回执不确定时，保存新句柄并清空先前的候选和完成证据。若提交被拒且导航仍持有原句柄，会话恢复原选点，包括保持停车时的原路线。

`SCRIPTED_TOOLS` 另列 `check_goal`、`finish_local_task`、`finish_task`，只供脚本或内部流程使用。模型无需依次调用它们。工具权限、参数互斥关系和补入字段以 `validate_call`、`ModelProjection.validate_action / resolve_action` 为准。

### 模型调用与响应

- 关闭思考时要求调用工具（`tool_choice=required`），开启时允许模型自行决定（`auto`）。登记或执行时，首次只返回文字可纠正一次，连续两次则等候用户或暂停。默认最多请求 512 次，参数为 `--max-requests`。
- Qwen 的 `tool_calls` 和 OpenAI 的 `function_call` 共用[工具校验](../../decision/agent/tools/framework.py)。程序检查工具权限、Schema、互斥参数和重复调用 ID。结果沿用原调用 ID，错误响应保留原文。
- 固定地图、空间图、RGB、关键帧和跟随参考用会话内的短编号显示，原始对应关系存入 `api_request.model_references`。裁剪范围或来源变化时更新 `view_id`。普通请求最多附四张当前图，显式读回历史 RGB 最多再附两张。估算超过 131072 token 时停止该次请求并记录原因。

`valid_context` 比较任务、对话、调用与观察身份，要求连接正常、输入有效、定位可用且来源时间不在未来。导航建议在允许的位姿变化范围内可由 `revalidate_spatial` 用最新视图重查，保留原视图和复查视图。视觉判断仍只引用模型实际看到的 RGB。撤销受阻调用时还要核实同一次受阻和同一路段。

### 服务配置与思考模式

默认读取私有配置 `configs/agent_api.local.json`。命令行可用 `--model` 和 `--api-config` 选择模型及连接配置。运行前核对所用服务允许接收本次任务、地图和相机画面。

| 模型 | 接口 | 凭证 |
|---|---|---|
| `qwen3.8-flash`（默认） | 私有配置的 HTTPS `base_url`，Chat Completions | `SOCIAL_NAV_AGENT_API_KEY` 或私有配置的 `api_key` |
| `gpt-6.1-terra` | 私有配置的 `openai_base_url`，默认 `https://api.openai.com/v1`，Responses 采用 `store=false`。代理遵循 `HTTPS_PROXY`、`NO_PROXY` 及 HTTPX 环境设置 | `openai_api_key` 或 `openai_api_key_file`。官方地址也可使用 `OPENAI_API_KEY` |

`--thinking-mode planning` 按阶段使用下表的默认设置。可分别覆盖 `--planning-thinking-mode`、`--execution-thinking-mode` 和 `--monitor-thinking-mode`，也可以用 `--thinking-mode` 统一指定强度。

| 模型 | 可选强度 | 默认登记 | 默认执行 | 默认监控 |
|---|---|---|---|---|
| Qwen | `off`、`low`、`medium` | low | off | off |
| GPT | `off`、`low`、`medium`、`high`、`xhigh` | low | low | low |

客户端默认保持请求开头稳定，以便服务端复用缓存。Qwen 还支持显式标记。会话记录保留实际模型、思考强度和服务端返回的 `usage`。缺少用量时保留未知。用 `timing.call_id` 对齐 `api_response`、`model_result_consumed` 和 `model_tool_processed`，可区分模型等待和本地处理。[计时口径](../推理速度记录.md#计时口径)

## 任务监测与异常处理

普通跟随和乘梯省略 `monitor` 时，`TaskGoals.monitor_for` 分别采用 15 s 和 5 s 周期。显式空对象关闭这两个默认周期。就座交接优先在指定复核区域内逐次判断，未指定复核区域时沿用轮椅必须进入的区域。两者都没有时默认每 5 s 判断一次。乘梯暂停定位时只支持 `focus` 和 `interval_s`。`TaskMonitor` 按来源时间计算，待处理事件按类型合并。

每轮监控使用同一份导航反馈判断状态变化、计时和观察更新。原地观察没有导航句柄。首次等待监控事件后，同一阶段内等待模型回复、等待新图像和再次等待事件共用区域记录与计时。轮椅留在同一区域时，普通进入事件只报告一次。

定位失效会清除位姿相关证据。因反馈失效而丢弃的待处理超时，在有效反馈恢复后仍可触发。已交给模型的超时不会重复触发。切换阶段或重新配置监控会重置监控状态。

| 输入 | 计算和触发条件 |
| --- | --- |
| `interval_s / timeout_s` | 周期范围 5–300 s，超时范围 10–3600 s。上次复核和阶段起始时间分别计时。超时只触发一次，时钟回退时重置计时基准 |
| `distance_m / rotation_rad` | 累加相邻有效位姿的平移范数与归一到 ±π 后的绝对转角。范围分别为 0.5–50 m、0.2–6.3 rad。采样间隔超过 2 s 时重新起算 |
| `progress_interval_s` | 10–300 s。相对进展基准移动至少 0.1 m、转过至少 0.15 rad 或路线序号改变，都重置计时。没有进展只触发复核 |
| `stopped_s` | 0.5–300 s。要求反馈连续停稳，位姿间隔超过 0.5 s 时重计。恢复运动撤销未消费的停稳通知 |
| `region_ids`、`continuous_region_id` | 进入多边形时触发。持续区域配合 `review_mode=after_result`，每次判断后等待不同的观察，离开或定位失效时中断 |
| 规划或控制受阻 | 同一路段至少两次独立扫描，首末测量相隔至少 3 s。控制连续 10 s 找不到可用速度单独报告。重复帧、等待计算、车速为零不能代替受阻证据 |

位姿监控先检查地图关系、有限值、测量时间和坐标系。位姿年龄须在 0–0.5 s 内，重复时间戳不累计。对无活动导航且同目标同原因连续三次被拒的情况，`AgentLoop.repeated_refusal` 中止重复尝试。

路段持续受阻且任务允许改道时，先撤销原导航，收到新的停稳测量后再提交替代路线。原终点、终点朝向和已经核实的经过记录都要保留。换地图或重置局部定位后，原检查点记录失效。

正式室内外拼接图的坡道只供途经。任务登记拒绝要求在坡道内结束的区域任务和有序路线。提交单点或路线终点时，程序用车体外接圆检查终点是否触及坡道。该检查不限制途中保护停车。

多点路线的末段超过滚动规划距离时，Agent 只在终点附近构建代价图，核对引导路径所需的净空。静态图净空不足时，可用覆盖终点的当前局部图复核。若净空达到裁剪半径，返回值仅表示下限。此检查不证明整段路线可达。实际规划仍使用导航工作区，工作区格数须满足规划配置的 `max_cells` 限制。

北门和凸起的系统等候阶段可以复用上一段的停车位置。若仍需前进，程序先查静态地图。标准点能容纳所有朝向时建议坐标，否则检查面向入口的车体轮廓，必要时在同侧附近另选位姿。执行前仍须复核最新占据。

在系统等候阶段或跟随至北门的阶段，若当前任务与反馈一致，定位有效且已在入口等候范围内停稳，整车距入口边缘至少 0.5 米，程序即可撤销自主目标。确认退出使能、目标清空并收到新的停稳反馈后，才提示人工通行。用户明确指定的精确停靠任务仍按原目标验收。

系统生成的等候阶段和跟随至北门的阶段支持行驶中[提前接管](../../decision/agent/core/assisted_passage.py)。从室内出北门时，车体基准点距门线不超过 6 米、横向距门线中点不超过 3.5 米，且整车距门线至少 0.2 米，即可识别手柄接管。自动等候仍限纵向 4 米、横向左右各 2.5 米。

系统核对入口侧位姿和手柄退出使能反馈，撤销原目标，保留等候阶段为未完成。若仍在入口接管范围内，停稳后重新使能会恢复入口阶段。若整车已到对侧，停稳并重新使能后一起记录人工衔接和通行完成。通行为末项时，在对侧停稳并保持未使能即可结束。用户另外指定的停靠、观察和途经要求仍单独核实。

若在系统等候阶段之前接管，且当前任务只要求到达一个区域，程序会在中断恢复期间核对手柄驾驶轨迹。多点路线仅剩最后一个区域未到达时也适用。定位须先在入口接管范围内记录到轮椅进入目标区域，再由相邻位姿证明穿过指定通行线。整车在对侧停稳并重新使能后，程序一并完成区域导航、等候和人工通行。仅在门外恢复定位不足以证明经过入口。带指定朝向、观察或等待要求的区域任务不能这样完成。

普通人工通行中串口重连会清除旧的使能确认，保留入口位姿。交接后若原地图重新关联，须保持底盘未使能且没有活动目标。程序核对时钟、局部定位会话、地图版本和关联会话，确认新一代关联、定位和停稳证据都来自交接之后且在 0.5 秒内，才更新通行上下文并清除旧观察。后续自主路段仍须核对整车已在对侧停稳并由操作员重新使能。跟随任务另行核实人物身份。

地图关联中断时，导航适配器分别检查局部定位连续性和原地图身份。

| 运行方式 | 丢失关联时 | 恢复条件与后续处理 |
| --- | --- | --- |
| 自主单点或多点 | 暂停运动，撤下参考路径，保留当前目标和已核实的检查点 | 局部定位须持续有效。若 2 秒内定位已恢复地图位姿，允许从首次恢复时起最多 0.5 秒等待新场景送达，期间继续停车。核实同图新关联后从当前位姿重新规划。超时、换图或局部定位会话改变时取消目标。 |
| 有图自主跟随 | 暂停运动并撤下跟随点，保留当前任务与人物外观参考 | 沿用自主单点的恢复时限和地图检查。恢复后清除旧轨迹与目标，等待新观测确认身份，再生成跟随点。人工通过路口期间沿用交接检查。 |
| 人工驾驶 | 若只是地图关联中断，保留阶段和目标，暂停执行工具并撤下预览 | 核对原地图及修订、关联对象和局部定位会话。取得新一代关联及中断后的定位后，重新累计停稳时间和多点经过记录。换图、定位重启或断连按中断处理。 |

## 完成证据与阶段切换

`stage_evidence` 返回模型可读的事实和内部证明。`completion_evidence.missing` 列出缺项。证据可用时，请求上下文保存 `completion_offer`。模型给出 `complete_subtask` 后，`AgentSession.complete_subtask` 重新计算事实并比较证明身份。缺项返回 `completion_evidence_unavailable`，变化返回 `completion_evidence_changed`，两种结果都保留当前阶段。

| 阶段 | 完成时需要核对的事实 |
| --- | --- |
| 导航与路线 | 实测位姿、朝向、原始约束、已经过的检查点、匹配的到达与停稳反馈。自主执行还核对 `criteria_held`、调用身份和使能周期，到达后保持零速，等待新的停止反馈。人工驾驶使用独立的[到达容差](../navigation/技术实现-任务与路线.md#到达反馈) |
| 观察及视觉要求 | 观察阶段使用进入阶段后取得的 RGB。硬性视觉要求用停稳后的图像，同框条件须由同一帧证明。每阶段最多接受两次视觉位姿调整，改变停车位置仍需用户许可 |
| 跟随至指定区域 | 仅要求轮椅入区时，有效地图位姿进入区域就请求停止跟随。收到本次跟随的停稳反馈后，Agent 复核轮椅仍在区域内并调用 `complete_subtask`，无需再次看见人物 |
| 跟随至人物停下 | 登记 `conditions.target_stopped` 后，Agent 结合当前画面、历史观察和可用的[目标运动证据](技术实现-T2行人跟随.md#目标运动证据)判断。没有其他视觉要求时，近距离丢失轨迹仍可复核。系统核对已登记的区域条件，收到 Agent 的结束判断后请求停车，确认停稳后完成 |
| 跟随至就座并停靠同一桌 | `conditions.target_seated` 要求下一项为未指定固定桌号的停靠。已建立跟随后，即便三维轨迹丢失，Agent 仍可根据参考外观和当前 RGB 确认同一人已坐下，同时提交桌框。匹配的停车反馈到达后才切换任务。停靠阶段对照就座关键帧，在新的停稳画面框出同一桌，不再要求重新认人 |
| 跟随并观察人物动作 | Agent 核对目标身份和动作画面后请求停止跟随，收到匹配的停稳反馈后才能结算 |
| 停靠 | 手选最终位姿经到达和停稳核对后自动完成。模型选点和采用模型建议还要检查本轮停稳后 RGB 的指纹和时效，见[停靠完成反馈](技术实现-T3桌边停靠.md#阶段与完成反馈) |
| 乘梯与人工通行 | 对照交接记录和目标侧定位，核实登记的目的层或目的侧及完成区域 |

`_complete_stage` 保存检查结果和模型结论。存在明确的等待条款时进入等待，否则进入下一阶段。全部完成后处理零速保持释放、退出使能和整项任务状态。

### 乘梯与楼层切换

1. **进梯前**，自主交接目前支持二楼到一楼。任务遗漏二楼电梯等候区时，系统补上这一站，用实际位置和区域多边形判断到达。撤销来源导航、退出使能并取得新的停稳反馈。
2. **乘梯时**，操作者驾驶并操作电梯。工作流暂停来源地图定位，独立读取 RGB 和雷达。若启用任务录包，先等录包就绪。默认每 5 秒结合新观察判断一次。
3. **出梯后**，用新扫描在目标楼层重新定位。有标准起点时参考该点和当前画面，否则结合等候区地图与出梯扫描选初值。启动失败或 30 秒内未建立地图关联，可在原任务中用 RViz 重选。
4. **继续任务前**，来源执行进程应已退出。确认目标进程接回原任务、目标地图关联有效、底盘处于未使能状态，操作者才可重新使能。[跨楼层实测范围](../系统实机问题.md#长程任务与人工交接)

## 会话记录

自主执行中断时，[恢复逻辑](../../decision/agent/core/recovery.py) 撤销旧目标。系统记录首次手柄接管，后续撤销目标产生的退出使能反馈不会覆盖接管原因。若 T2 已先释放目标，Agent 只采信同一跟随调用最近 0.5 秒内记录的手柄接管。

手柄接管和地图关联中断共用续跑检查。本地定位必须持续有效，地图关联中断时还要等待原地图及关联会话恢复。底盘退出使能且旧目标清空后，程序核对中断后的位姿和停稳反馈，只接受随后一次人工使能。提前使能、定位会话变化、串口重连、RViz 主动取消目标或 Agent 主动暂停都会取消自动续跑资格。恢复时清空当前阶段的选点和观测证据，由 Agent 根据最新观测重新决策。

若手柄接管或操作员退出使能时尚未进入人工通行阶段，Agent 会在暂停期间核对紧接当前任务的通行要求。它先记录入口范围内的车体位姿，再检查相邻定位点的连线是否穿过标注的门线或凸起中心线。两次测量间隔不得超过 0.5 秒，位移不得超过 0.8 米。记录到跨线后，允许在出口侧纵向超过 5 米处停稳，横向范围和整车净距要求保持不变。

恢复时，原地图和定位会话必须仍然有效，整车已在指定对侧停稳并重新使能。此时可一并完成入口等候、通行及直接关联的跟随至北门任务。多点路线仅在前序检查点已核实、人工驾驶实际进入末段指定区域且没有额外要求时一并完成。缺少证据时恢复原阶段。串口重连后仍须人工恢复任务。

跨会话恢复由 [历史任务读取](../../decision/agent/core/reuse.py) 核对原登记、地图、标注和进度。执行入口的 `--resume-session` 保留任务原点、连续完成的子任务和已核实的中间检查点，在新会话中生成新任务身份。`--reuse-session` 只复用登记。两者都不继承旧目标、底盘授权或到达反馈。

[Store](../../decision/agent/core/store.py) 使用 SQLite。`state` 存当前快照，`events` 按 `seq` 存事件，`map_images` 和 `request_images` 保存地图及按摘要去重的请求图像，`keyframes` 保存关键帧。`follow_references` 和 `follow_reference_versions` 分别维护当前参考及可按编号取回的版本。乘梯临时图像仅在交接期间保留，状态和用量仍入库。复用登记时由 [reuse](../../decision/agent/core/reuse.py) 重查地图、标注和起点，重新记录任务进度。
