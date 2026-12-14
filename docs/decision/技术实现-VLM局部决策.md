# 局部视觉决策技术实现

局部视觉决策提供观察窗口、图像渲染、模型传输和各任务的响应校验。外层 [Agent](技术实现-Agent长程导航.md) 独立处理长期任务状态。[项目配置](../../decision/vlm/configs/project.json)登记任务提示词、服务和录制参数。

## 后端选择

| 任务 | 运行方式 | 当前接入范围 |
| --- | --- | --- |
| T1 | 默认远程 SGLang 与 DSPARK。服务不可用或 GPU 忙时，可记录原因并使用[本地备用推理](局部决策数据与评测.md#本地备用推理)。 | 单次群组识别与离线评测。连续调度待接入。 |
| T2 | 可选 DSPARK、[托管 API 或本地 OSNet](技术实现-T2行人跟随.md#观察与后端)。 | 运行时持续跟随。OSNet 直接比较行人外观，无需调用视觉语言模型。 |
| T3 | 固定使用托管 Responses API 的 `gpt-6.1-terra`。 | 每次停稳后从新视角选点。 |

单次请求失败时，程序报告所选后端的错误。检查代码和准备输入可以离线完成。

## 公共模块与数据

| 代码 | 主要对象和数据 |
| --- | --- |
| [runtime/decision.py](../../runtime/decision.py) | `DecisionBuffer` 存放观察和数组引用，`push / acquire / consume` 分别写入、选择和读取窗口 |
| [observations.py](../../decision/vlm/observations.py) | `render_window` 输出图像及来源记录。`freeze_window` 固定离线输入 |
| [scene_inputs.py](../../decision/vlm/scene_inputs.py) | 生成带 PID 的 RGB、雷达俯视图和轨迹图层。相机框与三维轨迹的对应关系来自[图像关联](../perception/技术实现-检测与跟踪推理.md#rgb人物框与三维身份) |
| [vlm_api_common.py](../../decision/vlm/vlm_api_common.py) | `make_body` 组织冻结请求，`request_dspark` 发送，`read_stream / parse_response` 处理传输和内容 |
| [T1](技术实现-T1群组识别.md)、[T2](技术实现-T2行人跟随.md)、[T3](技术实现-T3桌边停靠.md) | 分别校验群组成员、人物参考和位姿，决定能否把结果交给调用方 |

<a id="直接运行时的三帧输入与响应接纳"></a>

## 三帧窗口与数据有效期

以下是显式录制决策输入时的处理，持续 T2 使用[自己的相机配对时限](技术实现-T2行人跟随.md#观察与后端)。

1. **选择图像。** 采集端从扫描结束时刻向前找最近的 RGB，最多回看 100 毫秒。内参要与分辨率和坐标系匹配，测量时间不能晚于图像。
2. **关联身份。** 后台只读访问扫描、RGB、内参和人物轨迹。YOLO 找出画面中的人，再与全方向三维跟踪中已确认且本帧有实测的轨迹配对。只画可靠的人框。这个可选步骤失败时，感知导航仍继续运行。
3. **固定三帧。** 以最新扫描 t 为基准，在 t−1 s、t−0.5 s、t 之前或同一时刻分别选最近一帧，每帧最多比所需时刻早 150 ms。保存前按各帧源时间复查图像年龄是否在 0 至 150 毫秒内。缺图不补造，定位或跟踪重置时清空历史。

`decision_inputs/<观察时间_标识>/` 保存三幅 PNG、`input.json`、图像模型和标定来源以及对应关系，不含人工答案。只准备输入时会运行视觉检测和渲染，不请求 VLM。可分别查看 `image_detector_calls` 和 `model_requests`。[运行入口](../系统运行手册.md#日常运行与回看) · [三帧渲染](../../decision/vlm/observations.py)

`DecisionBuffer` 默认保留 48 帧，每槽 4 MiB。定位无效、身份域改变或扫描时间不递增时清空旧窗口。`acquire` 选中记录后，消费者在 `consume` 的有效期内读取底层数组，释放前不得覆盖。`latest_only` 用于只需当前帧的请求。持续跟随的专用时限与空闲时的复制策略见[T2 观察与后端](技术实现-T2行人跟随.md#观察与后端)。

| 冻结记录 | 内容与用途 |
| --- | --- |
| `fields / mapping / pid_to_track` | 模型可见字段、渲染编号和原始轨迹之间的对应关系 |
| `observation_id / stamp_s / clock_domain / scene` | 当前观察及来源场景。回复必须按原窗口解释 |
| `sources` | 逐帧保存人物记录、定位身份、变换、点云数组摘要、RGB 输入和关联来源 |
| `images / trajectories / renderer / display_view` | 图像内容摘要、补偿后的历史轨迹、渲染器与显示范围。原始 RGB 模式将相机和俯视图分开 |
| `input_fingerprint` | 对输入记录计算的摘要。渲染或源数据变化后重新生成，标注复用须核对对应关系 |

## 请求传输和失败处理

通用 DSPARK 请求按顺序插入 `IMAGE_i` 文本和对应图像，最后附用户提示。`make_body` 支持 PNG、JPEG、WebP，使用数据 URL。默认关闭思考，温度为 0，输出上限 1024 token，读取流式用量。请求可选择严格 JSON Schema 或 JSON 对象，实际约束模式随请求记录。

`read_stream` 处理增量内容、结束原因和用量。中断时保留已收到的正文。`parse_response` 检查 JSON 和重复字段，后续由任务模块检查成员、身份和几何语义。非法回复不自动补全，也不自动切换后端。录制器的 `period_s=2`、`rate_hz=0.5` 不控制持续跟随或停靠的调用频率。

## 局部任务调用接口

T1 在 `DecisionBuffer.consume()` 租约内用 `observations.render_window()` 生成三帧记录及 PNG 字节，再调用 `GroupsDecision.social(scene, window, images, now=...)`。`infer()` 发出请求，`accept()` 检查响应、观察身份与源时间，返回人群关系。失败可用 `discard()` 释放请求。[T1 客户端](../../decision/vlm/t1/online.py)

T3 用 `prepare_direct()` 固定原始观测和俯视图到局部坐标的变换，`request_direct()` 请求一次观测或停靠位姿。工作器用最新场景复核提议，停稳后再取新图。[在线选点](技术实现-T3桌边停靠.md#在线选点与接近)

T2 由 [FollowDecisionWorker](../../runtime/follow_decision.py) 消费新观察。DSPARK 与托管 VLM 使用三帧，OSNet 使用单帧人框。T3 请求采用独立的图像和返回协议，不经过通用三帧群组 Schema。

部署、连接和检查服务见[SGLang 服务部署](SGLang服务部署方案.md#仓库远程客户端)。数据准备、标注、模型对照见[局部决策数据与评测](局部决策数据与评测.md)。
