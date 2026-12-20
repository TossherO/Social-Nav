# Agent 运行手册

第一次测试建议先用人工驾驶。一个终端负责定位、地图和 RViz，另一个打开 Agent 窗口。**观察模式不连接底盘，操作者负责驾驶和停车。** 自主执行的启动方式和撤销操作见[实机自动执行](#实机自动执行)。

所有命令从仓库根目录运行。先按[系统运行手册](../系统运行手册.md#准备)准备解释器、传感器和楼层地图。外层 Agent 使用托管 API，开始前确认本次任务、地图和相机画面可以发给所选服务。模型和判断依据见[Agent 长程导航](技术实现-Agent长程导航.md)。

## 选择测试任务

在仓库根目录运行 `bash scripts/interactive.sh --help` 查看常用入口。下表使用观察预设，均不连接底盘。需要 Agent 时另开下文的任务窗口。

| 任务 | 观察终端命令 |
| --- | --- |
| [RViz 选点](../系统运行手册.md#现场观察与执行)，无需 Agent 窗口 | `bash scripts/interactive.sh observe` |
| Agent 长程导航 | `bash scripts/interactive.sh observe --agent-observations` |
| [T2 行人跟随](#启用持续跟随)，已配置本地 OSNet | `bash scripts/interactive.sh observe --t2-backend reid` |
| [T3 桌边停靠](#启用桌边停靠) | `bash scripts/interactive.sh observe --agent-seating` |

长程任务需要先跟随再停靠时，可在同一条命令中组合 `--t2-backend reid --agent-seating`。预设自动开启所需观察。现场要让 Agent 提交执行目标，仍须按[实机自动执行](#实机自动执行)单独授权并使能。

## 启动人工驾驶测试

启动传感器。在两个终端激活同一项目环境，都执行 `export SOCIAL_NAV_PYTHON="$(command -v python)"`。以下以二楼普通导航为例。

**终端一**　打开观察会话。跟随或停靠时，在这条命令中加入上表对应的选项。

```bash
bash scripts/interactive.sh observe --agent-observations --floor floor2
```

**终端二**　打开 Agent 窗口。此环境需要 PyQt5。

```bash
"$SOCIAL_NAV_PYTHON" -B -m decision.agent.manual_ui --floor floor2
```

1. 在 RViz 用 `Ground Pose Estimate` 预览雷达起点，核对位置与朝向后点 `Confirm Initial Pose` 启动定位。确认扫描与本层地图对齐后，由操作者用原车手柄驾驶、停车，Agent 只请求参考和观察。
2. 在 Agent 窗口选择观察终端打印的会话目录，核对楼层、语义标注和模型设置。一楼传入 `--floor floor1`。启动持续跟随、桌边停靠或跨层任务前，先按下文准备相应输入。
3. 输入指令并点“开始新任务”。要录包，先勾选“任务执行时自动录制传感器 bag”。复测已登记任务可选历史 `session.sqlite`，核对原指令、澄清、地图和标注后重新执行。

### 查看进度与处理等待

| 现场遇到的情况 | 先看什么 | 怎么做 |
| --- | --- | --- |
| 不清楚在等谁 | “任务监控”里的当前要求、区域、进度和最近判断 | 需要补充条件用“发送答复”。只有登记了等待口令才点“继续”。 |
| 怀疑模型看错目标 | “当前请求”里的消息、图像和工具 | 在“历史记录”对照当时的观察和工具回复。“立即复核”会额外请求模型。 |
| 已点暂停、恢复或取消 | Agent 返回的状态 | 等待确认。人工驾驶者始终负责停车。 |

### 驾驶、到达与任务中断

RViz 白线是参考路径，蓝线表示途经点顺序。按顺序经过中间点即可继续行驶。到单点或路线终点时，按要求调整位置和朝向，再持续停稳。使用窗口的人工确认或终端 `arrived` 也要通过定位和停稳检查。人工驾驶和自主控制的位置容差不同，判据见[到达反馈](../navigation/技术实现-任务与路线.md#到达反馈)。

暂停、取消、进程退出或 RViz 异常时，人工驾驶者负责停车。仅人工驾驶的普通子任务允许手动跳过，收到目标撤销确认后才进入下一项，剩余要求为空时报告部分完成。终端支持 `pause`、`resume`、`cancel`、`answer`、`replace`。

### 命令行人工驾驶

```bash
"$SOCIAL_NAV_PYTHON" -B -m decision.agent manual --runtime-socket /path/to/observation/run/commands.sock \
  --catalog /path/to/catalog.json --instruction '绕圆形区域一圈' \
  --interactive --duration 1200 --output outputs/decision/agent/new_manual_session
```

复用历史登记时用 `--reuse-session /path/to/session.sqlite` 替换 `--instruction`，跨层另加 `--cross-floor`，输出选择新目录。

## 实机自动执行

现场已授权，且已完成定位、独立安全及底盘准备时，显式打开执行通道。在 RViz 确认定位并人工使能后，再从 Agent 窗口选择本次执行会话、核对标注并开始任务。

```bash
bash scripts/interactive.sh execute --execute --agent-execution --floor floor2
# 另一终端，激活本机运行环境后打开 Agent 窗口
python -B -m decision.agent.manual_ui --execute
```

### 中断后继续自主执行

- **临时用手柄绕过障碍**。普通导航识别到手柄接管后会撤销当前目标。人工驾驶到合适位置，停稳并核对定位。若窗口提示重新使能即可续跑，在 RViz 重新使能后，Agent 会从当前位置重做未完成的一项。北门、凸起和乘梯仍按各自的交接提示操作。
- **主动暂停或故障后恢复**。排除故障，核对地图和定位，确认已停稳、旧目标已撤销且底盘已使能，再点“恢复”。单独恢复连接不会触发运动。
- **稍后继续或重启后恢复**。正常退出前点“暂停并保存退出”。若提示停车未确认，先检查现场，必要时按物理急停。重新启动后选择当前执行会话和标注，点“选择历史任务”，打开原会话的 `session.sqlite`，选择“恢复任务进度”。核对预览中的楼层、下一项和检查点数量，定位、停稳并使能后点“开始新任务”。仅打开历史记录不会执行任务。

恢复要求原任务已登记，地图和标注一致。系统保留从第一项开始连续完成的子任务，以及按顺序核实的中间检查点。人工移动不会自动完成子任务，终点仍须重新验证。正在人工通行、乘梯或等待用户回复时，不能通过恢复进度跳过交接。要从头执行，选择“复用计划，从第一项重新执行”。

含“过路口 1 后继续跟随”的计划，复用和恢复都要求当前执行会话支持 OSNet 续跟。恢复进度不会带回旧的人物参考图，重新开始跟随前需要重新确认目标。正常手动过路口时请保持原会话运行，按[续跟流程](#手动通过路口-1-后续跟)操作。

**需要终止时**，点 Agent 窗口的“取消任务”。已明确取消的任务不能恢复进度。即使 Agent 已退出，仍可点 RViz 的“取消 / 退出使能”或在导航终端输入 `s`，撤销底盘目标并退出使能。

也可在终端直接向执行会话提交任务。

```bash
"$SOCIAL_NAV_PYTHON" -B -m decision.agent execute --runtime-socket /path/to/run/commands.sock \
  --catalog /path/to/catalog.json --instruction '导航到门口' \
  --interactive --output outputs/decision/agent/new_session
```

## 人工乘梯和出梯定位

跨层开始前勾选“跨楼层任务”，准备两层匹配的定位图、静态图与标注。相机和原始雷达独立于定位进程。标准起点需要冻结参考观察及目标地图对应的完整雷达初值，换地图后核对地图 ID 和坐标。[标准起点配置](../../decision/agent/configs/elevator_standard_starts.json)

从二楼去一楼时，选择二楼起始会话并勾选“跨楼层任务”（命令行 `--cross-floor`）。换层后一楼自动使用室内外拼接图及其标注和区域规则。

1. 确认当前的交接模式。**人工驾驶**进入已登记的乘梯阶段后，程序自动关闭来源楼层的只读定位并启动独立传感器观察，进入该阶段无需原楼层的有效定位或停稳回执。**自主驾驶**当前支持二楼到一楼，先在二楼电梯等候区完成停稳和指令要求的观察，等窗口提示来源导航已退出且自主使能已解除。
2. 由操作者用手柄进出电梯，在目标楼层标准起点附近停稳，朝向与参考方向大致一致。Agent 默认每 5 秒对照当前 RGB、雷达与参考图。确认已出梯且固定结构布局和方向大致相符后即可尝试定位，无需画面完全重合。
3. 到达标准起点后，程序用新的扫描和该楼层的雷达初值尝试配准。无标准起点时，Agent 根据出梯扫描和目标地图选点，失败后可结合新扫描和叠图重选。
4. 一楼标准初值启动失败或配准 30 秒仍未建立关联时，程序自动打开 RViz。保持停稳，在 `Ground Pose Estimate` 中重选并点击 `Confirm Initial Pose`。预览不计时，每次确认后重新计时。失败可再选，窗口关闭可点“重开选点窗口”。
5. 目标楼层关联成功后，人工驾驶模式直接继续原任务。自主模式须等窗口提示，再核对扫描、地图和停稳状态，在新 RViz 人工使能。若已提前使能，先退出使能。

### 二楼记人，到一楼后再跟随

从二楼启动自主执行时加 `--t2-backend reid`，核对本机 OSNet 权重。观察阶段让目标人物进入前方视野，确保躯干和衣着清晰，无需站在画面中央。多人同时入镜时，可在指令里说明目标的衣着。确认已保存外观后，可由轮椅自行前往电梯等候区。到一楼按上述流程重新使能，目标人物在相机前等到跟随建立后再带路。

经北门和路口 1 去食堂时，核对两次跟随都引用同一个观察阶段。第一段跟随到北门，出门后自主导航连续经过坡道，到坡底平地的停靠点2重新识别。标注朝向默认可选。需要固定视角时可说“经过坡道到一楼停靠点2，按标注方向停靠”。第二段在同一跟随阶段登记路口 1 人工通行、续跟和食堂门口入区条件。乘梯、北门和凸起均需现场人工操作。整程尚待实车验证。

## 北门与路口凸起人工通行

选择 `--floor floor1`。北门和路口 1 的凸起各需要一次交接。在 RViz 直接点一个对侧目标不会创建人工交接。

检查任务计划时，坡道应是连续路线的中间途经点。例如出楼后经坡道到路口 1，应在凸起前的平地停稳。不要复用把坡道列为独立停车阶段的旧计划。遇到行人、障碍或故障时仍可能在坡上保护停车。

1. 若任务只要求到同侧等候点，按普通导航停稳。需要穿越时，可等车辆自动停稳并交接，也可在系统生成的等候阶段、整车仍在入口侧附近时提前用手柄接管。无需点击确认上一项。
2. 核对 RViz 已退出使能，Agent 窗口显示对应的人工通行提示。用手柄驾驶，让整车离开门框或条带，在对侧附近停稳。若窗口仅提示普通暂停，系统尚未识别此次交接。
3. 后面还有自主路段时，等窗口提示整车已到对侧，再重新使能。提前接管后若仍在入口侧，按窗口提示重新使能会恢复等候点导航。车身跨在门框或条带上时不要使能。若通行就是最后一项，保持未使能直到确认完成。[食堂路线待测项](../后续开发测试汇总.md#实验楼到食堂)

普通人工通行时若提示串口重连，先保持停稳。短暂断连保留通行阶段，重连不会自动使能。若反复断连或无法恢复，请停止测试并检查连接。

### 跟随至北门，手动出门后自主导航

使用室内外拼接图并启用持续跟随。例如“跟着穿红衣的人到北门，我用手柄出门，之后自主导航经坡道到路口 1 的凸起前停下”。检查计划中跟随阶段带有 `follow_until_door`，后接系统等候和北门人工通行。另有举手、等待等要求时，先完成这些要求。

跟随已建立且整车仍在北门入口附近时，可以直接用手柄接管。确认窗口显示北门人工通行、RViz 已退出使能，再通过。整车到对侧停稳后按提示重新使能，系统结束跟随并衔接自主导航。如果只提示普通暂停，勿按已通过处理。

### 手动通过路口 1 后续跟

使用含护线槽条带 `a-06` 的正式拼接图和本车执行档案。旧版标注若只有点 `p-04`，须换用包含条带的配套资产才能启动这项任务。沿用[实机自动执行](#实机自动执行)的启动步骤，将导航终端命令换成下面的示例。将权重路径替换成本机已准备好的文件。

```bash
bash scripts/interactive.sh execute --execute --floor floor1 \
  --agent-execution \
  --t2-backend reid --t2-reid-weights /path/to/osnet.engine
```

1. 在 Agent 窗口选择本次会话。可下达“跟着穿红衣的人去食堂，路口 1 由我用手柄通过，过去后继续跟着他”。检查当前跟随阶段带有 `follow_passage`。整车仍在条带入口附近时可直接用手柄接管，也可等轮椅自动停车并交接。确认窗口显示对应人工通行提示、RViz 已退出使能，再通过条带。手动点“取消 / 退出使能”会中断自动续跟。
2. 整车离开条带后在对侧停稳。等 Agent 窗口提示整车已到对侧并停稳，再在 RViz 点“轮椅使能”。交接由有效定位、停稳反馈和重新使能推进，无需另说“继续”。
3. 人物尚未走到足够远的位置，或身份仍需重新确认时，轮椅会在出口侧等候。核对首个目标位于出口侧，再观察是否恢复跟随。[恢复判据](技术实现-T2行人跟随.md#手动通过路口-1-后续跟)

## 启用持续跟随

先准备相机标定、YOLO 权重和识别后端。Agent 从带编号的画面里选人。能存下外观图，只说明能看到这个人，正式跟随还需要匹配当前三维轨迹。[跟随与恢复](技术实现-T2行人跟随.md)

“跟随当前背对相机的人，轮椅进入中转等候区后结束”只要求轮椅入区。检查跟随阶段的 `conditions.robot_inside_region_id` 指向中转等候区。

若要求“轮椅进入中转等候区后，等被跟随者停下再结束”，还应看到“被跟随者需停下（三维实测累计）”。系统核对轮椅入区、人物静止和[跟随距离](技术实现-T2行人跟随.md#目标运动证据)后请求停车。Agent 确认轮椅停稳且仍在区内后结束跟随。旧计划若把停下登记为看图判断的动作，请重新规划。若还要求看到目标举手，应另行登记视觉条件和入区后的持续观察。

在 `observe` 或已授权的 `execute` 命令中加入 `--t2-backend` 可指定后端。沿用本机配置时加 `--agent-follow-candidates` 即可。程序依次查命令行、`configs/t2_backend.local.json` 和入口默认值。

| 后端 | 准备与检查 |
| --- | --- |
| `dspark` 或 `hosted` | 现场未设置后端时使用 DSPARK。托管模式复用外层 API。现场预设发送质量 80 的 JPEG。 |
| `reid` | `--t2-reid-weights` 指定 OpenCV CPU 的 ONNX 或本机 TensorRT CUDA 的 FP32 引擎。引擎须与同名 `.engine.json` 配套。更换 GPU 或 TensorRT 时从已核对摘要的 ONNX 在新路径重建。引擎失败会报告错误。 |

需要自主导航后再次跟随同一个人时，选择 `reid`，在指令中指明人物和重逢地点。例如，“记住穿红衣服的人，跟他到走廊口，然后自己去大厅等他，看到同一个人后再跟随。”首次存图时，让目标清楚出现在相机画面中。重逢时，等系统用新观测重新确认并报告跟随已建立，再让目标开始行走。[跨阶段参考如何复用](技术实现-T2行人跟随.md#跨阶段跟随同一人)

### 手动指定丢失后的搜索点

在有图实机执行会话中启用 `--agent-execution --t2-backend reid`。等 RViz 会话面板显示“T2 可选搜索点”，用 **T2 Search Pose** 在地图上按住左键选位置，沿期望的车头朝向拖动后松开。青色箭头表示搜索点，面板显示坐标和朝向。普通的 Ground Nav Goal 会提交独立导航目标，请勿混用。

- 可以在跟随途中提前选点，也可以等人物丢失、轮椅停下后再选。每次重选替换前一个点。正常跟随时只保存备用点。相机和三维轨迹都丢失且允许继续行驶时，轮椅才尝试前往搜索点。
- 松开鼠标前按 Esc 放弃本次拖动。提交后点“取消搜索点”可清除备用点。若已启用搜索点，轮椅会停止搜索行驶，等待重新识别或再次选点。找回目标后会自动恢复跟随。要中断整个任务并解除使能，请使用“取消目标 / 解除使能”。
- 手动搜索点允许 25 cm 位置误差和 15° 朝向误差，到达后继续观察。搜索点不会替代人物身份确认，也不会解除遮挡停车或人工通行限制。跟随结束、人工通行接管或启用搜索点后找回人物，都会清除该点。

### 准备本地 OSNet 权重

已有可用权重时跳过导出。需要新建时，先用帮助命令核对上游文件与摘要，只从可信检查点构建。

```bash
python -B -m decision.osnet.export_reid --help
python -B -m decision.osnet.export_reid /path/to/osnet.py /path/to/checkpoint.pth \
  models/follow_reid/osnet_x0_5_msmt17.onnx
```

```bash
python -B -m decision.osnet.build_reid_engine \
  models/follow_reid/osnet_x0_5_msmt17.onnx models/follow_reid/osnet_x0_5_msmt17.engine
bash scripts/interactive.sh observe --t2-backend reid \
  --t2-reid-weights models/follow_reid/osnet_x0_5_msmt17.engine
```

本机默认值可写为 `{"backend":"reid","reid_weights":"models/follow_reid/osnet_x0_5_msmt17.engine"}`。切换后端或图像编码后重启观察。第一份 `follow_t2_result` 中的 `reid_model` 给出实际后端、设备和权重摘要。排查时延可加 `--trace-timing` 并保留 `run/timing_input.jsonl` 及 `run/timing.jsonl`。跨层后新启动的运行时不会继承该选项，分析时先确认计时文件属于哪一层。

### bag 回放调试 T2 跟随

脚本会在独立 ROS master 中启动单楼层回放、RViz 和 Agent 窗口。下例显式选择本地 ReID。

回放读取与实机相同的车辆档案 `configs/wheelchair_vehicle.yaml`，包含最低起步指令。要检查实时负载，可追加 `--rate 1 --replay-live-scheduling --trace-timing`。实机调度只支持原速影子回放。退出后对会话的 `interactive/run` 目录运行 `python -B -m runtime.timing_report`，检查预热耗时、控制有目标时的用图年龄和计时丢失数。

**回放与现场的默认值不同。** 回放入口未配置时使用 `hosted`，发送质量 70 的 JPEG。回放显式选 `dspark` 时默认发 PNG。远程请求会传输录包中的人物图像，使用前确认数据授权。

```bash
cd /path/to/Social-Nav
bash scripts/t2_bag_replay.sh \
  --bag /path/to/navigation.bag --t2-backend reid \
  --t2-reid-weights models/follow_reid/osnet_x0_5_msmt17.engine
```

用 `Ground Pose Estimate` 选择本次回放偏移处的雷达起点，确认定位后输入带外观描述的跟随指令。可用 `--pose-file` 跳过手选，该文件须对应 bag、地图和 `--start`。默认二楼、1 倍速。换楼层用 `--floor floor1`，改倍率或暂停都会影响观察时效。回放生成规划建议，车体沿原录制路线运动。

```bash
bash scripts/t2_bag_replay.sh --bag /path/to/navigation.bag \
  --pose-file /path/to/bag_initial_pose.json \
  --reuse-session /path/to/registered_task/session.sqlite --auto-follow
```

自动启动要求历史登记的第一项为跟随，地图与标注相符。`--auto-follow-single-person` 只用于已知单人演示，当前画面须恰有一人与已确认三维轨迹匹配。出现多人时转回外层 Agent 选人。

### 跟随中断时查哪些文件

| 想查的问题 | 回放目录中的记录 |
| --- | --- |
| 看到的是哪一帧，匹配到了谁 | `interactive/run/t2_requests/` |
| 导航何时改了目标，参考路径有没有更新 | `interactive/run/reference.jsonl` |
| DWA 最后给了什么速度 | `interactive/run/control.jsonl` |
| 记录有没有丢失 | `interactive/run/t2_requests/recording_summary.json` |
| 外层 Agent 当时决定做什么 | 对应 Agent 会话的 `session.sqlite` |

## 启用桌边停靠

确认会话有当前 RGB、局部扫描地图、有效定位和本车轮廓。在运行观察进程的机器上为 `gpt-6.1-terra` 配置凭证，例如在私有文件 `configs/agent_api.local.json` 的 `openai_api_key_file` 字段填写密钥文件路径。外层 Agent 选用 Qwen 时，桌边选点同样需要这份 GPT 配置。[托管凭证设置](技术实现-Agent长程导航.md#服务配置与思考模式)

```bash
bash scripts/interactive.sh observe --agent-seating --floor floor1
```

以一楼室内外拼接图上的小圆桌 3 为例。

1. 在 Agent 窗口选择刚启动的观察会话，确认配套标注已加载。输入“停到小圆桌3旁边，车头朝向桌面”。
2. 如果模型先给出观测位，用手柄驶到该处并停稳。等程序取得新画面，模型才会再次选点。
3. 最终到达停靠位后，对照任务监控的完成状态和停稳后的画面。车体放不下或路径被拒时，查看运行目录 `seating/` 中的 RGB、俯视图和 `proposal.json`。[选点原理](技术实现-T3桌边停靠.md#在线选点与接近)

要检查模型当时看到的图像和输出坐标，可按[离线复看](局部决策数据与评测.md#离线复看)生成输入。默认只在本地准备图像，显式请求托管模型才会发起调用。复看结果不改变原导航任务。

## 自动录制传感器 bag

在人工驾驶或自主执行窗口开始任务前勾选自动录制。“包含 RGB (10 Hz)”默认勾选。录包器按相机消息时间戳抽帧，保留原话题名和采集时间，不改变实时相机、模型输入或其他话题的频率。回放只能看到抽取的帧，无法逐帧还原在线视觉输入。取消勾选可省略图像。命令行使用 `--record-bag`，可加 `--bag-without-rgb` 省略图像，用 `--bag-output-root` 指定输出目录。

登记结束后，等录包器确认传感器数据已写入才开始执行。跨层任务沿用同一 ROS master、传感器进程和录制设置。启动录制失败会阻止执行，中途录制失败会提示操作者。退出后等话题、索引与 SHA256 校验完成再开始下一包。

录制目录包含 `navigation.bag`、`capture.json` 和传感器日志。Agent 的事件与模型请求在独立会话目录，用同一任务记录查找。[导航录包诊断](../系统运行手册.md#离线诊断导航录包)

### 回看和导出现场记录

```bash
"$SOCIAL_NAV_PYTHON" -B -m decision.agent.manual_ui --session /path/to/demo/agent/session.sqlite
```

历史窗口只读打开 `agent/session.sqlite`，可看常规阶段的对话、工具和当时的图像。乘梯和重新定位事后查阶段事件。复查演示用同批冻结资产，跨层时每一段都须匹配楼层。

```bash
source /opt/ros/noetic/setup.bash
/usr/bin/python3 -m scripts.field_video \
  outputs/field_demos/20261122_195100_blocked_door_detour \
  --output outputs/field_demo_videos/blocked_door_detour_occupancy.mp4
```

导出需要 ROS Noetic 的系统 Python、Pillow、中文字体和支持 H.264 编码的 OpenCV。演示与同级 `assets/` 保持原目录结构。

- **选择片段。** 默认缩短连续等待。`--mode full` 保留全长。`--keep 30:40` 和 `--cut 40:50` 都以首张 RGB 的测量时间为起点。
- **核对画面来源。** 视频区分现场栅格快照、回放估算代价和离线重算的参考路径。定位失效时只画车体坐标系中的扫描。
- **缺少参考曲线。** 门口改道演示没有原参考曲线。用 `SOCIAL_NAV_PYTHON` 或 `--planning-python` 指定带项目规划依赖的解释器重算。重算失败的区段只保留目标和实走轨迹。

### 查询 Agent 状态与标注

```bash
python -B -m decision.agent --help
python -B -m decision.agent status --session /path/to/session.sqlite
python -B -m decision.agent catalog --catalog /path/to/catalog.json
```

标注输出须属于所选静态快照。更换楼层或地图时，按[地图与数据准备](../perception/地图与数据准备.md#创建或更新-agent-语义标注)核对参考、几何和入口。
