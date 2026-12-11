# Agent 运行手册

从仓库根目录运行。先按[系统运行手册](../系统运行手册.md#准备)配置解释器、传感器和楼层地图。外层 Agent 需要托管 API，开始前应确认本次任务、地图和相机画面可发给所选服务。要核对模型、工具和完成条件，见[Agent 长程导航](技术实现-Agent长程导航.md)。

## 启动人工驾驶测试

启动传感器，在两个终端分别激活同一项目环境并执行 `export SOCIAL_NAV_PYTHON="$(command -v python)"`。第一个终端打开观察会话，第二个终端打开需要 PyQt5 的 Agent 窗口。

```bash
bash scripts/interactive.sh observe --agent-observations --floor floor2
```

```bash
"$SOCIAL_NAV_PYTHON" -B -m decision.agent.manual_ui --floor floor2
```

1. 在 RViz 用 `Ground Pose Estimate` 预览雷达起点，核对位置与朝向后点 `Confirm Initial Pose` 启动定位。确认扫描与本层地图对齐后，由操作者用原车手柄驾驶、停车，Agent 只请求参考和观察。
2. 在 Agent 窗口选择观察终端打印的会话目录，核对楼层、语义标注和模型设置。一楼传入 `--floor floor1`。启动持续跟随、桌边停靠或跨层任务前，先按下文准备相应输入。
3. 输入指令并点“开始新任务”。要录包，先勾选“任务执行时自动录制传感器 bag”。复测已登记任务可选历史 `session.sqlite`，核对原指令、澄清、地图和标注后重新执行。

### 查看进度与处理等待

“任务监控”显示当前要求、区域、目标进度和最近的判断。“当前请求”可查看本轮实际发送的消息、图像和工具。“历史记录”可复查工具回复和模型使用的观察。需要补充条件时用“发送答复”。仅在任务登记了等待口令时点“继续”。暂停、恢复和取消均需等 Agent 确认。点“立即复核”会额外请求模型。

### 驾驶、到达与任务中断

根据现场通行情况驾驶。RViz 白线为参考，蓝线为途经点顺序。单点或路线终点须达到要求的位置和朝向并持续停稳。窗口的备用人工确认或终端 `arrived` 仍需通过当前定位与停稳检查。按顺序实际经过中间点即可继续行驶。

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
bash scripts/interactive.sh execute --execute --floor floor2 \
  --agent-observations --agent-execution
# 另一终端，激活本机运行环境后打开 Agent 窗口
python -B -m decision.agent.manual_ui --execute
```

多点路线以同一任务中的定位经过记录为准，终点需持续停稳。Agent 执行窗口接受新任务，历史会话可只读查看。撤销时可在 Agent 窗口取消任务，也可直接点 RViz 的“取消 / 退出使能”或在导航终端输入 `s`。即使 Agent 已退出，后者仍会撤销底盘目标并退出使能。人工再次使能后需重新给目标。

```bash
"$SOCIAL_NAV_PYTHON" -B -m decision.agent execute --runtime-socket /path/to/run/commands.sock \
  --catalog /path/to/catalog.json --instruction '导航到门口' \
  --interactive --output outputs/decision/agent/new_session
```

### 人工乘梯和出梯定位

跨层开始前勾选“跨楼层任务”，准备两层匹配的定位图、静态图与标注。相机和原始雷达独立于定位进程。标准起点需要冻结参考观察及目标地图对应的完整雷达初值，换地图后核对地图 ID 和坐标。[标准起点配置](../../decision/agent/configs/elevator_standard_starts.json)

1. 确认当前的交接模式。**人工驾驶**进入已登记的乘梯阶段后，程序自动关闭来源楼层的只读定位并启动独立传感器观察，进入该阶段无需原楼层的有效定位或停稳回执。**自主驾驶**当前支持二楼到一楼，先在二楼电梯等候区完成停稳和指令要求的观察，等窗口提示来源导航已退出且自主使能已解除。
2. 由操作者用手柄进出电梯，在目标楼层标准起点按参考朝向停稳。乘梯中保留独立 RGB 和雷达观察。Agent 默认每 5 秒比较当前图与参考图。
3. 到达标准起点后，程序用新的扫描和该楼层的雷达初值尝试配准。无标准起点时，Agent 根据出梯扫描和目标地图选点，失败后可结合新扫描和叠图重选。
4. 一楼标准初值启动失败或配准 30 秒仍未建立关联时，程序自动打开 RViz。保持停稳，在 `Ground Pose Estimate` 中重选并点击 `Confirm Initial Pose`。预览不计时，每次确认后重新计时。失败可再选，窗口关闭可点“重开选点窗口”。
5. 目标楼层关联成功后，人工驾驶模式直接继续原任务。自主模式须等窗口提示，再核对扫描、地图和停稳状态，在新 RViz 人工使能。若已提前使能，先退出使能。

### 北门与路口凸起人工通行

选 `--floor floor1_outdoors`。穿越北门和路口 1 的凸起分别交接。先在当前一侧等候点停稳，核实窗口提示且 RViz 已退出使能，再用手柄通过。让整车离开门框或条带，在对侧停稳。后续有自主路段时等提示后重新使能，最后一段则保持退出使能直至确认完成。只要求到同侧等候点时在该侧结束。在 RViz 直接给对侧目标不会创建人工交接。[食堂路线待测项](../后续开发测试汇总.md#实验楼到食堂)

### 手动通过路口 1 后续跟

使用含护线槽条带 `a-06` 的正式拼接图和本车执行档案。旧版标注若只有点 `p-04`，须换用包含条带的配套资产才能启动这项任务。沿用[实机自动执行](#实机自动执行)的启动步骤，将导航终端命令换成下面的示例。将权重路径替换成本机已准备好的文件。

```bash
bash scripts/interactive.sh execute --execute --floor floor1_outdoors \
  --agent-observations --agent-execution --agent-follow-candidates \
  --t2-backend reid --t2-reid-weights /path/to/osnet.engine
```

1. 在 Agent 窗口选择本次会话。可下达“跟着穿红衣的人去食堂，路口 1 由我用手柄通过，过去后继续跟着他”。轮椅在来车侧停稳后，程序撤销自主目标并退出使能。等窗口提示使用手柄，且 RViz 显示轮椅已退出使能，再通过条带。若窗口要求手动点“取消 / 退出使能”，本次自动续跟会中断。
2. 整车离开条带后在对侧停稳。等 Agent 窗口提示整车已到对侧并停稳，再在 RViz 点“轮椅使能”。交接由有效定位、停稳反馈和重新使能推进，无需另说“继续”。
3. 人物尚未走到足够远的位置，或身份仍需重新确认时，轮椅会在出口侧等候。核对首个目标位于出口侧，再观察是否恢复跟随。[恢复判据](技术实现-T2行人跟随.md#手动通过路口-1-后续跟)

## 启用持续跟随

在 `observe` 或已授权的 `execute` 会话增加 `--agent-observations --agent-follow-candidates`，准备当前相机标定、YOLO 权重及所选后端。外层 Agent 从当前 RGB 的编号人物中选择外观参考，建立跟随还需要匹配当前三维轨迹。后端顺序为命令行 `--t2-backend`、本机 `configs/t2_backend.local.json`、入口默认值。[跟随与恢复](技术实现-T2行人跟随.md)

| 后端 | 准备与检查 |
| --- | --- |
| `dspark` 或 `hosted` | 现场未设置后端时使用 DSPARK。托管模式复用外层 API。现场预设默认发送质量 80 的 JPEG，可指定 `--t2-image-format` 和 `--t2-jpeg-quality`。非执行观察可用 `--t2-raw-rgb` 对照原始 RGB，此模式缺少结束跟随所需的当前二维关联。 |
| `reid` | `--t2-reid-weights` 指定 OpenCV CPU 的 ONNX 或本机 TensorRT CUDA 的 FP32 引擎。引擎须与同名 `.engine.json` 配套。更换 GPU 或 TensorRT 时从已核对摘要的 ONNX 在新路径重建。引擎失败会报告错误。 |

需要自主导航后再次跟随同一个人时，选择 `reid`，在指令中指明人物和重逢地点。例如，“记住穿红衣服的人，跟他到走廊口，然后自己去大厅等他，看到同一个人后再跟随。”首次存图时，让目标清楚出现在相机画面中。重逢时，等系统用新观测重新确认并报告跟随已建立，再让目标开始行走。[跨阶段参考如何复用](技术实现-T2行人跟随.md#跨阶段跟随同一人)

需要生成本地权重时，导出工具的帮助列出上游文件与摘要。以下示例从可信检查点构建，并启动本地跟随观察。

```bash
python -B -m decision.osnet.export_reid --help
python -B -m decision.osnet.export_reid /path/to/osnet.py /path/to/checkpoint.pth \
  models/follow_reid/osnet_x0_5_msmt17.onnx
```

```bash
python -B -m decision.osnet.build_reid_engine \
  models/follow_reid/osnet_x0_5_msmt17.onnx models/follow_reid/osnet_x0_5_msmt17.engine
bash scripts/interactive.sh observe --agent-observations --agent-follow-candidates \
  --t2-backend reid --t2-reid-weights models/follow_reid/osnet_x0_5_msmt17.engine
```

本机默认值可写为 `{"backend":"reid","reid_weights":"models/follow_reid/osnet_x0_5_msmt17.engine"}`。切换后端或图像编码后重启观察。第一份 `follow_t2_result` 中的 `reid_model` 给出实际后端、设备和权重摘要。排查时延可加 `--trace-timing` 并保留 `run/timing_input.jsonl` 及 `run/timing.jsonl`。跨层后新启动的运行时不会继承该选项，分析时先确认计时文件属于哪一层。

### bag 回放调试 T2 跟随

脚本在独立 ROS master 中启动单楼层回放、RViz 和 Agent 窗口。下例使用本地 ReID。未配置时，回放入口默认用 `hosted` 发送质量 70 的 JPEG，显式选择 `dspark` 时默认发送 PNG。远程请求会传输录包中的人物图像。使用前确认本次数据授权。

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

查看回放目录的 `interactive/run/reference.jsonl`、`control.jsonl` 与 `t2_requests/`，分别核对目标修订和参考、DWA 结果、源帧与匹配判断。用 `recording_summary.json` 排查归档丢失，外层调用记录在对应 Agent 会话的 `session.sqlite`。

## 启用桌边停靠

确认会话有当前 RGB、局部扫描地图、有效定位和本车轮廓。在运行观察进程的机器上为 `gpt-6.1-terra` 配置凭证，例如在私有文件 `configs/agent_api.local.json` 的 `openai_api_key_file` 字段填写密钥文件路径。外层 Agent 选用 Qwen 时，桌边选点同样需要这份 GPT 配置。[托管凭证设置](技术实现-Agent长程导航.md#服务配置与思考模式)

```bash
bash scripts/interactive.sh observe --agent-observations --agent-seating --floor floor1_outdoors
```

小圆桌 3 的测试使用一楼室内外拼接预设。Agent 窗口选择这次观察会话，由会话加载配套标注。可输入“停到小圆桌3旁边，车头朝向桌面”。如果模型提出观测位，用手柄行驶到位并停稳，等待新图再选点。最终到达停靠位后，以任务监控的完成状态和停稳后的画面为准。遇到足迹或路径拒绝时，可在运行目录的 `seating/` 中复查对应的 RGB、俯视图和 `proposal.json`。[在线选点与接近](技术实现-T3桌边停靠.md#在线选点与接近)

## 自动录制传感器 bag

在开始任务前勾选自动录制，或在 `manual`、`execute` 命令行传 `--record-bag`、`--bag-output-root`。登记结束后，等录包器确认传感器数据已写入才开始执行。跨层任务沿用同一 ROS master 和传感器进程。启动录制失败会阻止执行，中途录制失败会提示操作者。退出后等话题、索引与 SHA256 校验完成再开始下一包。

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

导出需要 ROS Noetic 的系统 Python、Pillow、中文字体及 OpenCV 的 H.264 编码。演示与同级 `assets/` 保持原结构。门口改道演示缺少原参考曲线。用 `SOCIAL_NAV_PYTHON` 或 `--planning-python` 指定带项目规划依赖的解释器用于离线重算；失败的区段仅保留目标和实走轨迹。画面标明现场栅格快照、回放估算代价或离线重算参考的来源，失去定位时仅画车体系扫描。默认精简连续等待，`--mode full` 保留全长，`--keep 30:40` 和 `--cut 40:50` 按首张 RGB 的测量时间选择片段。

### 查询 Agent 状态与标注

```bash
python -B -m decision.agent --help
python -B -m decision.agent status --session /path/to/session.sqlite
python -B -m decision.agent catalog --catalog /path/to/catalog.json
```

标注输出须属于所选静态快照。更换楼层或地图时，按[地图与数据准备](../perception/地图与数据准备.md#创建或更新-agent-语义标注)核对参考、几何和入口。
