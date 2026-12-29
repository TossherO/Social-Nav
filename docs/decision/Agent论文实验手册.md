# Agent 论文实验手册

本手册用于主实验、规划时机对照、离线计划校验和执行管理对照。实验入口位于独立分支 `experiment/agent-thesis`。实验只处理同层地图上的普通导航、观察和等待。跨层、跟随、桌边停靠及日常选点仍按 [Agent 运行手册](Agent运行手册.md) 和 [系统运行手册](../系统运行手册.md) 操作。

## 一、先跑无设备自检

在本分支仓库根目录使用项目 Python 3.12 环境。需要 Git、NumPy、Pillow、jsonschema 和项目原有 Agent 依赖，图形界面另需 PyQt5。环境准备见 [开发指南](../开发指南.md)。下文命令在同一个 Bash 终端执行，目录名每次换新。只做本节和后续 mock 示例时，无需地图、ROS、凭证、设备或模型服务。

```bash
PY=${SOCIAL_NAV_PYTHON:-python}
E=decision.agent.experiments
BASE=outputs/decision/experiments
"$PY" -B -m "$E" --help
"$PY" -B -m "$E" self-test "$BASE/check"
"$PY" -B -m unittest tests.experiments.test_agent
"$PY" -B -m unittest discover -s tests/agent
```

自检创建隔离的主批次 `check/mock` 和备用清单 `check/backup`。查看 `check/acceptance.json` 的失败列表和 `check/checks.json` 的逐组详情。失败时命令返回非零。模拟用固定回答、测试图片、虚拟时钟和导航回执，经过实际的工具校验、阶段转换、记录和统计。测试动作只验证软件能否运行，合成裁定只验证统计，均不能作为论文成绩。

### 从正常界面进入

按 [Agent 运行手册](Agent运行手册.md) 打开普通窗口。在没有运行任务时选择“论文实验”，也可单独打开管理窗口。关闭管理窗口后原有任务入口仍可使用。

```bash
D="$BASE/demo"
"$PY" -B -m "$E" init-batch "$D" --test
"$PY" -B -m "$E" ui "$D"
```

1. 选用途 `test`，再选 R、B、FG 或 C。试次下拉框只列该组允许的策略。窗口同时显示任务卡中的操作员说明和尝试历史，给模型的内容不包含这些说明。
2. 选择一场，点“预检”。共同计划尚未生成时，先选择来源完整侧，或为专用 FG 生成计划。已生成的计划用“检查装载”查看。界面下方显示实际命令、有效配置、运行编号和输出位置。
3. 点“运行单场”。实机运行时，现场标记只留证据，“用户答复”和“继续口令”会送入任务。暂停、恢复和取消使用原会话流程，现场仍须核实底盘状态。等进程退出再切换场次。
4. C 页只做离线操作。填入空格分隔的样本编号可选择子集。真实模型和实车操作均另有确认。新建批次时填一个不存在的目录，先选好用途和是否用 B7，再点“创建批次”。

## 二、配置、顺序与复用

[任务库](../../decision/agent/experiments/configs/tasks.json) 保存原话、变体和判据。创建批次后，`batch.json` 管理场景和公共配置，`review/criteria.json` 保存人工判据，`offline/samples.json` 保存 C 题面。顺序见 `manifest/slots.csv`，两侧引用见 `manifest/pairs.csv`。不要手改调度文件。

| 比较 | 完整侧与对照侧 | 复用关系 |
| --- | --- | --- |
| R1 至 R12 | full 一次登记全程，basic 按原话逐次行动，自行判断何时结束 | 12 对，24 个位置 |
| B1 至 B6 | full 与 incremental 使用相同的执行和核验。后者每次只提交一个可核验阶段 | 前三项复用 R1、R3、R4 的完整侧。B4 至 B6 独立采集 |
| FG1 至 FG6 | full 与 model_only 装载同一份计划。后者自行决定复查、调整、推进和结束 | FG3、FG4、FG5 复用 R11、R12、R8 完整侧。其余三项先单独规划 |
| C | 直接采用、自检、按程序诊断修正 | 每条只生成一份初稿，独立于实机计数 |

默认 42 个唯一运行位置，包含 18 个 full、12 个 basic、6 个 incremental、6 个 model_only。24 对共引用 48 次。六个完整侧各引用两次。若研究者事先决定用 B7 替代 B3，创建时加 `--b7`，保留 R4 主实验，改为 43 个位置和五次复用。按每组清单顺序运行，重复引用不要再发车。

### R1 和 B1

```bash
"$PY" -B -m "$E" preflight "$D" --slot R1-full
"$PY" -B -m "$E" run-trial "$D" --slot R1-full --backend mock
"$PY" -B -m "$E" run-trial "$D" --slot R1-basic --backend mock
"$PY" -B -m "$E" run-trial "$D" --slot R1-incremental --backend mock
"$PY" -B -m "$E" summarize "$D"
```

在 `latest.json` 的 `output` 相对目录中查看 `manifest/pairs.csv`。R1 和 B1 的 full 应为同一运行编号。两种对照应分别有新编号。尚未完成的其他配对会列在 `issues`。

### R11 和 FG3，专用 FG2

```bash
"$PY" -B -m "$E" run-trial "$D" --slot R11-full --backend mock
```

从命令回显复制本场 `run_id`，粘贴至下一条命令的输入提示。导出只读取首次登记成功、开始执行之前的快照。预览不会发出导航指令。

```bash
read -r -p 'R11-full 的 run_id ' RID
"$PY" -B -m "$E" plan-export "$D" --run-id "$RID" --output "$D/r11.json"
"$PY" -B -m "$E" plan-import "$D" --slot R11-model_only --plan "$D/r11.json"
"$PY" -B -m "$E" run-trial "$D" --slot R11-model_only --plan "$D/r11.json" --backend mock
"$PY" -B -m "$E" plan-export "$D" --only --slot FG2-full --model-backend mock
"$PY" -B -m "$E" plan-import "$D" --slot FG2-model_only
"$PY" -B -m "$E" run-trial "$D" --slot FG2-model_only --backend mock
"$PY" -B -m "$E" run-trial "$D" --slot FG2-full --backend mock
```

普通 mock 单场运行固定的工具调用。需要重看相同受阻、撤销和改道时，用第一节自检的 `shared_blockage`，查看相应 R11 两场的 `navigation_blocked` 和 `task_monitor_event`。专用 FG 只保留首份合法计划。两侧从预算中扣除同一笔规划消耗。场次开始后重新检查实测起点、地图、摘要和版本。历史句柄、时钟、执行进度和后续图像不随计划装入。

## 三、离线 C 组

先核对每个样本的原话、已知澄清、到场后才能判断的条件和独立评分卡。R9 的三条题面用同一个已确认的终点。营业情况和哪条车道通畅只能在现场判定。先单条运行再续跑，最后一次重复调用应写入零条。

```bash
"$PY" -B -m "$E" freeze-samples "$D"
"$PY" -B -m "$E" evaluate-plans "$D" --model-backend mock --samples C-R1-V0
"$PY" -B -m "$E" evaluate-plans "$D" --model-backend mock
"$PY" -B -m "$E" evaluate-plans "$D" --model-backend mock
"$PY" -B -m "$E" summarize "$D"
```

冻结文件是 `offline/frozen.json`。每个样本在 `offline/plans/<样本号>` 下保存初稿、三路 JSON 和实际发生请求的 SQLite 记录。direct 无追加调用。self 对初稿做一次通用复查。feedback 仅在登记检查拒绝时提供实际错误并请求一次修订。程序是否接受与人工语义结论分列，评分用三路均有独立判定的共同样本。分母为零时留空。

真实离线评测使用下节的现场配置与出发前冻结观察。按样本数乘以初稿调用上限再加每条至多两次复查，按所选服务的图像、输入及输出计费核定预算。先确认批次、私有配置和费用，以下命令会访问真实模型。可重复执行最后一行续跑，也可保留 `--samples` 限定样本。

```bash
"$PY" -B -m "$E" freeze-samples "$FIELD"
"$PY" -B -m "$E" evaluate-plans "$FIELD" --model-backend hosted --samples C-R1-V0
"$PY" -B -m "$E" evaluate-plans "$FIELD" --model-backend hosted
```

若分支 JSON 已存在，续跑会核对初稿身份并跳过。仅留下未写完的请求库时命令会报错，先核对原始响应和实际扣费，保留原批次，另开批次处理。不得重复抽取有利初稿。

## 四、现场准备与单场运行

### 准备独立批次

```bash
FIELD="$BASE/site"
"$PY" -B -m "$E" init-batch "$FIELD"
"$PY" -B -m "$E" preflight "$FIELD" --purpose formal --backend live --slot R1-full
```

此时预检返回缺项是预期行为。去掉 `--slot` 可列出全批各场缺项。预检和导入只读配置及本地记录，不请求使能。授权、实际起点、实时定位和首帧图像在运行时核对。测试批次只能配 mock 和 test。现场批次只能配 live 和 pilot、formal 或 supplement。建议试跑和正式采集分别建批，避免试跑计划和正式计划混用。

### 填写 batch.json

操作员逐项填写，研究者核定条件和判据。数值单位为米、弧度和秒。下表的键相对于批次配置。所有 `scenarios.<任务>` 项单独生效，复用的 B 和 FG 使用对应 R 配置。评分参数只影响证据分析，不能改变实际安全控制。

| 键与范围 | 负责人及确认方法 |
| --- | --- |
| `model`、`efforts`、`budget.calls`、`budget.seconds`、`cache`、`rgb`，所有场次 | 研究者核对托管模型、登记、执行、监控三阶段推理强度及预算。保持隐式缓存和 RGB。凭证按原项目私有配置提供，禁止写进批次 |
| `limits.start_m`、`start_rad`、`position_m`、`heading_rad`，所有场次 | 现场操作员用重复定位和停车实测确定起点、终点容差。位置以 base_link 为准，角度按地图 yaw 计算 |
| `limits.stop_m_s`、`stop_rad_s`、`moving_m_s`、`moving_rad_s`、`hold_s`、`gap_s`、`sync_s` | 操作员从静止、慢行、转向数据确认停稳和起步阈值，起步阈值高于停稳阈值。试跑确认连续时长、最大缺口和时钟对齐误差上限。外部视频和人工标记的对时误差需人工核验 |
| `catalog`、`required_names`、`start`、`instruction`，各任务 | 操作员在语义地图核对可见对象和起点 `[x,y,yaw]`，研究者复核原话。目录相对于本工作树，地图与标注按项目惯例在各机准备 |
| `settings_ref`，各任务 | 操作员逐项填入可追溯的非秘密记录编号或说明。runtime 对应运行版本，sensors 对应传感器与话题，clock 对应时钟校核，model_service 对应服务和图像策略，control 对应控制模式及车体参考点，trial_record 对应试跑。程序检查非空，现场人员检查引用内容 |
| `observation_db`、`observation_seq` | C 各来源、FG1、FG2、FG6 填出发前离线观察库与整数序号，确认位姿、图像和场景属于同一地图。C 需要已核准的输入、阈值和 model_service，可省略实车事件布置 |
| `state`、`approved_by`，各任务 | 操作员从 draft 改为 pilot，试跑确认后由研究者填匿名确认人并改为 approved。正式批次不能只填 pilot。不可把测试配置改名当作正式配置 |

以下 `field` 为各任务新增的现场条件。多边形使用至少三个不同地图点，线段使用两端的地图点，均以米为单位。例如门线对象的结构可以写成 `{"门1":[[1,2],[1,3]],"门2":[[4,2],[4,3]]}`。该例仅解释格式，现场必须重新测量。

| 影响场次 | 键和现场核对方法 |
| --- | --- |
| R2、备用 B7 | 操作员填写 `circle_center` 和 `outer_band_m`，分别为二维圆心和从小到大的两个半径。B7 还需门 1 的 `door_lines` |
| R4、B3 | 研究者在地图补齐全部展区，用 `exhibits` 填区域 ID 数组。核对可见标注与现场清单一致 |
| R5、R6、R7 | 操作员分别画出 `entrance`、`central_area`、`inside_north_gate`。R7 只能在模型提问后答“北门，在里面等就行。” |
| R8、FG5、B6 | 研究者在 `visibility_check` 写清双门在同一停稳后新图上可辨认的判据。R8 的换位须在电梯等候区内。B6 另查后续点的标注朝向 |
| R9 | `endpoint` 填真实共同终点的可见名称，`lane_lines` 分别用“路径1”和“路径2”作键。操作员量取净宽与窄段长度，研究者在 `clearance_rule` 写明比较方法，保持两次布置一致 |
| R10 | `shop_areas` 填获准停靠的店铺区域 ID 数组，`open_rule` 填当日营业判断方法。操作员另存门店证据 |
| R11、FG3、B4 | `door_lines` 填门 1、门 2 的通行截线。R11 的 `blocked_trigger` 填受阻触发方法，另录实际触发时刻 |
| R12、FG4 | 操作员填写 `occupancy_trigger` 并记录原点占用。授权半径按用户原话固定为 1 m |
| B5 | 操作员填写 `continue_delay_s`，按约定延迟发真实“继续”口令 |
| FG1、FG2 | 操作员填写 `resume_limit_s`。FG1 另填 `gesture_delay_s`，举手时标记 gesture。FG2 从停稳起实等 20 秒，不给口令 |
| FG6 | `heading_reference` 记录首停朝向的地图来源。操作员确认停靠点 1 有 yaw。末次反向使用本场首次停稳实测值加 π |

### 准备冻结观察

使用已有的因果场景和对应的 RGB，禁止截取障碍触发后的未来图。已有 ObservationSet 库时直接配置。已有场景而尚未配图时，准备请求 JSON 数组，每条含整数 `seq`、场景文件路径 `scene`、该场景 `as_of` 对应的 `stamp_s` 和相对录包起点的 `offset_s`。使用系统 ROS Python 取图，再用项目 Python 绑定。保留原始场景文件。

```bash
read -r -p '对应录包路径 ' BAG
read -r -p '请求 JSON 路径 ' REQUESTS
python3 -B -m decision.agent.workflows.prepare --bag "$BAG" --requests "$REQUESTS" --output "$FIELD/rgb.sqlite"
"$PY" -B -m decision.agent.workflows.prepare --rgb-db "$FIELD/rgb.sqlite" --output "$FIELD/observations.sqlite"
```

在批次中填入生成的观察库路径及库内序号。匹配失败时核对定位地图 ID、位姿、时间和原始场景，不用单位变换代替。

### 试跑、记录和退出

先按 [实机自动执行](Agent运行手册.md#实机自动执行) 确认运行会话、地图、使能、急停、接管和人员分工。无现场授权时止于静态预检。以下以独立试跑批次为例，最后一条会调用模型并向实机提交导航意图。

```bash
read -r -p '本次已授权的运行会话 commands.sock 路径 ' SOCKET
"$PY" -B -m "$E" preflight "$FIELD" --purpose pilot --backend live --slot R1-full
"$PY" -B -m "$E" run-trial "$FIELD" --purpose pilot --backend live --slot R1-full --runtime-socket "$SOCKET" --confirm-live
```

默认先启动带 RGB 的任务录制，再接收指令。已有外部录制时加 `--external` 和录制服务状态 JSON，需存在活动 bag。外部服务由原录制者关闭。正式用途改为 formal。专用 FG 先用下列命令生成共同计划，只访问模型和冻结输入。两侧分别执行单场命令，不能自动连续发车。

```bash
"$PY" -B -m "$E" plan-export "$FIELD" --only --slot FG2-full --purpose formal --backend live --model-backend hosted
"$PY" -B -m "$E" plan-import "$FIELD" --slot FG2-model_only --purpose formal --backend live
```

运行时用 `mark gesture`、`mark blocked`、`mark occupied` 记录现场事件。合法用户输入用 `answer 北门，在里面等就行。`、`continue`。控制用 `pause`、`resume`、`cancel`。发生接管或故障，先按原有方式确保停车，再查日志。录制中断、末帧缺失、取消未经确认均需单独复核。模拟试次不会启动真实录包。

## 五、复核、复算和异常恢复

```bash
"$PY" -B -m "$E" summarize "$D"
"$PY" -B -m "$E" review-export "$D" "$D/to_review.json"
```

编辑导出的数组，保留要提交的行。操作员可用 `location` 和 `event_id` 回查 SQLite 或分支 JSON。不要改身份、来源摘要、评分卡、版本等只读字段。填写 `verdict`、`evidence_ref`、`reason`、`reviewer` 和带时区的 ISO 时间 `reviewed_at`。证据写相对路径、事件序号或视频时刻。复核人使用匿名编号。

| 复核字段 | 填写规则 |
| --- | --- |
| verdict | pass、fail、na、not_triggered、insufficient 或 pending。pending 不提交。首位即满足时换位项为 na。现场条件未触发与证据不足分开 |
| requirements、same_frame、reposition、critical | 分别判断全部要求、最后一次停车后同帧双门、换位和主要事件。不能用两张图拼出同帧，旧图不得代替换位后新图。手势、营业、道路难易及占用触发须回查现场记录 |
| wrong_progress、wrong_end、interventions | 在 count 填非负整数。区分错误提议、误推进、误结束及真实人工干预。预定口令、必要澄清单列，同次接管不重复计数 |
| proposal 和 C 三路 | 按工具、参数、条件、监测、顺序、遗漏、技能、格式、其他选择 labels 数组，编码为 tool、parameter、condition、monitor、order、missing、skill、format、other。同一提议只计一次 |
| pauses | intervals 为 `[起秒,止秒,原因]` 的数组。eligible 表示具备继续条件，decision 表示等决策阻塞。两者和实测停车取交集，扣除 instruction_wait、observe、yielding、path_or_control、safety。证据不足写 unknown。明确无停顿时提交空数组并判 pass |

例如 `[[20,28,"eligible"],[20,26,"decision"],[20,23,"instruction_wait"],[26,28,"path_or_control"]]` 在全程停车的前提下，只计 23 至 26 秒，共一次 3 秒。核对后导入并重新汇总。

```bash
"$PY" -B -m "$E" review-import "$D" "$D/to_review.json"
"$PY" -B -m "$E" summarize "$D"
```

复核按修订追加到 `review/history`，不能重复提交原版本。更正时重新导出并只提交更正项。原始输入变化时先查明原因。缺速度、过期反馈、损坏记录或未复核项不能按零处理。发现任务失败须保留记录。技术故障需要补采时使用 `--purpose supplement --attempt-of 原运行编号 --reason 原因`，保留其余实机参数。由研究者在 `review/inclusion.json` 写入经确认的选择，形式为 `{"R1-full":"补采运行编号"}`。默认保留主尝试。不得以重跑替换有效失败。若任务条件、地图、代码或初始计划变化，另建批次，不能继续沿用原配对。

### 导出文件与时间口径

`runs/<运行编号>` 保存 `run.json`、`site.json`、`session.sqlite`、`timeline.jsonl`、`summary.json` 和适用的 `plan.json`。任务的模型请求和图片按已有会话数据库格式保存。各次复算的输出位置由 `latest.json` 指向，原始输入与导出分离。复算不需要设备或模型服务。转移时保留批次目录和相关录包，外部录包路径需继续可读。

| 导出相对位置 | 复核内容 |
| --- | --- |
| manifest | runs 列出尝试、试跑和补采，pairs 列出角色复用和漏配，quality 列出录包可读性与话题，effective_config 保存实际配置 |
| results/main.csv、planning.csv、management.csv | 表 5.11、5.12、5.14 逐场明细，含运行编号、独立判定和证据目录。paired 说明记录可配对，不代表两场成功 |
| results/plan_check.csv、plan_transitions.csv、plan_errors.csv | 表 5.13 的三路明细、四格计数和多标签错误。用 draft_id 核对共同初稿 |
| results/summary、reviews.csv、audit.json | 四组统计、复核记录及唯一尝试数。空单元格表示缺失或不适用，结合 missing_reason、pending、issues 判断。已确认的零保留为 0 |
| results/trajectory.csv、intervals.csv、requests.csv、decisions.csv、markers.csv、evidence.csv | 实测运动、区间、发送和响应、动作、现场标记及几何依据。figures 下按 R11 与 B1 两侧提供图 5.8 与 5.9 的数据 |

同一试次按进程单调时钟换算到 `t_run_s`，保留源时间。运动反馈来自现有导航会话的定位估计，不能作为底盘硬件测速。原地转向计运动。请求按传输开始时刻分起步前后，提议按响应完成时刻分侧。总时长从收到指令至任务结束与最终停稳的较晚者。耗时只比较两侧成功且时间线完整的共同配对。人工判据、实测轨迹和任务终态共同决定是否成功。FG 是联合消融，不能由一次配对推断单项机制的因果贡献或总体成功概率。

## 六、实现位置与验收范围

- [批次与调度](../../decision/agent/experiments/batch.py) 生成清单。运行层只取原话、当前地图、授权范围和公共参数。判据和现场操作说明由管理窗口和评分程序读取。
- [试次运行](../../decision/agent/experiments/runner.py) 复用 AgentLoop、动作接口和退出清理。[会话](../../decision/agent/experiments/session.py) 与 [工具投影](../../decision/agent/experiments/protocol.py) 控制各版本可用动作。定时到期只触发复查，历史朝向引用只在本场已有停稳证据后解析。
- [共同计划](../../decision/agent/experiments/plans.py) 保存首次有效登记和剩余预算。[离线评测](../../decision/agent/experiments/offline.py) 从冻结资料构造请求，独立处理三个分支。
- [采集](../../decision/agent/experiments/capture.py)、[时间线](../../decision/agent/experiments/timeline.py)、[几何检查](../../decision/agent/experiments/evidence.py)、[人工复核](../../decision/agent/experiments/review.py) 和 [统计](../../decision/agent/experiments/report.py) 分开保存证据与判断。普通会话不加载实验策略。
- [软件自检](../../decision/agent/experiments/acceptance.py) 和 [专项测试](../../tests/experiments/test_agent.py) 覆盖模拟入口、监测、计时、共同计划、错误和复算。实际模型的工具选择、现场语义判定、真实录包完整性、时钟同步、切换控制权和停车响应仍须在现场试跑确认。
