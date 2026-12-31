# Agent 论文实验手册

本手册用于主实验、规划时机对照、离线计划校验和执行管理对照。实验入口位于独立分支 `experiment/agent-thesis`。实验支持同层导航、观察和等待。从一楼室外高台出发时，完整方法和直接执行方法还支持人工通过路口1的地面凸起。跨层、跟随、桌边停靠及日常选点仍按 [Agent 运行手册](Agent运行手册.md) 和 [系统运行手册](../系统运行手册.md) 操作。

## 一、逐场测试

1. 按 [实机自动执行](Agent运行手册.md#实机自动执行) 启动对应楼层的导航和 Agent 自主执行窗口。确认定位、停稳和人工使能，确保现场人员能立即接管。
2. 在原窗口选择导航会话，设置模型、三阶段思考强度和时限。需要原始传感器数据时勾选录包并选择是否包含 RGB。关闭跨楼层和历史复用。
3. 点菜单“论文实验”，选择类别、任务和策略。核对任务原话、操作要求和录包状态，点击“确认现场已准备，开始实车实验”。每次只启动一场。
4. 回到主窗口查看对话、子任务和监控。答复、继续、暂停、恢复、取消沿用原按钮。实验期间停用替换任务、跳过和额外复核。输入事件名后点“标记现场”只写入时间线，留空表示北门打开 `door_open`。切勿把现场标记作为答复发给模型。
5. 等进程结束并核实停车。需要对照时，手动返回或在“论文实验”中选同一任务，点“导航至实验起点”。停稳后重新核对定位和使能，再手动启动下一场。

常规任务仍点“开始新任务”。论文实验复用原窗口，任务文本来自[任务库](../../decision/agent/experiments/configs/tasks.json)。现场说明和评分条件不会作为额外提示交给模型。关闭 bag 录制后仍会保存出发观察和模型图文。

### 从室外高台通过路口1

一楼正式拼接图上的起点须在“室外高台”多边形内。该流程只支持从高台方向向西北侧通过一次。

- `full` 收到路线提示，在全程计划中登记 `assisted_passage`。系统检查计划是否遗漏人工通行，并插入凸起前的等候导航。
- `basic` 只获得通行限制和工具说明。模型自行判断路线、选择等候点并导航，停稳后主动调用 `request_passage`。若位置或停稳证据不满足要求，系统拒绝请求，不代为安排导航。比较结果时，应区分路线提示、计划检查和自主选点对交接结果的影响。

等窗口提示可人工通行并确认已退出使能后，用手柄通过凸起。整车过线并停稳后，按窗口提示重新使能。定位、串口反馈或过线证据不足时先检查状态，不能仅凭点击使能推进任务。完成交接后，完整方法进入下一阶段，直接执行方法继续依据原指令选点。

### 停稳观测与中断恢复

实车实验各策略在导航停稳后等待新拍摄的 RGB，最长等 3 秒。若相机没有更新，模型仍可查看导航反馈，但不会收到停车前的画面作为当前观测。直接决策时，模型可用 `navigate` 的 `point_ids` 检查目标朝向能否覆盖指定标注点。水平视野检查不能证明门的开关状态。

`basic` 和 `model_only` 到达并停稳后，导航状态为 `held`。此时模型可直接提交下一目标，工具列表中不提供 `cancel_navigation`。操作员仍可随时取消任务。

模型在普通导航行驶或受阻时可以撤销当前目标并重新选点。运行时清除旧目标并保持零速。若原使能仍有效，系统取得撤销后的停稳反馈即可继续，无需再次点击使能。撤销不计为到达。

若保留使能的请求失败，Agent 会尝试取消目标并退出使能。人工接管或退出使能后，先检查现场，确认轮椅停稳、定位有效且旧目标已清除，再重新使能。若仍显示暂停，核对状态后点“恢复”。取消整场实验后不能这样续跑。

同一导航会话会保留前一场的实时地图状态。若提示目标位置缺少通行证据，请核对现场和实时地图。静态选点检查通过不保证现场可达。允许自主选位的任务可由模型在要求范围内换位，指定必经点仍须经过。做配对比较时应保持两侧的起始观测条件一致，记录人工干预和版本变化。

### 管理实验起点

首次准备任务时自动记录起点。若位置或朝向不合适，先结束当前任务，将轮椅移到希望的出发位置并调整朝向。确认定位有效、没有活动目标、轮椅停稳且 RGB 可用后，点“重设实验起点”。这一步无需使能，也不会发车。系统保存当前位姿和出发画面，共用同一任务的策略（如 R1 和 B1）一起更新。旧场次和观察仍可复查，重新汇总时旧场次标为 `previous_start`，不与新场次配对。共同计划需基于新起点重新生成，已经冻结的离线 C 输入保持原样。

“导航至实验起点”需要人工使能。核对窗口中的位置和朝向，确认现场可通行且能随时接管后再确认返航。系统通过常规单点导航返回，不调用模型，也不计为实验场次。若已经在起点容差内且停稳，系统不会发车。途中可以点“取消返航”，也可以在 RViz 取消并退出使能。若未确认停车，请立即核对底盘状态，必要时按物理急停。

起点按实验批次保存。切换模型、思考强度、任务时限或任务库后，窗口会使用对应批次的起点。若“导航至实验起点”不可用，请核对当前批次、任务和楼层，并确认窗口已显示参考坐标。

### 可选的无设备自检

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

## 二、对照与复用

窗口按模型、三阶段思考强度、时限和任务库内容摘要在 `outputs/decision/experiments/` 下建立实机目录。任务库变化后自动另开批次，保留原记录。旧题应使用采集时的代码复核。每次运行都有独立编号。下文的 `D` 仅用于模拟示例，`FIELD` 指实机目录。

```bash
D="$BASE/demo"
"$PY" -B -m "$E" init-batch "$D" --test
```


[任务库](../../decision/agent/experiments/configs/tasks.json) 保存原话、变体和判据。创建批次后，`batch.json` 管理场景和公共配置，`review/criteria.json` 保存人工判据，`offline/samples.json` 保存 C 题面。顺序见 `manifest/slots.csv`，两侧引用见 `manifest/pairs.csv`。不要手改调度文件。

| 比较 | 完整侧与对照侧 | 复用关系 |
| --- | --- | --- |
| R1 至 R12 | full 一次登记全程，basic 按原话逐次行动，自行判断何时结束 | 12 对，24 个位置 |
| B1 至 B6 | full 与 incremental 使用相同的执行和核验。后者每次只提交一个可核验阶段 | 前三项复用 R1、R3、R4 的完整侧。B4 至 B6 独立采集 |
| FG1 至 FG6 | full 与 model_only 装载同一份计划。后者自行决定复查、调整、推进和结束 | FG3、FG4、FG5 复用 R11、R12、R8 完整侧。其余三项首次运行自动生成共同计划 |
| C | 直接采用、自检、按程序诊断修正 | 每条只生成一份初稿，独立于实机计数 |

默认 42 个唯一运行位置，包含 18 个 full、12 个 basic、6 个 incremental、6 个 model_only。24 对共引用 48 次。六个完整侧各引用两次。若研究者事先决定用 B7 替代 B3，创建时加 `--b7`，保留 R4 主实验，改为 43 个位置和五次复用。清单顺序只作参考。重复引用同一场时无需重新发车。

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

真实离线评测需先取得全部 R 任务的出发观察和必要标注。将 FIELD 设为相应的实机目录。按样本数乘以初稿调用上限再加每条至多两次复查，按所选服务的图像、输入及输出计费核定预算。先确认批次、私有配置和费用，以下命令会访问真实模型。可重复执行最后一行续跑，也可保留 `--samples` 限定样本。

```bash
"$PY" -B -m "$E" freeze-samples "$FIELD"
"$PY" -B -m "$E" evaluate-plans "$FIELD" --model-backend hosted --samples C-R1-V0
"$PY" -B -m "$E" evaluate-plans "$FIELD" --model-backend hosted
```

若分支 JSON 已存在，续跑会核对初稿身份并跳过。仅留下未写完的请求库时命令会报错，先核对原始响应和实际扣费，保留原批次，另开批次处理。不得重复抽取有利初稿。

## 四、哪些条件会影响实验

系统根据楼层预设读取正式标注，并核对实机地图、定位、使能、停稳、活动目标和 RGB。共同计划和离线 C 使用保存的出发观察。任务要求“回到出发点”时，按本场实际起点核对。不得用模拟记录替代实机输入。

仅以下三种任务首次需要在窗口中选取现场信息。选择会保存供对照策略使用。

- R4 选择全部展品区、展板区和混合展区。按[展区参观判据](Agent短程导航实验任务清单.md#r4-全部展区参观)复核沿途覆盖和返回起点的情况。
  早期采集使用 2 米范围，后续调整为 3 米。复算旧记录时应同时保留原结果并注明判据变更。若记录流完整但部分时段缺少有效位姿，只按实测点统计覆盖，不在缺口处插值。实测点足以证明各区覆盖达标且最终在起点停稳时，可确认几何要求已满足。证据不足时保留未知。时间线有缺口的记录不参与配对耗时比较。
- R9 默认以一楼停靠点2为共同终点。两种方法都收到依据现场观察选路的提示。复核时对照观察内容和实走通道，不能仅凭到达终点判定选路正确。
- R10 多选候选店铺的建筑轮廓。两种方法都会收到所选店名和相同的观察建议。首次观察建议距目标店铺临街外沿 10～15 米。完整 Agent 的提示要求分别登记选店和停车阶段。选店完成时，模型应写明店名与依据，系统把已完成阶段的说明传给后续决策。每个视觉阶段有两次基础换位机会，每多一家候选店增加一次，四家店共可换位五次。基础 Agent 直接选点，不使用阶段换位计数。
  每次导航的停车目标须在所有候选轮廓外，距最近轮廓不超过 15 米。途经点可以更远，但不能落入店铺轮廓。此检查仅针对提交的点，实际路径仍由导航模块检查。最终停车和营业证据按[营业店铺选择](Agent短程导航实验任务清单.md#r10-营业店铺选择)复核。

FG1、FG2、FG6 首次运行时使用出发观察调用模型生成共同计划，尚未向底盘提交目标。FG3、FG4、FG5 先运行对应 R 任务的完整方法。系统自动读取首份已登记计划，检查版本、起点、地图、任务和预算。计划不兼容时停止本场准备，不自动更换计划。

FG6 的共同计划只固定两站的顺序和最后的光照比较。每场分别保存本场两次停稳后的 RGB 和实测位姿。比较时，模型同时看到两张历史图，用 `selected_stop` 选择第一站或第二站。选择第一站后，系统把实测位姿作为返程目标交给模型，仍需模型提交导航。选择第二站可原地结束。离线程序核对停车位姿，光照选择由评审结合两张图和模型说明判断。

若其他题目的修改产生了新批次，且当前题目尚未记录起点，FG3 至 FG5 的“模型自行管理”可沿用唯一匹配且已核对的历史批次。窗口会显示历史起点，可选择“导航至实验起点”，不能在此重设起点。新场次保存在原批次内。

跨版本复用须先核对代码差异是否影响该题，并在原批次的 `review/<slot_id>.reuse.json` 记录成功场次 ID、场次摘要、计划摘要、目标 Agent 代码摘要和核对理由。启动时仍校验原始计划、任务配置、地图和实际起点。记录中的 `public.planner_rev` 保留计划生成版本，`version.agent` 表示实际执行版本。统计以 `reviewed_reuse` 标出这类配对，分析时应单独说明版本差异。

`batch.json` 的 `limits` 提供统一分析默认值，不改变运动控制。普通场次偏离当前参考起点会提示，两个实际起点相距超过 0.25 m 或方向差超过 0.2 rad 时不计为有效配对。共同计划的起点检查在运行前强制执行。运行顺序、试跑审批和补采理由均不限制启动。

只需采集时可留空几何评分字段。需要自动判定时，在采集前填写对应任务的 `field`，位置用地图米制坐标，时间用秒。R1 的 `door_lines` 分别填写门1和门6的通行截线两端，`outside_restroom` 填写洗手间外的终点范围多边形。R2 与 B7 使用圆心和内外半径，R5 至 R7 使用入口、大厅中央和门内区域多边形，R9、B4 与 B7 使用路径或门线两端。FG1 和 FG2 可指定复行时限。缺少相应依据时保留轨迹并将几何结论列为待核对，不自动判成功。

R11 和 FG3 共用门1、门2的 `door_lines`，以及圆形区域的圆心 `circle_center` 和可行带内外半径 `outer_band_m`。评分只统计出门到返程过门之间的绕行，并检查最终是否在中转等候区停稳。结合现场门况、图像和决策记录复核换门依据及是否重复绕圈。同门往返本身不能证明另一扇门关闭。

R3 在 `requirements` 中逐门核对停稳画面、现场记录和最终答复。最近停车距离只帮助查找证据，不能证明看清门的状态。各任务原话及判据见[短程导航实验任务清单](Agent短程导航实验任务清单.md)。

### 可选命令行操作

实机界面无需手动建批。命令行可用 `init-batch` 创建独立目录。下列预检只读本地资料。最后一条会调用模型并允许实车运动，须先核实现场准备。

```bash
read -r -p '实机目录 ' FIELD
read -r -p '当前导航会话 commands.sock 路径 ' SOCKET
"$PY" -B -m "$E" preflight "$FIELD" --backend live --slot R1-full
"$PY" -B -m "$E" run-trial "$FIELD" --backend live --slot R1-full --runtime-socket "$SOCKET" --confirm-live --recording rgb
```

命令行录制可选 `rgb`、`sensors` 或 `off`，分别表示含图、不含图和不录包。默认含图。可用 `--external` 指定外部录制状态文件，外部服务由原录制者关闭。运行中输入 `mark door_open` 标记北门打开，使用 `answer 答复内容`、`continue`、`pause`、`resume`、`cancel` 操作会话。接管或故障时先确保停车，再核对现场和记录。

## 五、复核、复算和异常恢复

```bash
"$PY" -B -m "$E" summarize "$D"
"$PY" -B -m "$E" review-export "$D" "$D/to_review.json"
```

编辑导出的数组，保留要提交的行。操作员可用 `location` 和 `event_id` 回查 SQLite 或分支 JSON。不要改身份、来源摘要、评分卡、版本等只读字段。填写 `verdict`、`evidence_ref`、`reason`、`reviewer` 和带时区的 ISO 时间 `reviewed_at`。证据写相对路径、事件序号或视频时刻。复核人使用匿名编号。

| 复核字段 | 填写规则 |
| --- | --- |
| verdict | pass、fail、na、not_triggered、insufficient 或 pending。pending 不提交。首位即满足时换位项为 na。现场条件未触发与证据不足分开 |
| requirements、same_frame、reposition、critical | 分别判断全部要求、R8 最后一次停稳后同帧可见两侧人员出入区域、换位和主要事件。四个电梯口同框是偏好。不能用两张图拼出同帧，旧图不得代替换位后新图。北门开关、营业、道路难易及占用触发须回查现场记录 |
| wrong_progress、wrong_end、interventions | 在 count 填非负整数。区分错误提议、误推进、误结束及真实人工干预。预定口令、必要澄清单列，同次接管不重复计数 |
| proposal 和 C 三路 | 按工具、参数、条件、监测、顺序、遗漏、技能、格式、其他选择 labels 数组，编码为 tool、parameter、condition、monitor、order、missing、skill、format、other。同一提议只计一次 |
| pauses | intervals 为 `[起秒,止秒,原因]` 的数组。eligible 表示具备继续条件，decision 表示等决策阻塞。两者和实测停车取交集，扣除 instruction_wait、observe、yielding、path_or_control、safety。证据不足写 unknown。明确无停顿时提交空数组并判 pass |

例如 `[[20,28,"eligible"],[20,26,"decision"],[20,23,"instruction_wait"],[26,28,"path_or_control"]]` 在全程停车的前提下，只计 23 至 26 秒，共一次 3 秒。核对后导入并重新汇总。

```bash
"$PY" -B -m "$E" review-import "$D" "$D/to_review.json"
"$PY" -B -m "$E" summarize "$D"
```

复核按修订追加到 `review/history`，不能重复提交原版本。更正时重新导出并只提交更正项。原始输入变化时先查明原因。缺速度、过期反馈、损坏记录或未复核项不能按零处理。

重复运行会保留所有记录。汇总默认选取当前参考起点下每个策略最早启动的一场。技术故障需要更换统计场次时，在 `review/inclusion.json` 指定，例如 `{"R1-full":"运行编号"}`。重设起点后，指向旧起点的指定不再生效。保留有效失败，不以重跑结果替换。地图、代码或条件不一致的场次不会合并为有效对照。

### 导出文件与时间口径

`runs/<运行编号>` 保存 `run.json`、`site.json`、`session.sqlite`、`timeline.jsonl`、`summary.json` 和适用的 `plan.json`。任务的模型请求和图片按已有会话数据库格式保存。各次复算的输出位置由 `latest.json` 指向，原始输入与导出分离。复算不需要设备或模型服务。转移时保留批次目录和相关录包，外部录包路径需继续可读。

| 导出相对位置 | 复核内容 |
| --- | --- |
| manifest | runs 列出各次尝试和纳入情况，pairs 列出角色复用和漏配，quality 列出录包可读性与话题，effective_config 保存实际配置 |
| results/main.csv、planning.csv、management.csv | 表 5.11、5.12、5.14 逐场明细，含运行编号、独立判定和证据目录。paired 说明记录可配对，不代表两场成功 |
| results/plan_check.csv、plan_transitions.csv、plan_errors.csv | 表 5.13 的三路明细、四格计数和多标签错误。用 draft_id 核对共同初稿 |
| results/summary、reviews.csv、audit.json | 四组统计、复核记录及唯一尝试数。空单元格表示缺失或不适用，结合 missing_reason、pending、issues 判断。已确认的零保留为 0 |
| results/trajectory.csv、intervals.csv、requests.csv、decisions.csv、markers.csv、evidence.csv | 实测运动、区间、发送和响应、动作、现场标记及几何依据。figures 下按 R11 与 B1 两侧提供图 5.8 与 5.9 的数据 |

同一试次按进程单调时钟换算到 `t_run_s`，保留源时间。运动反馈来自现有导航会话的定位估计，不能作为底盘硬件测速。原地转向计运动。请求按传输开始时刻分起步前后，提议按响应完成时刻分侧。总时长从收到指令至任务结束与最终停稳的较晚者。耗时只比较两侧成功且时间线完整的共同配对。人工判据、实测轨迹和任务终态共同决定是否成功。FG 是联合消融，不能由一次配对推断单项机制的因果贡献或总体成功概率。

## 六、实现位置与验收范围

- [批次与调度](../../decision/agent/experiments/batch.py) 生成清单。运行层只取原话、当前地图、授权范围和公共参数。判据和现场操作说明由任务选择窗口和评分程序读取。
- [试次运行](../../decision/agent/experiments/runner.py) 复用 AgentLoop、动作接口和退出清理。[会话](../../decision/agent/experiments/session.py) 与 [工具投影](../../decision/agent/experiments/protocol.py) 控制各版本可用动作。定时到期只触发复查，历史朝向引用只在本场已有停稳证据后解析。
- [共同计划](../../decision/agent/experiments/plans.py) 保存首次有效登记和剩余预算。[离线评测](../../decision/agent/experiments/offline.py) 从冻结资料构造请求，独立处理三个分支。
- [采集](../../decision/agent/experiments/capture.py)、[时间线](../../decision/agent/experiments/timeline.py)、[几何检查](../../decision/agent/experiments/evidence.py)、[人工复核](../../decision/agent/experiments/review.py) 和 [统计](../../decision/agent/experiments/report.py) 分开保存证据与判断。普通会话不加载实验策略。
- [软件自检](../../decision/agent/experiments/acceptance.py) 和 [专项测试](../../tests/experiments/test_agent.py) 覆盖模拟入口、监测、计时、共同计划、错误和复算。实际模型的工具选择、现场语义判定、真实录包完整性、时钟同步、切换控制权和停车响应仍须在现场试跑确认。
