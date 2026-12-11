# 技术实现：VLM 局部决策

局部 VLM 根据当前和过去的同源观察完成三类决策。连续 T2 和在线 T3 已有专用后台工作器。T1 提供群组识别接口和离线入口，连续调度待接入。

| 任务 | 技术说明 |
|---|---|
| T1 群组识别 | 用三帧观察识别行人群组，输出关系和成员。[输入、判据与本地备用推理](技术实现-T1群组识别.md) |
| T2 行人跟随 | 从 Agent 选人开始，用 VLM 或本地 OSNet 持续核对身份并更新导航目标。[跟随、丢失与恢复](技术实现-T2行人跟随.md) |
| T3 桌边停靠 | 根据停稳时的 RGB、局部俯视图和历史观测直接提出观测位姿或停靠位姿。[选点与到达](技术实现-T3桌边停靠.md) |

局部决策配置登记各任务的提示词和 DSPARK 服务设置。在线 T3 的模型和请求参数见桌边停靠专题。外层 Agent 独立选择模型组织长程任务。[局部决策配置](../../decision/vlm/configs/project.json) · [T3 模型请求](技术实现-T3桌边停靠.md#关键帧与模型请求) · [Agent 长程导航](技术实现-Agent长程导航.md)

## 后端选择

T1 默认使用远程 SGLang＋DSPARK。远程服务不可用或 GPU 被占用时，T1 可用 [Transformers＋XGrammar](技术实现-T1群组识别.md#本地备用推理) 并记录切换原因。T2 可选 DSPARK、[托管 API 或本地 ReID](技术实现-T2行人跟随.md#观察与后端)。在线 T3 使用托管 Responses API 的 `gpt-6.1-terra`。单次响应出错时按所选后端报错。代码检查与输入准备可离线进行。

## 远程服务启停与访问（默认）

已有部署通过 SSH 进入服务目录启动。首次在目标系统安装按[SGLang 服务部署方案](SGLang服务部署方案.md)进行。本机资源和服务状态见仓库根目录的 `ENVIRONMENT.local.md`。

```bash
ssh USER@SERVER
cd /path/to/sglang-service
tmux new -s sglang-service
bash start_server.sh > logs/server.log 2>&1
```

日志显示就绪后可脱离 tmux 会话，停止时回到该会话按 Ctrl+C。[启动参数](../../decision/vlm/deployment/start_server.sh)

再在开发机建立 SSH 隧道：

```bash
ssh -N -L 30000:127.0.0.1:30000 USER@SERVER
```

## 仓库远程客户端

先创建私有配置，再填写隧道地址和准确的模型别名。下面的复制命令不会覆盖已有配置：

```bash
cp -n decision/vlm/configs/vlm_server.example.json configs/vlm_server.local.json
chmod 600 configs/vlm_server.local.json
python -B -m decision.vlm.server --server-info
```

只读查询检查模型列表和 DSPARK 运行信息。查询所用实例时，配置须与 `project.json` 的 `deployment.host`、`deployment.port` 和 `model.served_name` 一致。本地隧道可用空 API Key，客户端需要 httpx 和 jsonschema。[查询入口](../../decision/vlm/server.py)

通用客户端保留原始响应，检查 JSON 重复字段、结束原因、推理内容和本轮身份映射。流中断时保留已到达的正文。T1 冻结请求可由 `make_body` 生成。[请求构造与响应检查](../../decision/vlm/vlm_api_common.py)

### T1 与 T3 的内存调用接口

T1 在 `DecisionBuffer.consume()` 租约内用 `observations.render_window()` 生成三帧记录及 PNG 字节，再调用 `GroupsDecision.social(scene, window, images, now=...)`。`infer()` 发出请求，`accept()` 检查响应、观察身份与源时间，返回人群关系；失败可用 `discard()` 释放请求。[共用客户端](../../decision/vlm/online.py)

T3 用 `prepare_direct()` 固定原始观测和俯视图到局部坐标的变换，`request_direct()` 请求一次观测或停靠位姿。工作器用最新场景复核提议，停稳后再取新图。[在线选点](技术实现-T3桌边停靠.md#在线选点与接近)

## 托管API对照（显式选用）

托管对照入口用于复现 T1 群组识别和早期 T3 候选位姿实验。计划登记冻结的三幅图、提示词和摘要，参考答案另存。执行前确认托管服务可接收这些图像。当前 T3 直接选点使用单独的 `direct` 命令。[冻结输入对照入口](../../decision/vlm/hosted_evaluation.py) · [当前 T3 离线复看](技术实现-T3桌边停靠.md#离线复看)

```bash
# 只检查计划，不读取API凭证或联网
python -B -m decision.vlm.hosted_evaluation --plan /path/to/plan.json
# 使用新的结果目录，明确执行计划中的请求
python -B -m decision.vlm.hosted_evaluation --plan /path/to/plan.json \
  --output /path/to/new_comparison --run
```

服务拒绝 `uniqueItems` 时可显式设置 `schema_mode: portable`，本地仍按完整 Schema 校验成员和去重。请求失败或响应非法时停止并保留原文。记录首输出和完整返回时间，连接及上传包含在请求耗时内，图像准备另计。

## 直接运行时的三帧输入与响应接纳

显式记录任务窗口时，后台读取只读扫描、RGB、内参和人物轨迹，运行 YOLO 并关联二维框与三维人物。此可选支路失败时，感知导航主链继续。内参须匹配分辨率和坐标系，源时间不晚于 RGB。采集端选择扫描结束前最近的 RGB，允许同刻，最多回看 100 毫秒。冻结窗口按各自源时间复查 0 至 150 毫秒的图像年龄。

窗口使用当前、前 0.5 秒和前 1 秒的观察。人物来自全方向三维跟踪中已确认且当帧有实测的目标，RGB 只绘制可靠关联的人框。缺图不补造，定位或跟踪重置时清空历史。派生目录 `decision_inputs/<观察时间_标识>/` 保存三幅 PNG、`input.json`、图像模型和标定来源及对应关系，不带人工答案。准备工作只运行视觉检测和输入渲染，不请求 VLM，计数分别见 `image_detector_calls` 和 `model_requests`。[运行入口](../系统运行手册.md#日常运行与回看) · [三帧渲染](../../decision/vlm/observations.py)

调用者将原 `SceneInputs` 和冻结窗口传给 `DecisionRequest.begin`，按返回 Schema 发送请求。收到响应后，用最新场景和相同源时钟调用 `accept`。人物 PID 由原窗口解释，不能用新窗口编号重新解释。原始响应包括非法和迟到结果均保留在 `last_response`，持久化由调用者处理。该接口只管理请求及是否可应用，导航 `TaskPolicy` 另行检查结果。[请求状态](../../decision/vlm/navigation.py)

## 决策任务标注

`decision.vlm.annotation` 读取已有感知结果和原 bag，分别标注 T1 人物关系与 T2 目标身份；服务和数据与行人中心标注器独立。Linux 工程保存源时间、模型和标定身份，原 bag、感知结果及人工标签不被覆盖。未审核草稿、漏检和未知身份不能当作金标准，也不能用未来信息或人工身份修改模型输入。

在 Linux 选择尚不存在的工程目录：

```bash
python -B -m decision.vlm.annotation prepare \
  --results /path/to/perception_run --root-group recording_id \
  --output data/annotations/vlm_decision/new_project
python -B -m decision.vlm.annotation open --project data/annotations/vlm_decision/new_project
```

工程只保存来源和时间索引，访问图像或点云仍需要原 bag；已有二维关联沿用原记录，不默认重跑模型。旧数据缺关联时需要显式指定 `--with-rgb-associations`。跨机器迁移先核对原来源、校准和时间，不改写冻结摘要。

### RGB框来源

二维框与三维轨迹的对应结果称为 RGB 关联。已有工程可以独立准备或恢复该阶段，不必重新定位和三维推理：

```bash
python -B -m decision.vlm.annotation prepare-rgb --project data/annotations/vlm_decision/new_project
```

程序优先复用完整兼容缓存，有保存的二维记录时只做 CPU 导入；旧来源没有缓存或记录时才运行 YOLO。明确重算时使用 `--recompute --output` 指定新目录。打开、服务和导出均读取工程登记来源；来源缺失、未完成或不匹配会报错，不静默切换。无关联来源的旧工程仍使用其原投影模式。

只有可靠匹配到已有三维轨迹的二维框进入模型图。切换来源后重启窗口或服务；新框改变模型输入，已有标签须重新审核，过期输入不能正式导出。原始观察和人工标签不因此改写。

Linux 可为 Windows 客户端提供服务；只读是默认行为，`--write` 表示允许编辑，应绑定可信网络：

```bash
python -B -m decision.vlm.annotation serve \
  --project data/annotations/vlm_decision/new_project \
  --project-id wheelchair-vlm --host LINUX_TAILSCALE_IP --port 8766 --write
python -B -m decision.vlm.annotation package-client \
  --output outputs/decision/annotation_client/client.zip
```

Windows 解压便携包，在已有 Python 3.11 环境安装 `decision/vlm/annotation/requirements-client.txt`，然后连接：

```powershell
python -B -m decision.vlm.annotation open --server http://LINUX_TAILSCALE_IP:8766 --project-id wheelchair-vlm
```

T1 按观察分别记录同行、交谈、拍照、其他活动与未知归属，不自动把未处理人物当作独行。T2 记录初始可见描述、实际人物与轨迹片段、可见性和覆盖；三维跟踪 ID 可能改变，人工身份不回填模型输入。未同步的客户端草稿不是服务器已保存结果。

审核后在 Linux 导出到新目录；只有明确要求 `--include-inputs` 才复制不含标签答案的输入：

```bash
python -B -m decision.vlm.annotation export \
  --project data/annotations/vlm_decision/new_project --output outputs/decision/annotations/new_export
```
