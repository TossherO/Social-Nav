# 在 Ubuntu 20.04 上部署双卡 SGLang 推理服务

这份指南适合**首次搭建局部视觉模型服务**。如果服务已经安装，直接看[启动和连接方法](#6-启动与验证-dspark)。外层 Agent 和在线 T3 使用托管接口，不需要按这份指南部署。

目标服务器的 glibc 是 2.31，无法直接安装这里使用的 SGLang 发行包。因此在独立环境中编译，保留原系统的 glibc 和驱动。

| 阶段 | 使用的组件 | 进入下一步前确认 |
| --- | --- | --- |
| 准备服务器 | Linux x86_64，两张 GPU | 驱动兼容，显存和临时目录空间足够 |
| 建独立环境 | Python 3.12、CUDA 12.9 工具链、官方 cu129 PyTorch | 编译器和库路径指向服务环境 |
| 构建 | 指定提交的 SGLang 0.5.19 源码和配套补丁 | 本机 wheel 安装成功，`pip check` 通过 |
| 启动 | Qwen FP8 目标模型和 DSPARK 草稿模型 | 服务就绪，客户端能核对模型别名并完成多图请求 |

具体机器和已测范围查根目录 `ENVIRONMENT.local.md`。关键依赖由 [cu129 约束文件](../../decision/vlm/deployment/config/constraints-cu129.txt)维护。以下步骤在同一 Bash 环境依次执行，示例路径按本机替换。

## 1. 准备目录与部署材料

在目标服务器的 Bash 终端确认 Linux x86_64，核对 glibc、驱动、两张 GPU 的空闲资源及部署盘和临时目录的空间。

```bash
getconf GNU_LIBC_VERSION
nvidia-smi
df -h "$HOME" /tmp
```

新设备需按实际驱动核对 [CUDA 兼容规则](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html)。

缺少基础工具时才安装以下系统包。保留现有系统 CUDA 和驱动。

```bash
sudo apt-get update
sudo apt-get install -y --no-install-recommends \
  curl ca-certificates git build-essential libnuma1 libibverbs1 ffmpeg tmux
```

可直接使用服务器上的仓库，或把仓库的 `decision/vlm/deployment/` 整个目录复制到服务器。将 `SGLANG_MATERIALS` 指向该目录，`SGLANG_ROOT` 指向一个尚不存在的服务目录。

```bash
export SGLANG_MATERIALS=/path/to/Social-Nav/decision/vlm/deployment
export SGLANG_ROOT="$HOME/sglang-service"
mkdir "$SGLANG_ROOT"
mkdir -p "$SGLANG_ROOT/build" "$SGLANG_ROOT/config" \
  "$SGLANG_ROOT/models" "$SGLANG_ROOT/logs" "$SGLANG_ROOT/cache"
cp "$SGLANG_MATERIALS/start_server.sh" "$SGLANG_MATERIALS/runtime_env.sh" "$SGLANG_ROOT/"
cp "$SGLANG_MATERIALS/build/build_sglang.sh" \
  "$SGLANG_MATERIALS/build/source-cu129.patch" "$SGLANG_ROOT/build/"
cp "$SGLANG_MATERIALS/config/constraints-cu129.txt" "$SGLANG_ROOT/config/"
```

## 2. 新建独立 Conda 环境

已有 Miniconda 时设置好 `SGLANG_CONDA_ROOT` 后跳过下载和安装命令。缺少 Conda 时，将管理器装到服务目录之外。

```bash
export SGLANG_CONDA_ROOT="$HOME/miniconda3"
# 已有管理器时跳过下方全部下载、安装和清理命令。
curl -fL https://mirrors.tuna.tsinghua.edu.cn/anaconda/miniconda/Miniconda3-latest-Linux-x86_64.sh \
  -o /tmp/Miniconda3-sglang.sh
bash /tmp/Miniconda3-sglang.sh -b -p "$SGLANG_CONDA_ROOT"
rm /tmp/Miniconda3-sglang.sh
```

创建服务专用环境并装入 CUDA 工具链。

```bash
source "$SGLANG_CONDA_ROOT/etc/profile.d/conda.sh"
export SGLANG_CONDA_ENV="$SGLANG_CONDA_ROOT/envs/sglang-cu129"
conda create -y -p "$SGLANG_CONDA_ENV" --override-channels \
  -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge \
  python=3.12 pip gcc_linux-64=13 gxx_linux-64=13 sysroot_linux-64=2.28 \
  'cmake>=3.26' ninja pkg-config 'libprotobuf>=5,<7'
conda activate "$SGLANG_CONDA_ENV"
conda install -y --override-channels \
  -c nvidia/label/cuda-12.9.2 \
  -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge \
  cuda-toolkit=12.9.2
source "$SGLANG_ROOT/runtime_env.sh"

export PIP_CONFIG_FILE=/dev/null
export PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
unset PIP_EXTRA_INDEX_URL
python -m pip install --upgrade pip setuptools wheel packaging build \
  'setuptools-rust>=1.11' 'setuptools-scm>=8'
```

`runtime_env.sh` 设置编译器、ptxas、运行库和缓存，Conda sysroot 只用于编译。自定义环境路径时，每次构建或启动前设置 `SGLANG_CONDA_ROOT` 和 `SGLANG_CONDA_ENV`。

## 3. 安装 cu129 依赖

下面所有运行依赖使用同一约束文件。PyTorch 从官方 cu129 源安装，普通 Python 包优先清华镜像，专属 CUDA wheel 使用发行方源。

```bash
export SGLANG_CONSTRAINTS="$SGLANG_ROOT/config/constraints-cu129.txt"
python -m pip install --only-binary=:all: \
  --index-url https://download.pytorch.org/whl/cu129 \
  -c "$SGLANG_CONSTRAINTS" \
  'torch==2.13.0+cu129' 'torchvision==0.28.0+cu129' 'torchaudio==2.11.0+cu129'

python -m pip install --only-binary=:all: \
  --index-url https://pypi.nvidia.com \
  --extra-index-url https://pypi.tuna.tsinghua.edu.cn/simple \
  -c "$SGLANG_CONSTRAINTS" 'cuda-tile==1.6.0rc5'

python -m pip install --only-binary=:all: \
  --extra-index-url https://docs.sglang.ai/whl/cu129/ \
  -c "$SGLANG_CONSTRAINTS" \
  'https://github.com/sgl-project/whl/releases/download/v0.4.6.post1/sglang_kernel-0.4.6.post1+cu129-cp310-abi3-manylinux2014_x86_64.whl' \
  'https://github.com/sgl-project/whl/releases/download/v0.1.7/sgl_deep_gemm-0.1.7+cu129-py3-none-manylinux2014_x86_64.whl' \
  'sgl-deep-ep==0.1.2+cu129'
```

内核的 `cp310-abi3` wheel 兼容 Python 3.12，启动脚本选择实际使用的计算后端。

## 4. 固定源码、适配依赖并构建

[官方 Python 3.12 Linux wheel](https://pypi.org/project/sglang/0.5.19/#files) 要求 glibc 至少为 2.34。以下先核对源码提交，再应用配套补丁。提交检查失败时先核实来源，后续编译依赖这份源码中的 Rust workspace 和 Cargo 锁文件。

```bash
export SGLANG_SRC="$SGLANG_ROOT/build/sglang"
git clone --depth 1 --branch v0.5.19 \
  https://github.com/sgl-project/sglang.git "$SGLANG_SRC"
test "$(git -C "$SGLANG_SRC" rev-parse HEAD)" = 0bcd822377da7b5718e674eaf9c870d349424dd1
git -C "$SGLANG_SRC" apply "$SGLANG_ROOT/build/source-cu129.patch"
```

补丁与约束文件共同固定 CUDA 12 路线，调整 cuda-python、FlashInfer、Humming 和 CUTLASS 的依赖选择。只在服务的源码副本应用一次，再用独立 Rust 工具链构建。

```bash
export CARGO_HOME="$SGLANG_ROOT/build/cargo"
export RUSTUP_HOME="$SGLANG_ROOT/build/rustup"
export RUSTUP_DIST_SERVER=https://rsproxy.cn
export RUSTUP_UPDATE_ROOT=https://rsproxy.cn/rustup
curl -fL https://sh.rustup.rs -o /tmp/rustup-sglang.sh
sh /tmp/rustup-sglang.sh -y --no-modify-path \
  --profile minimal --default-toolchain 1.92.0
rm /tmp/rustup-sglang.sh
cat > "$CARGO_HOME/config.toml" <<'TOML'
[source.crates-io]
replace-with = "rsproxy-sparse"
[source.rsproxy-sparse]
registry = "sparse+https://rsproxy.cn/index/"
TOML

bash "$SGLANG_ROOT/build/build_sglang.sh"
python -m pip install --only-binary=:all: \
  --extra-index-url https://docs.sglang.ai/whl/cu129/ \
  --extra-index-url https://pypi.nvidia.com \
  -c "$SGLANG_CONSTRAINTS" \
  "$SGLANG_ROOT/build/wheelhouse/sglang-0.5.19-cp312-cp312-linux_x86_64.whl"
python -m pip check
```

构建脚本使用环境内的 cu129 Torch、Conda 编译器和 protoc，关闭 Python 构建隔离并构建全部四个 Rust 扩展。wheel 写入 `build/wheelhouse/`，日志在 `logs/build.log`。后续 pip 命令负责安装和检查依赖。

## 5. 准备固定目标与草稿模型

已有可信模型时，用 `SGLANG_MODEL_DIR` 指向目标模型，用 `SGLANG_DRAFT_MODEL_DIR` 指向草稿模型。下面的下载步骤只用于缺少模型的新机器。它通过 hf-mirror 下载指定提交中的公开资产，不下载或执行模型仓库的 Python 代码。

```bash
export HF_ENDPOINT=https://hf-mirror.com
python - <<'PY'
import json
import os
from pathlib import Path
from huggingface_hub import snapshot_download

root = Path(os.environ['SGLANG_ROOT']) / 'models'
models = [
    ('Qwen/Qwen3.8-27B-FP8', '017b9c7af6b5689d5dd426a76e0bc077eb5ca20a',
     'Qwen3.8-27B-FP8', ['*.json', '*.safetensors', '*.jinja', 'README.md', 'LICENSE*', '*.txt']),
    ('RadixArk/Qwen3.8-27B-DSpark', 'b9a5dbdf03bc999c6c73c426b19c2d9041cea393',
     'Qwen3.8-27B-DSpark', ['config.json', 'model.safetensors', 'README.md']),
]
for repo, revision, name, files in models:
    target = root / name
    if target.exists():
        raise FileExistsError(f'复用已有资产或检查未完成下载：{target}')
    snapshot_download(repo_id=repo, revision=revision, local_dir=target, allow_patterns=files)
    (target / 'SOURCE.json').write_text(json.dumps({
        'repo_id': repo, 'revision': revision, 'transport': os.environ['HF_ENDPOINT']
    }, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
PY
```

目标模型保留 FP8 权重、Tokenizer、聊天模板及视觉处理器，草稿使用原 BF16 权重和配置。迁移时保留模型来源及已有摘要。[DSPARK 草稿模型](https://huggingface.co/RadixArk/Qwen3.8-27B-DSpark)

## 6. 启动与验证 DSPARK

先确认所选两张 GPU 空闲，再按机器实际情况设置 `SGLANG_GPUS`。默认 GPU 选择和完整服务参数都由启动脚本维护。模型路径与默认位置不同时，再设置前述两个模型变量。

进入服务目录，在 tmux 会话内启动并保存日志。

```bash
cd "$SGLANG_ROOT"
tmux new -s sglang-service
# 以下在tmux会话内执行。
set -o pipefail
bash start_server.sh 2>&1 | tee logs/server.log
```

启动脚本默认用双卡运行 DSPARK，采用静态验证。服务监听回环地址，客户端通过隧道连接并核对模型别名和 Schema。

排查计算或显存问题时，先核对目标模型使用的 Triton 注意力和 FP8 GEMM、视觉部分的 SDPA，以及草稿模型单独使用的 FlashInfer。脚本保留 float32 GDN 状态和解码 CUDA 图，关闭预填充图捕获。

服务就绪后，选少量冻结任务输入验证多图及完整 Schema 响应，分开记录初始化和正式请求。既有部署完成过本机、SSH 连接及短时 0.5 Hz 视觉调用，满上下文和更高并发仍待测试。

日志显示就绪后可脱离 tmux 会话，停止时回到该会话按 Ctrl+C。[启动参数](../../decision/vlm/deployment/start_server.sh)

在开发机另开一个终端，保持以下 SSH 隧道运行。

```bash
ssh -N -L 30000:127.0.0.1:30000 USER@SERVER
```

### 仓库远程客户端

首次使用时复制示例配置，已有的文件会保留。运行最后一条查询命令前，先填好隧道地址和服务实际使用的模型别名。

```bash
cp -n decision/vlm/configs/vlm_server.example.json configs/vlm_server.local.json
chmod 600 configs/vlm_server.local.json
python -B -m decision.vlm.server --server-info
```

只读查询检查模型列表和 DSPARK 运行信息。查询所用实例时，配置须与 `project.json` 的 `deployment.host`、`deployment.port` 和 `model.served_name` 一致。本地隧道可用空 API Key，客户端需要 httpx 和 jsonschema。[查询入口](../../decision/vlm/server.py)

## 7. 维护与排错

| 现象 | 先检查什么 |
|---|---|
| glibc、wheel 或 CUDA 版本不符 | 确认使用本机构建的 SGLang wheel，检查固定源码补丁、cu129 约束及实际解析的依赖。 |
| Rust、C++ 或 protoc 构建失败 | 从日志首个错误检查固定源码和环境内工具链，必要时降低 `CARGO_BUILD_JOBS` 并复用缓存。 |
| JIT 找不到 `-lcuda` | 检查真实驱动库及启动脚本的编译链接路径。 |
| 显存不足或图捕获失败 | 核对两卡空闲情况、DSPARK 启动参数和预填充图捕获设置。 |
| JSON 或视觉推理失败 | 保留原始错误和响应，区分输入、Schema、算子和显存问题，不修复模型回答或自动重试。 |
| 端口连接被拒绝 | 检查服务是否就绪，以及 SSH 隧道是否建立。服务已停止时按需手动启动。 |

本机记录保存环境、源码与模型来源及已做验证。完整依赖可从现有 Conda 和 pip 元数据查询。
