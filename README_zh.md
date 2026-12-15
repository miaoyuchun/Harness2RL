# Harness2RL

**A Plug-and-Play Multi-Agent Harness Framework for RL**

[English](README.md) · [独立评估](docs/evaluation.md) · [架构](docs/architecture.md) · [RL 框架接入](docs/integrate_rl_framework.md) · [Slime 示例](examples/rl_frameworks/slime/README.md)

**先设计和评估多智能体协作，再将同一套 Harness 执行逻辑接入 RL 训练。**

Harness2RL 面向需要反复调整任务分解、Agent 调度和工具交互，并进一步训练这些 Agent 的场景。
你定义协作方式，Harness 负责执行；通过采样桥接与轨迹转换，把执行逻辑接入训练框架。

框架围绕三项能力构建：

- **自定义多智能体协作。** Harness 管理 Agent 派生、调度、结果回传与终止；每个 Agent
  维护独立的上下文和轨迹。
- **独立评估 Harness。** 通过 vLLM 服务或模型 API 运行单 Agent / 多 Agent 工作流，
  完成工具执行、任务评分和轨迹保存，无需接入 RL 框架。
- **从实际执行中构造训练轨迹。** Token 后端保留原始生成 IDs、采样 logprob、可训练位置、
  角色权重及独立样本边界。

安装包名为 `harness2rl`，Python 模块继续使用 `fleetor`。
Slime 是 `examples/rl_frameworks/slime/` 下的完整接入参考。核心接口不依赖特定训练框架；
其他框架可以根据[通用契约](docs/integrate_rl_framework.md)实现自己的适配层。

## 整体架构

```mermaid
flowchart LR
    subgraph H2RL["Harness2RL"]
        H["自定义 Harness 与 Agent<br/>派生 · 调度 · 回传 · 终止"]
        O["UnifiedOrchestrator<br/>模型与工具执行循环"]
        T["Token 级轨迹<br/>保留 Agent / segment 边界"]
        H <--> O
        H --> T
    end
    E["任务环境与工具"]
    A["框架侧适配器<br/>采样桥接 · 样本转换"]
    R["RL 框架<br/>PPO / GRPO · checkpoint · 权重同步"]
    O <--> E
    O <-->|"模型输入 / 生成输出"| A
    T --> A
    A <--> R
```

评估时可以使用模型 API 或 vLLM completions 服务；训练时注入连接到框架推理引擎的采样函数。
Harness 复用协作逻辑，RL 框架继续负责模型服务、batch、优化器、checkpoint 和权重同步。
接口与具体职责见[架构说明](docs/architecture.md)。

## 多智能体协作与轨迹

以主从协作为例：main 通过 `branch` 派生子任务；sub 在独立上下文中执行，再通过 `return`
把结果交回 main。工具执行位置、共享文件和资源隔离由环境控制；独立上下文不代表独立沙箱。

| Harness | 协作方式 |
|---|---|
| `SingleAgentHarness` | 单 Agent 执行，便于建立基线 |
| `BranchHarness` | main 分解任务，sub 执行并回传 |
| `ParallelHarness` | 多个 Agent 分别维护上下文 |
| `PassthroughHarness` | 对接外部环境驱动的 Agent loop |

通用 branch 模式支持多个活跃分支；实际串行或并发由调度模式与配置共同决定。
保留的 DeepResearch strict 模式使用串行队列。本版验证重点是 single/branch。

使用原生 token 采样接口时，每个 Agent 的训练序列按实际执行顺序构建：

```text
上下文：          prompt IDs | 原始生成 IDs | 工具 / 回传观测 IDs | 下一轮原始生成 IDs
assistant_mask：      0      |      1      |          0          |         1
```

模型输出直接追加原始 IDs，可以解码用于工具解析，但不把生成文本重新编码来构造训练样本。
观测先格式化和编码，再进入下一轮上下文。多条轨迹可以合并存储，`sample_index` 保留各
Agent/segment 的独立边界；训练适配器还需要保留注意力边界、episode 身份和角色权重。

这里保证的是 token 与上下文对齐，不代表不同训练、推理引擎的 logprob 数值完全相同。
当前/旧策略 logprob 如何计算、是否做重要性采样校正，仍由 RL 框架及其算法配置决定。
完整字段见[轨迹契约](docs/trajectory_contract.md)。

## 快速开始

需要 **Python 3.10+**。使用有仓库访问权限的账号或 SSH 密钥克隆，在独立 Python 环境中安装：

```bash
git clone git@github.com:miaoyuchun/Harness2RL.git
cd Harness2RL
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,deepresearch]'
python -m examples.harness.mock_branch.demo
python -m pytest -q -p no:cacheprovider
```

本地示例由 main 派生两个 sub，分别查到 7 和 35，提交 42，最终导出三条独立轨迹，reward 为 1。
不需要 GPU、模型下载、外部服务或 RL 框架。固定模型响应验证执行链路和数据约定，不衡量模型效果。
依赖可选 SWE 包、外部 Slime checkout 或本地 tokenizer 的测试，在缺少相应输入时会跳过。

核心依赖只有 `torch` 和 `pyyaml`，其他功能按需安装：

| Extra | 用途 |
|---|---|
| `api` | 使用模型 API 评估 |
| `deepresearch` | 搜索/浏览任务客户端和数据加载 |
| `tools` | 独立运行 coding 工具脚本 |
| `swe` / `docker` | SWE-bench 评分 / Docker 后端依赖 |
| `token` | 加载模型 tokenizer |
| `dev` | 测试和打包 |

内部沙箱 SDK 由具体部署提供，默认安装不依赖它们，核心启动时也不会强制导入这些 SDK。

## 任务、工具与沙箱

| 场景 | 已提供的实现 | 入口 |
|---|---|---|
| 本地协作演示 | 完整的固定响应 main/sub episode | [Mock branch 示例](examples/harness/mock_branch/demo.py) |
| DeepResearch | 搜索/浏览环境、任务解析、奖励和独立评估入口 | [DeepResearch 说明](docs/deepresearch.md) |
| SWE/coding | Bash、搜索、文件编辑、提示、环境适配、测试评分和评测 CLI | [SWE 说明](docs/swe.md) |
| 新沙箱接入 | Local/Docker/PaaS/OpenClaw 的生命周期与执行参考 | [沙箱接入说明](docs/sandbox_integration.md) |

完整工具实现已保留，包括 `execute_bash`、`file_editor` / `str_replace_editor`、
创建/替换/插入/撤销、搜索和提交。可在临时目录的合成文件上实际执行：

```bash
python -m pip install -e '.[tools]'
python -m examples.tasks.swe.tools_smoke
```

真实任务需要对应的模型服务、数据、搜索服务或沙箱镜像；PaaS/OpenClaw 还需要平台 SDK。
LocalSandbox 在宿主机直接执行，只用于可信任务和专门的临时工作目录。
代码已保留与真实部署已验证是不同状态，各任务说明中列出了边界。

## 独立评估 Harness

Fleetor 自身支持 **API 模式**（`chat_api`）和 **vLLM 模式**（`vllm_api`），
可以直接评估 single / branch 等 Harness。模型调用、Agent 调度、工具执行、任务评分和
轨迹保存构成完整评估流程，不需要启动 Slime。

| 任务 | API 配置 | vLLM 配置 | 执行入口 |
|---|---|---|---|
| DeepResearch | [API YAML](configs/deepresearch.example.yaml) | [vLLM YAML](configs/deepresearch.vllm.example.yaml) | `scripts/eval_deepresearch.py` |
| SWE/coding | [API YAML](configs/swe.example.yaml) | [vLLM YAML](configs/swe.vllm.example.yaml) | `scripts/eval_swe.py` |

配置好模型服务、搜索/Judge 服务和任务数据后，例如：

```bash
python -m pip install -e '.[api,token,deepresearch]'
python scripts/eval_deepresearch.py --config configs/deepresearch.vllm.example.yaml \
  --harness branch --max-tasks 1 --concurrency 1 --save-trajectories \
  --output outputs/deepresearch-vllm.json
```

`--harness single` 切换单 Agent。这里的 vLLM 模式连接已启动的模型服务，
Fleetor 不负责加载模型权重。完整的服务启动、tokenizer、模型名、并发、评分、轨迹保存
和评估续跑说明见[独立评估指南](docs/evaluation.md)。

## 接入 RL 框架

优先复用框架现有 rollout hook，按以下边界适配：

| 环节 | 框架或适配器需要完成的工作 |
|---|---|
| 模型采样 | 接收实际上下文 IDs，返回原始生成 IDs 和逐 token 采样 logprob |
| Episode 执行 | 创建任务状态、调用 Harness，处理失败/超时并释放环境 |
| 训练样本 | 拆分独立序列，保留 prompt、episode、Agent 身份 |
| Loss 与 batch | 保留浮点角色权重、序列边界和选定目标函数的归一化语义 |
| 奖励与统计 | 一个 episode 有多条 Agent 样本时，仍正确分组和统计 episode |
| 训练生命周期 | 沿用框架的更新、checkpoint 和推理权重同步 |

先读[通用 RL 框架接入说明](docs/integrate_rl_framework.md)，再看 [Slime 示例](examples/rl_frameworks/slime/README.md)。
示例包含采样桥接、轨迹到 `Sample` 的转换、任务工厂、训练/提交模板，以及针对固定 Slime
版本的五文件补丁。所有内容都在同一个项目中，安装一次 `harness2rl`，从源码目录加载示例即可。

`vllm_tensor` 是 token 后端的历史配置名称；Slime 示例通过 SGLang 生成。
训练必须注入原生 token 输入输出接口，不能仅改 backend 名称或对 API 返回文本重新编码。
`chat_api` 和 `vllm_api` 用于评估路径。

## 扩展 Harness 或环境

实现 [BaseHarness](src/fleetor/harness/common/base.py)，定义活跃 Agent、模型输入、输出路由、
调度和轨迹导出。实现 [BaseEnvAdapter](src/fleetor/env/base_adapter.py)，提供任务 reset、工具、
观测、最终奖励和 close。异步 runner 支持注入 `generate(request, agent_id)`，以及可选的
`env_step(tool_calls, agent_id)`。

接口说明见[扩展指南](docs/extending.md)。如果只是更换沙箱，参考[沙箱接入说明](docs/sandbox_integration.md)
实现仓库准备、命令执行、文件操作、测试评分和资源管理，无需因此修改 RL 算法。

## 验证与当前边界

最近记录的本地完整验证为 **162 项 CPU 测试通过，2 项依赖 tokenizer 的测试跳过**，使用了
公开 SWE 依赖和固定版本的已打补丁 Slime。未配置 Slime 时 **107 项通过、4 项跳过**；
安装后的 wheel 另通过了全部 18 项 SWE 检查。复现步骤和范围见 [VALIDATION.md](VALIDATION.md)。

当前 tensor formatter 使用 Qwen3 格式。Slime 示例覆盖完整 episode 的文本 rollout，采用
`top_p=1`、共享终局奖励和 episode 级归一化；不支持 partial rollout。
本发布版尚未完成真实 GPU 的采样 → 更新 → 权重同步、分布式 collective 和真实沙箱部署验证。
parallel/passthrough 及 context/memory 组合保留了代码，但不是已认证的训练配置；
其他 RL 框架也需要各自完成接入测试。

## 代码导航

示例按[协作模式、任务和 RL 框架接入](examples/README.md)分层，三者分别扩展。

```text
src/fleetor/             Agent、Harness、runner、后端和轨迹
  env/                   任务适配、coding 工具定义与执行脚本
  sandbox/               仓库准备、生命周期与测试评分
examples/
  harness/mock_branch/   不依赖 RL 框架的协作演示
  tasks/deepresearch/    DeepResearch 示例任务数据
  tasks/swe/             Coding 工具运行示例
  rl_frameworks/slime/   Slime 适配、固定版本、补丁和启动模板
scripts/                 DeepResearch 与 SWE 独立评测入口
configs/                 不含私有部署默认值的示例配置
docs/                    架构、接入契约、任务与扩展说明
tests/                   核心、环境与框架适配的 CPU 检查
```

## 许可证与参与开发

保留仓库已有的 [Apache-2.0 LICENSE](LICENSE)。第三方来源和归属说明见
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) 与 [PROVENANCE.json](PROVENANCE.json)。
SDK、基准数据、模型权重和沙箱镜像需单独获取，遵循各自条款。

新增 Harness、任务环境、框架适配或轨迹验证，请参考 [CONTRIBUTING.md](CONTRIBUTING.md)。
