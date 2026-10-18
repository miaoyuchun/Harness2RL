# Harness2RL

**A Plug-and-Play Multi-Agent Harness Framework for RL**

**支持自定义复杂 Harness，并通过统一接口将评估侧执行逻辑接入 RL 训练框架。**

Harness2RL 面向需要反复设计、调试多智能体协作流程，并进一步训练这些 Agent 的场景。你可以先在评估侧调整任务分解、Agent 调度和工具交互，再复用同一套 Harness 执行逻辑，通过训练侧适配器完成 rollout 和训练样本转换。

框架围绕两项能力构建：

- **自定义多智能体协作。** Harness 管理 Agent 的派生、调度、结果回传与终止，每个 Agent 维护自己的上下文、状态和轨迹。
- **将执行轨迹组装为训练样本。** 在 token 级记录各 Agent 的输入与输出，保留原始生成 IDs，组装带有 loss mask、采样 logprob 和奖励信息的训练轨迹。

> 对外项目名为 **Harness2RL**；当前源码目录、Python 包名和部分接口名称仍使用 `fleetor`。本文示例按当前代码编写。

## 架构

```mermaid
flowchart LR
    subgraph H["Harness2RL"]
        direction TB
        C["自定义 Multi-Agent Harness<br/>派生 · 调度 · 回传 · 终止"]
        O["统一执行循环<br/>UnifiedOrchestrator"]
        T["Token ID 级轨迹拼接<br/>按 Agent 保留上下文与样本边界"]
        C <--> O
        C --> T
    end

    E["任务环境与工具"]
    A["RL 适配器<br/>采样调用 · 样本转换"]
    R["RL 训练框架<br/>策略更新 · 权重同步"]

    O <--> E
    O <-->|"模型输入 / 生成输出"| A
    T -->|"训练轨迹"| A
    A <--> R
```

Harness 定义协作行为，执行循环驱动模型和环境交互，训练适配器负责对接采样引擎与训练数据格式。PPO / GRPO 等优化算法、模型更新和权重同步由接入的 RL 框架负责。

## 核心设计

### 自定义多智能体协作

以主从协作为例，主 Agent 通过 `branch` 派生子任务，子 Agent 在独立上下文中执行，并通过 `return` 将结果交回主 Agent。

```text
主 Agent：任务分解与结果汇总
    │
    ├── branch → 子 Agent 1 → 工具交互 → return ──┐
    ├── branch → 子 Agent 2 → 工具交互 → return ──┤
    └── branch → 子 Agent N → 工具交互 → return ──┘
                                                │
主 Agent：接收结果，继续执行或完成任务 ←───────────┘
```

每个 Agent 维护独立上下文；工具执行位置、共享文件和资源隔离由环境适配器决定。

当前提供以下实现：

| Harness | 协作方式 |
| --- | --- |
| `SingleAgentHarness` | 单 Agent 执行，便于建立基线 |
| `BranchHarness` | 主 Agent 分解任务，子 Agent 执行并回传 |
| `ParallelHarness` | 多个 Agent 分别维护上下文，参与任务执行 |
| `PassthroughHarness` | 对接由外部环境驱动的 Agent loop |

可以通过配置调整现有协作方式，也可以实现 [BaseHarness](src/fleetor/harness/common/base.py) 定义新的执行逻辑。主从协作的串行或并发行为由 Harness 模式和调度配置共同决定。

### Token ID 级轨迹拼接

在接入原生 token 采样接口的训练路径中，每个 Agent 单独维护自己的 token 序列：

```text
任务 prompt IDs
    + 原始生成 IDs
    + 工具 / 回传观测经 tokenizer 编码后的 IDs
    + 下一轮原始生成 IDs
    → 该 Agent 的训练样本

loss mask：
    prompt       生成       观测       生成
       0           1          0          1
```

- **模型输出直接追加原始 IDs。** 可以解码文本用于工具解析，但训练轨迹中的生成 IDs 不经过文本重编码。
- **观测先格式化、编码，再追加。** 工具结果和其他 Agent 的回传进入当前 Agent 的上下文，其 token 不直接参与策略 loss。
- **后续采样与训练轨迹使用同一份 token 记录。** 训练样本保留该 Agent 执行时的上下文和生成顺序。
- **样本边界显式保留。** 多 Agent 轨迹可合并存储，通过 `sample_index` 区分独立样本；训练适配器需要保留这些边界，避免不同 Agent 的上下文互相串接。

这里的“训推一致”指 **token 序列与上下文对齐**。它不意味着训练端无需重新计算 logprob，也不保证不同推理、训练引擎的 logprob 数值完全相同。

### 评估与训练复用执行逻辑

[UnifiedOrchestrator](src/fleetor/harness/unified_orchestrator.py) 的异步执行路径允许注入模型采样和环境执行函数：

| 接口 | 职责 |
| --- | --- |
| `generate(llm_input, agent_id)` | 将当前 Agent 的请求交给模型，返回生成结果 |
| `env_step(tool_calls, agent_id)` | 执行工具调用，返回 `EnvResult` 列表 |

评估时可使用默认 API 调用；训练时由适配器将这些调用连接到训练框架的 rollout 引擎和环境管理器。Agent 协作逻辑留在 Harness 中复用。

新 RL 框架仍需要实现采样桥接和样本格式转换；已完成适配的路径可以复用这些接口接入。

## 安装

需要 **Python 3.12 或更新版本**。在仓库根目录执行：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

当前 [pyproject.toml](pyproject.toml) 的依赖包含 `mt-env-sidecar-sdk`，完整安装需要可访问该 SDK 的软件源。使用具体任务环境时，还需准备对应的沙箱、数据集或搜索服务。

## 快速开始

### 创建一个主从协作 Harness

以下示例只初始化 Harness 并查看首次模型输入，不调用模型或沙箱：

```python
from fleetor.harness.branch.branch_config import BranchHarnessConfig
from fleetor.harness.branch.branch_harness import BranchHarness

harness = BranchHarness(
    BranchHarnessConfig(
        ares_0330_strict=False,
        workflow="code_branch",
        backend_type="chat_api",
        max_subagent=4,
        max_main_turn=5,
        branch_max_turn=20,
    )
)

harness.reset(
    prompt={
        "system_prompt": "你负责拆分任务、协调子 Agent，并汇总结果。",
        "observation": "分析一个代码问题，分别检查实现和测试。",
    },
    tokenizer=None,
    tools_info=[],  # 实际任务在这里提供环境工具；branch 工具由 Harness 补充。
)

print(harness.get_active_agents())  # ['main']
request = harness.get_llm_input(agent_id="main")
print(request["messages"])
```

`ares_0330_strict=False` 选择通用分支模式；当前默认值为 `True`，用于兼容已有 ARES 执行约定。

### 在任务环境中执行

完整运行需要一个 [BaseEnvAdapter](src/fleetor/env/base_adapter.py) 实例，以及支持工具调用的模型 API。下面的函数展示如何组合它们：

```python
from fleetor.env.base_adapter import BaseEnvAdapter
from fleetor.harness.branch.branch_config import BranchHarnessConfig
from fleetor.harness.branch.branch_harness import BranchHarness
from fleetor.harness.unified_orchestrator import (
    OrchestratorConfig,
    UnifiedOrchestrator,
)


def evaluate(env: BaseEnvAdapter, *, model, api_base, api_key, instance_id=None):
    harness = BranchHarness(
        BranchHarnessConfig(
            ares_0330_strict=False,
            workflow="code_branch",
            backend_type="chat_api",
            model=model,
            base_url=api_base,
            max_subagent=4,
        )
    )
    runner = UnifiedOrchestrator(
        harness=harness,
        env=env,
        config=OrchestratorConfig(
            model=model,
            api_base=api_base,
            api_key=api_key,
            enable_parallel=True,
            max_steps=100,
        ),
    )
    try:
        return runner.run_episode(instance_id=instance_id)
    finally:
        env.close()
```

环境的 `reset()` 提供初始任务、提示词和工具定义，`step()` 执行工具并返回观测。可以复用仓库中的环境适配器，也可以实现自己的环境。

已有任务入口：

| 任务 | 入口 | 运行前需要准备 |
| --- | --- | --- |
| SWE-bench / R2E-Gym 相关代码任务 | [scripts/eval_swe.py](scripts/eval_swe.py) | 任务数据、模型 API、对应沙箱服务 |
| Deep Research | [scripts/eval_deepresearch.py](scripts/eval_deepresearch.py) | 任务数据、搜索服务、模型及评判接口 |
| Terminal Bench 相关终端任务 | [scripts/eval_tb.py](scripts/eval_tb.py) | 任务包、运行镜像、模型 API、沙箱服务 |

入口参数可通过 `--help` 查看。YAML 配置字段见 [config.py](src/fleetor/config.py)，运行时请使用与你的模型、数据和环境匹配的配置。

## 接入 RL 训练

训练接入包含三个步骤：

1. **连接采样引擎。** 将 Harness 的输入 IDs 交给训练侧采样服务，取回原始生成 IDs 和对应的逐 token logprob。
2. **运行同一套 Harness。** 使用 token 后端记录执行轨迹，并由执行循环处理工具交互、分支调度和任务结束。
3. **转换训练样本。** 按 `sample_index` 拆分轨迹，将 tokens、loss mask、奖励和采样 logprob 映射到目标训练框架的数据结构。

`vllm_tensor` 是当前 token 后端的配置名称，表示 token 状态和轨迹接口，并不要求采样服务只能使用 vLLM；已有 slime 适配通过 SGLang 提供原始 IDs。

**原始 token 对齐依赖实际的采样接口。** 仅将 `backend_type` 改为 `vllm_tensor` 并不足够：执行器中的文本 completions 兼容路径会对返回文本重新编码。训练应通过注入的采样函数或训练框架适配器使用原生 token 输入输出。

### 轨迹字段

以下为 token 后端及轨迹组装层的主要字段：

| 字段 | 含义 |
| --- | --- |
| `input_ids` | prompt、模型生成和观测组成的 token 序列 |
| `attention_mask` | 有效 token 标记 |
| `assistant_mask` | 模型生成位置为 1，prompt 和观测位置为 0 |
| `logprobs` | 采样端返回的生成 token logprob；非生成位置使用占位值 |
| `sample_index` | 独立样本的分组标记 |
| `env_scores` | 轨迹组装层按约定写入的奖励 |
| `loss_weight` | 轨迹中记录的 loss 权重，是否生效取决于训练端支持 |
| `agent_metadata_by_sample_index` | 样本与 Agent 名称、角色的对应关系 |

消息后端 `chat_api` 和 `vllm_api` 主要输出评估日志，不能据此恢复采样时的原始生成 IDs 或真实采样 logprob。

采样 logprob 可以用于训练端的差异诊断和重要性采样校正。当前策略 logprob 仍由训练前向计算；旧策略 logprob 是否重计算或使用采样值，由 RL 框架及其配置决定。

### 当前适配范围

| 训练框架 | 当前状态 |
| --- | --- |
| ARES | 本仓库提供 [FleetorAgent 适配层](src/fleetor/training/ares_adapter.py)，完整运行仍需 ARES 侧调度与环境集成 |
| slime | 配套训练侧仓库已有 `examples/fleetor_rl/`，包含生成入口、SGLang 采样桥接和轨迹到 `Sample` 的转换；当前仓库不内置该目录 |
| verl 及其他框架 | 可按上述接口适配；当前仓库未提供现成适配器 |

## 扩展自己的 Harness 与环境

实现 [BaseHarness](src/fleetor/harness/common/base.py) 时，重点定义以下行为：

| 方法 | 职责 |
| --- | --- |
| `reset()` | 初始化任务、工具和 Agent 状态 |
| `get_active_agents()` | 返回当前需要模型推理的 Agent |
| `get_llm_input()` | 构造指定 Agent 的模型输入 |
| `add_llm_output()` | 处理模型输出，执行内部调度或返回工具请求 |
| `add_env_output()` | 将工具观测反馈给对应 Agent |
| `is_finished()` / `schedule_status` | 报告结束状态和调度状态 |
| `get_trajectory()` | 导出执行轨迹 |

环境侧实现 `BaseEnvAdapter` 的 `reset()`、`step()`、`get_tools_info()` 和 `close()`；有任务评分时可覆盖 `get_reward()`。

扩展细节见 [添加新环境与 Harness](docs/extending_fleetor.md)。实现 token 后端时，需要同时检查提示词模板、工具消息格式、生成前缀和样本边界，确保训练看到的上下文与采样一致。

## 验证

核心 Harness 测试使用模拟模型响应，可先运行不依赖 tokenizer 的用例：

```bash
python -m pytest tests/test_harness_ci.py -k "not alignment" -q
```

上下文对齐测试需要本地 tokenizer：

```bash
python -m pytest tests/test_harness_ci.py \
    -k "alignment" --model /path/to/local/tokenizer -q
```

更多测试说明见 [Harness CI 指南](docs/ci_test_guide.md)。这些检查覆盖工具调用关联、分支回传、错误反馈和部分上下文对齐场景；具体模型与训练后端的端到端行为仍需在目标配置上验证。

## 代码导航

```text
src/fleetor/
├── harness/
│   ├── common/                 # Harness 接口、Agent 状态与模型后端
│   ├── single/                 # 单 Agent
│   ├── branch/                 # 主从协作
│   ├── parallel/               # 多 Agent 并行策略
│   ├── passthrough_harness.py   # 外部 Agent loop 对接
│   └── unified_orchestrator.py # 执行循环与异步注入接口
├── agent/                      # Agent 生命周期与 token 轨迹组装
├── env/                        # 任务环境适配
├── sandbox/                    # 工具执行与沙箱
├── training/                   # ARES 适配层
└── config.py                   # 实验配置

scripts/                        # 任务评估入口
tests/                          # 核心逻辑与接口测试
docs/                           # 扩展与使用说明
```

## 参与开发

欢迎围绕新的 Harness、任务环境、训练框架适配和 token 对齐验证提交改进。修改协作或样本构造逻辑时，请说明影响的 Agent 行为、轨迹格式，以及评估和训练两侧的验证方式。

当前仓库尚未提供项目级 `LICENSE`；正式开源发布前需要确定并补充许可证。
