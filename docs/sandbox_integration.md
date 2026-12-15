# 接入其他沙箱：复用 SWE/coding 实现

沙箱接入与 RL 框架接入是两个独立的接口。新沙箱不需要导入 Slime，也不需要修改 PPO
算法。先让环境完成一次 coding episode，再按 [RL 接入契约](integrate_rl_framework.md)
把轨迹交给训练框架。已有实现和部署依赖见 [SWE 功能说明](swe.md)。

```text
RL 框架的推理回调
    → Harness / Agent 调度
    → BaseEnvAdapter.step(tool_calls)
    → 工具名与参数 → 沙箱执行 / 文件操作
    → observation 回到对应 Agent
    → 环境测试评分 → env.get_reward()
    → RL 框架的样本转换、优化和权重同步
```

## 先选适合的调用模式

PaaS/普通 coding 沙箱采用「Harness 产生工具调用，沙箱执行」模式。主要参考
`env/swe/paas_adapter.py` 与 `sandbox/paas_sandbox.py`。

OpenClaw 采用「容器里已有 agent，向外请求 LLM」模式。参考
`sandbox/openclaw_sandbox.py` 和 `env/swe/ares_openclaw_env.py` 的代理、队列和收尾流程。
不要把这个反向代理接口直接当成 `execute(cmd)` 沙箱。旧 `OpenClawAdapter` 是未完成
的接口草稿，不能作为可用的执行入口。

## 普通命令执行沙箱需要提供什么

| 接口/责任 | 输入输出和要求 | 现有参考 |
|---|---|---|
| `start()` | 初始化本任务的仓库、base commit、依赖/镜像，返回问题描述 | Local 的 Git 初始化；Docker/PaaS 的镜像与启动 |
| `execute(cmd, timeout, …)` | 返回 `output`、`timed_out`、`duration`、`exit_code`；命令在同一任务工作目录执行 | 三种命令后端的 `ExecResult` |
| 文件和工具安装 | 上传/读取/写入文件，安装可执行脚本，并保证 PATH 和 Python 环境正确 | PaaS `_setup_tool_scripts`/`_setup_conda_env` |
| `run_tests(…)` | 对当前修改执行评测，保留完整日志；模型观察输出与评分日志分别处理 | PaaS `run_tests(max_output_chars=None)` |
| `calculate_reward()` 或环境级 grader | 根据任务的真实通过条件评分，独立于模型自报成功 | SWE-bench grader、R2E parser、OpenClaw result bundle |
| `stop()` | 清理本任务资源；允许失败路径调用，避免泄漏 | 各后端 stop + adapter.close |

这些是接入时要满足的能力，不是现有四个类已经完全一致的抽象协议。
尤其 Local/Docker 没有 PaaS 的完整 `calculate_reward()`，不能只替换构造器就宣称完成。
默认 `/testbed`、容器 Python 路径、测试脚本位置都是镜像协议，需要在新后端映射或配置。

## 建议的最小接入步骤

1. 在 `src/fleetor/sandbox/` 添加新后端，保留 SDK 调用在这一层。依赖设为可选，
   不要让核心 import 要求用户安装所有平台 SDK。
2. 复用 `r2egym_tool_scripts_loader.load_all_tool_scripts()` 上传真实工具脚本，
   根据新镜像选择解释器、工作目录和任务独立的编辑历史路径。
3. 以 `PaasSandboxAdapter` 为参考实现 `BaseEnvAdapter`。
   原适配器的 `reset()` 明确构造 `PaasSandbox`；新适配器应改用自己的后端，不能只改
   `SandboxConfig.type` 就期待已有 runner 自动识别。
4. `reset()` 返回 `observation`、`tools_info`、适用的 `system_prompt`；branch 场景再给
   `sub_agent_tools_info`。`step()` 将工具调用转成 `EnvResult`，保留 done/reward 语义。
   工具定义和 `tool_call_to_bashcmd()` 可以直接复用。`str_replace_editor` 与 `file_editor`
   共用实现；不要因为名字不同再维护一份编辑器。
5. 把最终评分放到 `get_reward()`，正确缓存一次完整评分。执行异常、正常错误答案、
   超时应在结果/日志中可区分。episode 达到预算但没调用 finish 时也需要确定评分策略。
6. 调用方在 `finally` 中 `close()`。一个 episode 的 main/sub 若共享工作区，应由同一
   环境持有同一个沙箱；并发编辑需要顺序调度或明确冲突处理。不同 episode 独立沙箱。
7. 先验证「读取代码 → 修改 → 测试 → 得分 → 清理」，再验证 main/sub 分支、失败清理、
   超时及最终轨迹。随后在 RL 框架的 task factory 中构建该环境；生成 token/logprob、
   sample 转换和算法更新仍沿用原来的框架接入层。

## 原有工具可以直接保留哪些能力

- `execute_bash.py`：真实命令执行和输出，不是只保留 JSON schema。
- `file_editor.py` / `StrReplaceEditor`：view、create、str_replace、insert、undo_edit；
  行范围、简洁视图、编码检测、可选语法检查及持久化撤销历史。
- `search.py`：文件和目录搜索。
- `finish.py`：提交标记；实际测试评分由环境负责。
- `r2egym_prompts.py`：单智能体/协调者提示和步数预算。
- `swebench_grading.py` / `r2e_log_parser.py`：基准特定评分，不把任意 shell 返回 0
  或模型说「完成」当作 SWE-bench 成功。

## 不依赖平台的验证入口

```bash
python -m pip install -e '.[dev,swe]'
python -m examples.tasks.swe.tools_smoke
python -m pytest tests/test_swe_reference.py -q -p no:cacheprovider
```

测试使用真实工具脚本和评分库；平台 lifecycle 测试使用内存中的 SDK 替身。
新的真实沙箱仍需自行做一次镜像启动、文件修改、测试评分和资源释放验证。
现有 `LocalSandbox` 在宿主机直接执行命令，只适合可信任务与专门的临时目录。
