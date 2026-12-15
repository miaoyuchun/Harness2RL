# Examples

Examples are organized along three independent dimensions:

```text
examples/
├── harness/
│   └── mock_branch/       # Complete scripted main/sub episode
├── tasks/
│   ├── deepresearch/      # Sample task data
│   └── swe/               # Real coding-tool smoke test
└── rl_frameworks/
    └── slime/             # Sampling/data adapter, patch and launch templates
```

- **Harness examples** demonstrate agent collaboration without an RL framework.
  Run `python -m examples.harness.mock_branch.demo` from the repository root.
- **Task examples** contain task data or tool demonstrations. DeepResearch's example
  config points to `examples/tasks/deepresearch/tasks.jsonl`; the environment and evaluation
  implementation live in the core and `scripts/`. Run coding tools with
  `python -m examples.tasks.swe.tools_smoke` after installing `harness2rl[tools]`.
- **RL-framework examples** explain how a trainer connects to Harness2RL. Slime's
  `slime_example/tasks/` contains framework-facing task factories; those adapters
  remain alongside its generation and sample-conversion code.

The Python package remains `fleetor`; this reorganization adds no second distribution.
Load Slime's example module with `$HARNESS_ROOT/examples/rl_frameworks/slime` on
`PYTHONPATH`, including on rollout workers. Task examples can be reused by other
framework adapters when their environment and trajectory contracts are satisfied.

Start with [the collaboration demo](harness/mock_branch/demo.py),
[DeepResearch](../docs/deepresearch.md), [SWE tools](tasks/swe/README.md), or
[the Slime integration](rl_frameworks/slime/README.md).

For real-model Harness evaluation using Chat API or vLLM, use the standalone
[scripts and configuration examples](../docs/evaluation.md). These require no RL framework.
