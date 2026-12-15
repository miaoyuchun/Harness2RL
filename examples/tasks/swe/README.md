# SWE reference examples

- CPU tool example: `python -m examples.tasks.swe.tools_smoke`
- Real PaaS evaluation: `python -m scripts.eval_swe --config configs/swe.example.yaml --num-tasks 1`
- [Preserved capabilities, dependencies, data and configuration](../../../docs/swe.md)
- [How to add another sandbox](../../../docs/sandbox_integration.md)

The local example operates only on a synthetic temporary file. PaaS evaluation
requires your SDK, credentials, task JSONL, images and model endpoint. No real task
data or deployment configuration is bundled. The Slime task factories are separate;
this example does not claim to launch SWE PPO training.
