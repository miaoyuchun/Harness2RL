"""Submit the example to an existing Ray cluster using shared filesystem paths.

No cluster is started or stopped. --dry-run validates configuration and prints
only the entrypoint and environment variable names, never credential values.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--address", required=True, help="Ray Jobs API, e.g. http://head:8265")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("training_args", nargs=argparse.REMAINDER)
    cli = parser.parse_args(argv)
    required = ["SLIME_ROOT", "HF_CHECKPOINT", "MODEL_ARGS_FILE", "ACTOR_CHECKPOINT"]
    algorithm = os.environ.get("ALGORITHM", "grpo")
    if algorithm not in ("grpo", "ppo"):
        parser.error("ALGORITHM must be grpo or ppo")
    if algorithm == "ppo":
        required.append("CRITIC_CHECKPOINT")
    missing = [name for name in required if not os.environ.get(name)]
    if missing:
        parser.error("Set required environment variables: " + ", ".join(missing))
    root = Path(__file__).resolve().parents[3]
    env_vars = {name: os.environ[name] for name in required}
    # Paths are shared mounts, with the same core/runtime installed on all nodes.
    for name in required:
        env_vars[name] = str(Path(env_vars[name]).expanduser().resolve())
    env_vars.update({name: value for name, value in os.environ.items() if name.startswith("FLEETOR_")})
    env_vars.setdefault("FLEETOR_TASK_MODULE", "slime_example.tasks.toy")
    env_vars.setdefault("FLEETOR_PER_TURN_MAX_NEW_TOKENS", "1024")
    env_vars["ALGORITHM"] = algorithm
    env_vars["WANDB_MODE"] = os.environ.get("WANDB_MODE", "disabled")
    pythonpath = [str(root / "examples/rl_frameworks/slime"), env_vars["SLIME_ROOT"]]
    if os.environ.get("PYTHONPATH"):
        pythonpath.append(os.environ["PYTHONPATH"])
    env_vars["PYTHONPATH"] = os.pathsep.join(pythonpath)
    training_args = cli.training_args
    if training_args[:1] == ["--"]:
        training_args = training_args[1:]
    entrypoint = ["bash", str(root / "examples/rl_frameworks/slime/train.sh"), *training_args]
    if cli.dry_run:
        print(json.dumps({"address": cli.address, "entrypoint": entrypoint,
                          "env_var_names": sorted(env_vars)}, indent=2))
        return 0
    # JSON is also valid YAML for ray job submit --runtime-env. NamedTemporaryFile
    # uses mode 0600; do not print runtime values, which may include task API keys.
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", prefix="harness2rl-ray-") as handle:
        json.dump({"env_vars": env_vars}, handle)
        handle.flush()
        completed = subprocess.run([
            "ray", "job", "submit", "--address", cli.address,
            "--runtime-env", handle.name, "--", *entrypoint,
        ], check=False)
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
