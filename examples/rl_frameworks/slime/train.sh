#!/usr/bin/env bash
set -euo pipefail
# Deliberately starts only a local training driver. It never stops processes or
# initializes a cluster. Supply an existing Slime runtime and its model args.
: "${SLIME_ROOT:?Set SLIME_ROOT to the pinned, patched Slime checkout}"
: "${HF_CHECKPOINT:?Set HF_CHECKPOINT to a local Qwen3 model/tokenizer}"
: "${MODEL_ARGS_FILE:?Set MODEL_ARGS_FILE to the matching Slime Qwen3 model args script}"
: "${ACTOR_CHECKPOINT:?Set ACTOR_CHECKPOINT to a compatible Slime/Megatron checkpoint}"
RELEASE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
# The adapter is example source, included in this checkout, not a second distribution.
export PYTHONPATH="$RELEASE_ROOT/examples/rl_frameworks/slime:$SLIME_ROOT${PYTHONPATH:+:$PYTHONPATH}"
ALGORITHM="${ALGORITHM:-grpo}"
export FLEETOR_TASK_MODULE="${FLEETOR_TASK_MODULE:-slime_example.tasks.toy}"
export FLEETOR_PER_TURN_MAX_NEW_TOKENS="${FLEETOR_PER_TURN_MAX_NEW_TOKENS:-1024}"
export WANDB_MODE="${WANDB_MODE:-disabled}"
source "$MODEL_ARGS_FILE"
algo=(--advantage-estimator grpo --custom-reward-post-process-path slime_example.reward_grouping.post_process_rewards)
if [[ "$ALGORITHM" == ppo ]]; then
    : "${CRITIC_CHECKPOINT:?PPO requires a compatible critic initialization checkpoint}"
    algo=(--advantage-estimator ppo --critic-load "$CRITIC_CHECKPOINT" --critic-lr 1e-6 --gamma 1.0 --lambd 1.0 --normalize-advantages)
elif [[ "$ALGORITHM" != grpo ]]; then
    echo 'ALGORITHM must be grpo or ppo' >&2; exit 2
fi
cd "$SLIME_ROOT"
python train.py "${MODEL_ARGS[@]}" \
    --hf-checkpoint "$HF_CHECKPOINT" --load "$ACTOR_CHECKPOINT" \
    --finetune --no-load-optim --no-load-rng \
    --rollout-function-path slime.rollout.sglang_rollout.generate_rollout \
    --custom-generate-function-path slime_example.generate.generate \
    --prompt-data "$RELEASE_ROOT/examples/rl_frameworks/slime/prompts.jsonl" \
    --input-key prompt --label-key label --metadata-key metadata --apply-chat-template \
    --rollout-global-dataset --rollout-shuffle --num-rollout 2 \
    --rollout-batch-size 2 --n-samples-per-prompt 2 --global-batch-size 4 \
    --rollout-max-context-len 8192 --rollout-max-response-len 8192 \
    --rollout-temperature 1 --rollout-top-p 1 --rollout-top-k -1 \
    --lr 1e-6 --use-dynamic-batch-size --max-tokens-per-gpu 8192 \
    "${algo[@]}" "$@"
