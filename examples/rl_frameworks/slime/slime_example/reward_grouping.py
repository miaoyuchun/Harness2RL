"""Custom GRPO reward post-processing for fleetor multi-agent (branch) training.

Wire via ``--custom-reward-post-process-path slime_example.reward_grouping.post_process_rewards``.

WHY THIS EXISTS. slime's stock ``_post_process_rewards`` (slime/ray/rollout.py) group-normalizes GRPO
rewards by RESHAPING the flat reward list into ``[-1, n_samples_per_prompt]`` — which assumes every
prompt produced exactly ``n_samples_per_prompt`` training samples. That holds for single-agent rollouts
(1 episode = 1 sample) but BREAKS for branch multi-agent training: one episode fans out into a VARIABLE
number of training samples (1 coordinator + N sub-agents), so the total sample count no longer equals
``n_samples_per_prompt * rollout_batch_size`` and slime falls back to ``view(-1, shape[-1])`` — which
collapses the whole batch into ONE group and normalizes over everything, destroying per-prompt GRPO.

WHAT THIS DOES. Group by the actual prompt (``sample.group_index``), and within each prompt compute the
GRPO baseline over EPISODES (not over the inflated per-agent sample count): all samples of one episode
share a ``rollout_id`` and carry the same episode reward, so we dedup by ``rollout_id`` first. The
normalized advantage for an episode is then broadcast to every one of its agent-samples. This reduces
to slime's stock behavior when every valid episode is a single sample (single-agent), so it is safe to
leave wired on for both single- and multi-agent branch runs.

Removed episodes are excluded from GRPO mean/std and receive zero advantage.
A real task failure with reward zero is retained when remove_sample is false.
Placeholders remain in the framework batch; this hook does not resample them or
change the optimizer-step denominator.

Returns ``(raw_rewards, rewards)`` aligned 1:1 with the input ``samples`` list, same contract as
``_post_process_rewards``.
"""

from __future__ import annotations

from argparse import Namespace
from typing import Any

from slime.utils.types import Sample


def _episode_key(sample: Sample) -> Any:
    """Identify the episode a sample belongs to (all agent-samples of one branch episode
    share this). rollout_id is set to the same value on every sibling by the converter;
    fall back to index for safety."""
    return sample.rollout_id if sample.rollout_id is not None else sample.index


def _prompt_key(sample: Sample) -> Any:
    """Identify the GRPO group (the prompt). Every episode sampled for one prompt shares
    group_index; fall back to episode key so a missing group_index degrades to a group of
    one episode rather than merging unrelated prompts."""
    return sample.group_index if sample.group_index is not None else _episode_key(sample)


def post_process_rewards(args: Namespace, samples: list[Sample]):
    """Per-prompt, per-episode GRPO reward normalization. See module docstring."""
    raw_rewards = [s.get_reward_value(args) for s in samples]

    # Only normalize for GRPO-family estimators with normalization on; otherwise pass through
    # (mirrors slime's stock gate).
    if not (
        args.advantage_estimator in ["grpo", "gspo", "cispo", "reinforce_plus_plus_baseline"]
        and args.rewards_normalization
    ):
        return raw_rewards, raw_rewards

    std_norm = (
        args.advantage_estimator in ["grpo", "gspo", "cispo"] and args.grpo_std_normalization
    )

    # Bucket sample indices by prompt, then by episode within each prompt.
    prompt_to_indices: dict[Any, list[int]] = {}
    for i, s in enumerate(samples):
        prompt_to_indices.setdefault(_prompt_key(s), []).append(i)

    advantages = [0.0] * len(samples)
    for _pkey, idxs in prompt_to_indices.items():
        # Per-episode reward (dedup: every sample of an episode carries the same reward).
        removed_episodes = {
            _episode_key(samples[i]) for i in idxs if samples[i].remove_sample
        }
        episode_reward: dict[Any, float] = {}
        for i in idxs:
            key = _episode_key(samples[i])
            if key not in removed_episodes:
                episode_reward.setdefault(key, raw_rewards[i])

        if not episode_reward:
            continue  # All removed: keep zero advantages, without NaN mean/std.
        ep_rewards = list(episode_reward.values())
        n = len(ep_rewards)
        mean = sum(ep_rewards) / n
        if std_norm and n > 1:
            # UNBIASED sample std (/(n-1)) to match slime's stock torch ``rewards.std()``
            # (rollout.py), so single-agent runs reduce to identical behavior.
            var = sum((r - mean) ** 2 for r in ep_rewards) / (n - 1)
            std = var**0.5
            denom = std + 1e-6
        else:
            denom = 1.0

        # Broadcast the episode's normalized advantage back to each of its samples.
        for i in idxs:
            if _episode_key(samples[i]) not in removed_episodes:
                advantages[i] = (raw_rewards[i] - mean) / denom

    return raw_rewards, advantages
