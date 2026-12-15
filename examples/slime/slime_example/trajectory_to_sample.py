"""Convert a fleetor harness trajectory into slime ``Sample`` objects.

``harness.get_trajectory()`` returns a single dict of concatenated token-aligned
tensors describing the whole episode (main agent + any sub-agents). The relevant keys
(see ``fleetor.agent.trajectory.assemble_tensor_trajectory``):

    input_ids        [T]  full token sequence (prompt + all turns, all agents)
    assistant_mask   [T]  1 for model-generated tokens, 0 for prompt/observation tokens
    logprobs         [T]  rollout log-probs (0.0 on non-model tokens)
    env_scores       [T]  reward placed on each segment's last token
    sample_index     [T]  which sample/agent each token belongs to (main=0, subs=1..)
    loss_weight      [T]  per-token loss weight (main=1.0, subs=sub_agent_loss_weight)

Slime trains from ``Sample`` objects whose ``tokens`` / ``loss_mask`` /
``rollout_log_probs`` are the same token-in-token-out record — so the mapping is a
straight re-slicing. We split by ``sample_index`` into one ``Sample`` per agent
segment, mark the leading ``assistant_mask==0`` run as the prompt, and replay the
remaining tokens through ``Sample.append_response_tokens`` so slime's own loss-mask /
log-prob bookkeeping (and its length validation) runs exactly as on the default path.

Sibling samples from one episode share a ``rollout_id`` so slime's loss aggregation
averages within the rollout instead of over-counting a multi-agent episode.
"""

from __future__ import annotations

from typing import Any

import torch
import math

from slime.utils.types import Sample


def _as_long_list(t: Any) -> list[int]:
    return [int(x) for x in torch.as_tensor(t).reshape(-1).tolist()]


def _as_float_list(t: Any) -> list[float]:
    return [float(x) for x in torch.as_tensor(t).reshape(-1).tolist()]


def trajectory_to_samples(
    args,
    trajectory: dict[str, Any],
    base_sample: Sample,
    reward: float,
) -> list[Sample]:
    """Split one harness trajectory into per-agent slime ``Sample`` objects.

    Args:
        args: slime args (passed to ``append_response_tokens``).
        trajectory: the dict returned by ``harness.get_trajectory()``.
        base_sample: the incoming slime ``Sample`` (carries prompt/label/metadata,
            group/index identity); each output sample is derived from it.
        reward: the episode reward to assign to every produced sample.

    Returns:
        One ``Sample`` per ``sample_index`` value, in ascending order.
    """
    # slime treats reward is None as "run the built-in RM" (raises without --rm-type),
    # so never let a None reward through — a missing/failed grade scores 0.
    if reward is None:
        reward = 0.0
    for required in ("input_ids", "assistant_mask", "logprobs", "sample_index"):
        if required not in trajectory:
            raise ValueError(f"training trajectory is missing {required}")
    size = torch.as_tensor(trajectory["input_ids"]).numel()
    for key in ("assistant_mask", "logprobs", "sample_index", "loss_weight"):
        if key in trajectory and torch.as_tensor(trajectory[key]).numel() != size:
            raise ValueError(f"trajectory {key} length does not match input_ids")
    # Validate original numeric values before integer conversion. float64 also
    # avoids rounding a Python value such as 1.00000001 into a valid binary mask.
    raw_mask = torch.as_tensor(trajectory["assistant_mask"], dtype=torch.float64).reshape(-1)
    if not torch.all((raw_mask == 0) | (raw_mask == 1)).item():
        raise ValueError("assistant_mask must contain only 0 or 1")
    weights = _as_float_list(trajectory.get("loss_weight", [1.0] * size))
    if any(not math.isfinite(x) or x < 0 for x in weights):
        raise ValueError("loss_weight must be finite and nonnegative")
    if any(not math.isfinite(x) for x in _as_float_list(trajectory["logprobs"])):
        raise ValueError("rollout logprobs must be finite")
    if not math.isfinite(float(reward)):
        raise ValueError("episode reward must be finite")
    input_ids = _as_long_list(trajectory["input_ids"])
    assistant_mask = _as_long_list(trajectory["assistant_mask"])
    logprobs = _as_float_list(trajectory.get("logprobs", [0.0] * len(input_ids)))
    if "sample_index" in trajectory:
        sample_index = _as_long_list(trajectory["sample_index"])
    else:
        sample_index = [0] * len(input_ids)
    agent_metadata_by_sample_index = trajectory.get(
        "agent_metadata_by_sample_index", {}
    )
    if not isinstance(agent_metadata_by_sample_index, dict):
        agent_metadata_by_sample_index = {}

    # Per-token loss weight (fleetor: main tokens=1.0, sub-agent tokens=sub_agent_loss_weight/N).
    # Only fold it in when the trajectory actually carries it (multi-agent w/ sub-agents). When
    # absent (main-only training), we skip the multiply entirely so loss_mask stays a binary
    # list[int] — byte-identical to before. See assemble_tensor_trajectory (fleetor).
    has_loss_weight = "loss_weight" in trajectory
    loss_weight = _as_float_list(trajectory["loss_weight"]) if has_loss_weight else None

    # Group token positions by their sample_index, preserving order.
    order: list[int] = []
    groups: dict[int, list[int]] = {}
    for pos, sidx in enumerate(sample_index):
        if sidx < 0:  # padding sentinel
            continue
        if sidx not in groups:
            groups[sidx] = []
            order.append(sidx)
        groups[sidx].append(pos)

    if base_sample.index is None:
        raise ValueError("base_sample.index must identify the episode (group_index identifies a prompt)")
    rollout_id = base_sample.index
    samples: list[Sample] = []

    for sidx in order:
        positions = groups[sidx]
        seg_ids = [input_ids[p] for p in positions]
        seg_mask = [assistant_mask[p] for p in positions]
        seg_lp = [logprobs[p] for p in positions]
        seg_w = [loss_weight[p] for p in positions] if has_loss_weight else None

        # The leading run of assistant_mask==0 is the prompt; everything after is the
        # response (a mix of model turns mask=1 and observation tokens mask=0).
        first_model = next((i for i, m in enumerate(seg_mask) if m == 1), len(seg_mask))

        sample = Sample.from_dict(base_sample.to_dict())
        sample.rollout_id = rollout_id
        agent_metadata = agent_metadata_by_sample_index.get(
            sidx,
            agent_metadata_by_sample_index.get(str(sidx), {}),
        )
        if isinstance(agent_metadata, dict):
            sample.metadata = dict(sample.metadata or {})
            for key in ("agent_type", "agent_name"):
                if key in agent_metadata:
                    sample.metadata[key] = agent_metadata[key]

        sample.tokens = list(seg_ids[:first_model])
        sample.response = ""
        sample.response_length = 0
        sample.loss_mask = None
        sample.rollout_log_probs = None

        # Replay the response tokens, coalescing consecutive tokens of the same
        # trainability so append_response_tokens sees one span at a time.
        i = first_model
        n = len(seg_ids)
        while i < n:
            trainable = seg_mask[i] == 1
            j = i
            while j < n and (seg_mask[j] == 1) == trainable:
                j += 1
            span_tokens = seg_ids[i:j]
            if trainable:
                sample.append_response_tokens(
                    args,
                    tokens=span_tokens,
                    log_probs=seg_lp[i:j],
                    trainable=True,
                    update_terminal_info=False,
                )
            else:
                sample.append_response_tokens(
                    args,
                    tokens=span_tokens,
                    trainable=False,
                    update_terminal_info=False,
                )
            i = j

        # Fold fleetor's per-token loss_weight into the (binary) loss_mask -> float weight.
        # append_response_tokens built loss_mask over exactly the response region
        # (positions first_model..n), so multiply element-wise by that region's weights.
        # main tokens keep weight 1.0 (loss_mask unchanged); sub-agent tokens get e.g. 0.1.
        # trainable=0 positions stay 0 (0 * w = 0). Skipped entirely when the trajectory
        # carries no loss_weight (main-only) so loss_mask stays a binary list[int].
        if has_loss_weight and sample.loss_mask is not None:
            resp_w = seg_w[first_model:]
            assert len(sample.loss_mask) == len(resp_w), (
                f"loss_mask len {len(sample.loss_mask)} != response weight len {len(resp_w)}"
            )
            sample.loss_mask = [m * w for m, w in zip(sample.loss_mask, resp_w)]

        sample.reward = reward
        sample.status = Sample.Status.COMPLETED
        samples.append(sample)

    return samples
