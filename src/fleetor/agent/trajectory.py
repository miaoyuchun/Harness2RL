"""Assemble a training trajectory from an Agent's segments.

An Agent may produce multiple trajectory segments when context compression seals
the current state and starts a fresh one. Each segment is an independent, fully
self-consistent backend trajectory (its assistant tokens were generated under its
own prompt). This module concatenates them into the single ARES-compatible tensor
trajectory the harness returns, mirroring the existing main+sub concatenation in
BranchHarness.get_trajectory.

With a single segment (the NoOp / no-compression case) the output is byte-identical
to the previous inline per-agent trajectory code.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, List

import torch

# Tensor keys concatenated across segments (same set BranchHarness uses).
_TENSOR_KEYS = (
    "input_ids", "attention_mask", "logprobs", "assistant_mask",
    "token_msg_idx", "msg_idxes", "env_scores", "sample_index",
    "loss_weight", "prompt_mask",
)


def _segment_prompt_mask(seg: Dict[str, Any]) -> torch.Tensor:
    """prompt_mask for a segment: 1 for prompt tokens, 0 for generated/obs tokens.

    A segment's trajectory marks prompt-region tokens with token_msg_idx == -1
    (see VLLMTensorBackend.get_trajectory), so we derive the mask from that.
    """
    input_ids = seg["input_ids"]
    if "token_msg_idx" in seg and seg["token_msg_idx"].size(0) == input_ids.size(0):
        return (seg["token_msg_idx"] == -1).to(torch.long)
    # Fallback: no prompt-region marker → treat all as response.
    return torch.zeros_like(input_ids, dtype=torch.long)


def _fix_logprobs_len(seg: Dict[str, Any]) -> None:
    """Pad/truncate a segment's logprobs to match input_ids (vLLM off-by-one guard)."""
    if "input_ids" not in seg or "logprobs" not in seg:
        return
    if not hasattr(seg["logprobs"], "size"):
        return
    tlen = seg["input_ids"].size(0)
    llen = seg["logprobs"].size(0)
    if llen == tlen:
        return
    if llen < tlen:
        seg["logprobs"] = torch.cat(
            (seg["logprobs"], torch.zeros(tlen - llen, dtype=seg["logprobs"].dtype))
        )
    else:
        seg["logprobs"] = seg["logprobs"][:tlen]


def assemble_tensor_trajectory(
    segments: List[Dict[str, Any]],
    reward: float,
    *,
    base_sample_index: int = 0,
    loss_weight: float = 1.0,
    segment_reward: str = "split",
) -> Dict[str, Any]:
    """Concatenate per-segment tensor trajectories into one ARES trajectory.

    Args:
        segments: list of backend tensor trajectories (each from get_trajectory()).
        reward: the episode reward to attribute across segments.
        base_sample_index: starting sample index (sub-agents offset this).
        loss_weight: per-token loss weight for these segments.
        segment_reward: how to attribute reward across multiple segments —
            "split"     reward / n on each segment's last token (default),
            "last"      full reward only on the final segment's last token,
            "broadcast" full reward on every segment's last token.

    Returns the concatenated dict; for a single segment this matches the prior
    inline trajectory exactly (same fields, same values).
    """
    tensor_segs = [s for s in segments if hasattr(s.get("input_ids", None), "size")
                   and s["input_ids"].size(0) > 0]
    if not tensor_segs:
        # No tensor content (message backend handled elsewhere); return first as-is.
        return segments[0] if segments else {}

    n = len(tensor_segs)
    per_seg_reward = {
        "split": reward / n,
        "last": reward,
        "broadcast": reward,
    }.get(segment_reward, reward / n)

    prepared: List[Dict[str, Any]] = []
    for i, seg in enumerate(tensor_segs):
        seg = copy.deepcopy(seg)
        _fix_logprobs_len(seg)
        ids = seg["input_ids"]
        # env_scores: reward on the segment's last token per policy.
        env = torch.zeros_like(ids, dtype=torch.float)
        if segment_reward == "last":
            if i == n - 1:
                env[-1] = reward
        else:  # split / broadcast
            env[-1] = per_seg_reward
        seg["env_scores"] = env
        seg["loss_weight"] = torch.ones_like(ids, dtype=torch.float) * loss_weight
        seg["sample_index"] = torch.full_like(ids, base_sample_index + i)
        if "prompt_mask" not in seg:
            seg["prompt_mask"] = _segment_prompt_mask(seg)
        if "msg_idxes" not in seg and "token_msg_idx" in seg:
            seg["msg_idxes"] = seg["token_msg_idx"]
        prepared.append(seg)

    # Concatenate.
    ret = copy.deepcopy(prepared[0])
    for seg in prepared[1:]:
        for key in _TENSOR_KEYS:
            if key in ret and key in seg:
                ret[key] = torch.cat((ret[key], seg[key]))

    # Final alignment safety: every tensor key matches input_ids length.
    expected = ret["input_ids"].size(0)
    for key in _TENSOR_KEYS:
        if key in ret and hasattr(ret[key], "size") and ret[key].size(0) != expected:
            cur = ret[key].size(0)
            if cur < expected:
                pad_val = -1 if key in ("sample_index", "token_msg_idx", "msg_idxes") else 0
                ret[key] = torch.cat(
                    (ret[key], torch.full((expected - cur,), pad_val, dtype=ret[key].dtype))
                )
            else:
                ret[key] = ret[key][:expected]
    return ret
