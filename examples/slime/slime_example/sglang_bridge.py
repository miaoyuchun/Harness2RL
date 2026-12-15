"""SGLang-backed ``generate`` hook for fleetor's UnifiedOrchestrator.

Fleetor's ``VLLMTensorBackend`` drives the LLM entirely in **token space**: its
``get_llm_input`` returns ``{input_ids: tensor[1, L], attention_mask, max_new_tokens,
_agent_name}`` and its ``parse_llm_output`` expects the reply as
``{input_ids: tensor[1, L+G], attention_mask, logprobs: tensor[L+G]}`` — the full
prompt+generation concatenation, from which it slices the newly generated tokens by
``prompt_length``. This token-in-token-out contract is exactly what preserves 训推一致性:
the tokens the SGLang server sampled are the tokens the harness records, with no
detokenize/retokenize round-trip.

This module implements a coroutine matching the orchestrator's injected ``generate``
seam (``UnifiedOrchestrator(..., generate=<fn>)``) that POSTs the prompt token ids to
slime's SGLang router and repackages the reply into the tensor dict the backend wants.
The payload shape mirrors ``slime/rollout/sglang_rollout.py:generate``.
"""

from __future__ import annotations

from argparse import Namespace
from typing import Any, Optional

import torch

from slime.utils.http_utils import post

# A completions endpoint rejects a request when input_len + max_new_tokens exceeds the
# model context window (and it requires strictly less), so we clamp the per-turn budget
# to the context headroom minus a small margin. Mirrors the ARES OrchestratorBackedLoop.
_CTX_MARGIN = 16


class SGLangGenerateHook:
    """Callable injected as ``UnifiedOrchestrator(generate=...)``.

    One instance per rollout sample. Holds the slime ``args`` (for the router
    address and sampling params) plus the per-turn generation ceiling.
    """

    def __init__(
        self,
        args: Namespace,
        sampling_params: dict[str, Any],
        max_seq_len: int,
        per_turn_max_new_tokens: int,
        session_id: Optional[str] = None,
    ):
        self.args = args
        self.sampling_params = sampling_params
        self.max_seq_len = max_seq_len
        self.per_turn_max_new_tokens = per_turn_max_new_tokens
        self.session_id = session_id

    async def __call__(
        self, llm_input: dict[str, Any], agent_id: Optional[str] = None
    ) -> Optional[dict[str, Any]]:
        input_ids_tensor = llm_input.get("input_ids")
        if input_ids_tensor is None:
            return None
        prompt_ids = input_ids_tensor.squeeze(0).tolist()
        prompt_len = len(prompt_ids)

        # Clamp the completion budget to the context headroom and the per-turn ceiling.
        # The harness passes the whole remaining cumulative budget as max_new_tokens;
        # an HTTP endpoint would 400 on input+completion > context.
        # headroom = max(1, self.max_seq_len - prompt_len - _CTX_MARGIN)
        headroom = self.max_seq_len - prompt_len - _CTX_MARGIN
        requested = int(llm_input.get("max_new_tokens", headroom))
        max_new_tokens = min(requested, headroom, self.per_turn_max_new_tokens)

        if max_new_tokens <= 0:
            # No room left to generate: return an empty continuation so the harness
            # advances toward truncation rather than looping.
            return {
                "input_ids": input_ids_tensor,
                "attention_mask": torch.ones_like(input_ids_tensor),
                "logprobs": torch.zeros(prompt_len, dtype=torch.float),
            }

        sampling_params = dict(self.sampling_params)
        sampling_params["max_new_tokens"] = max_new_tokens

        payload: dict[str, Any] = {
            "input_ids": prompt_ids,
            "sampling_params": sampling_params,
            "return_logprob": True,
        }
        headers = None
        if self.session_id and getattr(self.args, "router_policy", None) == "consistent_hashing":
            headers = {"X-SMG-Routing-Key": self.session_id}

        url = f"http://{self.args.sglang_router_ip}:{self.args.sglang_router_port}/generate"
        output = await post(url, payload, headers=headers)

        meta_info = output.get("meta_info", {})
        if "output_token_logprobs" in meta_info:
            gen_tokens = [item[1] for item in meta_info["output_token_logprobs"]]
            gen_logprobs = [item[0] for item in meta_info["output_token_logprobs"]]
        else:
            raise ValueError("SGLang response must include output_token_logprobs with original token IDs")

        full_ids = prompt_ids + gen_tokens
        full_ids_tensor = torch.tensor(full_ids, dtype=torch.long).unsqueeze(0)
        # logprobs are aligned to the full sequence; prompt positions carry 0.0 and are
        # discarded by the backend's prompt_length slice.
        logprobs = torch.zeros(len(full_ids), dtype=torch.float)
        if gen_logprobs:
            logprobs[prompt_len:] = torch.tensor(gen_logprobs, dtype=torch.float)

        return {
            "input_ids": full_ids_tensor,
            "attention_mask": torch.ones_like(full_ids_tensor),
            "logprobs": logprobs,
            "_agent_name": agent_id or llm_input.get("_agent_name", "main"),
            "meta_info": meta_info,
        }
