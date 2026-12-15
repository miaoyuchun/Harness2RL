"""VLLMTensorBackend — token-level backend for ARES training.

Maintains torch tensors (token_ids, logprobs, assistant_mask, token_msg_idx)
for training-compatible trajectory generation. Requires tokenizer.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import torch

from fleetor.harness.common.backend.base import AgentState, LLMBackend, ParsedLLMOutput, TensorResponseState
from fleetor.harness.common.branch_utils import (
    extract_all_fn_calls,
    extract_memory_update,
    extract_xml_fn_calls,
    format_message_to_append,
)

logger = logging.getLogger(__name__)


class VLLMTensorBackend(LLMBackend):
    """Backend for vLLM tensor-based training.

    This backend:
    - Uses tokenizer.apply_chat_template() for initial prompt encoding
    - Maintains token_ids/logprobs/assistant_mask/token_msg_idx tensors
    - Decodes LLM output tensors via tokenizer.decode()
    - Encodes observations via tokenizer.encode()
    - Extracts tool calls via regex from decoded text
    - Produces full tensor trajectories for ARES training
    """

    def __init__(self, tokenizer: Any = None, tool_call_format: str = "xml"):
        self.tokenizer = tokenizer
        self._enable_thinking = False  # Set during encode_initial_prompt
        # "xml"    -> parse R2E-Gym <function=...> action blocks (default; matches the
        #             R2E-Gym SWE prompt fleetor sends).
        # "native" -> parse Hermes <tool_call>{json}</tool_call> (for JSON-teaching
        #             prompts such as longcat).
        self.tool_call_format = tool_call_format

    @property
    def requires_tokenizer(self) -> bool:
        return True

    def set_tokenizer(self, tokenizer: Any) -> None:
        """Set/update tokenizer (called during harness.reset())."""
        self.tokenizer = tokenizer

    def init_state(self) -> AgentState:
        """Create fresh state with empty tensors."""
        state = AgentState()
        state.response_state = TensorResponseState(
            token_ids=torch.empty(0, dtype=torch.long),
            logprobs=torch.empty(0, dtype=torch.float),
            assistant_mask=torch.empty(0, dtype=torch.long),
            token_msg_idx=torch.empty(0, dtype=torch.long),
        )
        return state

    def encode_initial_prompt(
        self,
        chat: List[Dict],
        tools_info: List[Dict],
        tokenizer: Any = None,
        enable_thinking: bool = False,
    ) -> Any:
        """Encode chat to token tensor via tokenizer.apply_chat_template()."""
        tok = tokenizer or self.tokenizer
        if tok is None:
            raise ValueError("VLLMTensorBackend requires a tokenizer")

        # Store enable_thinking for later use in append_observation
        self._enable_thinking = enable_thinking

        try:
            tokens = tok.apply_chat_template(
                chat, tools=tools_info, add_generation_prompt=True, tokenize=True,
                enable_thinking=enable_thinking,
            )
        except TypeError:
            tokens = tok.apply_chat_template(
                chat, tools=tools_info, add_generation_prompt=True, tokenize=True,
            )

        # Handle BatchEncoding (transformers 5.x) vs plain list
        if hasattr(tokens, "input_ids"):
            tokens = tokens.input_ids
            if isinstance(tokens, list) and tokens and isinstance(tokens[0], list):
                tokens = tokens[0]

        return torch.tensor(tokens, dtype=torch.long)

    def get_llm_input(
        self,
        state: AgentState,
        max_tokens: int,
        max_seq_len: int,
        agent_name: str = "main",
        **kwargs,
    ) -> Dict[str, Any]:
        """Build tensor-based LLM input."""
        rs: TensorResponseState = state.response_state
        input_ids = torch.cat((state.prompt_state, rs.token_ids)).unsqueeze(0)
        max_new_tokens = max_tokens - rs.token_ids.size(0)

        current_len = input_ids.size(1)
        if max_seq_len and current_len >= max_seq_len:
            raise ValueError(
                f"Agent context length {current_len} leaves no generation space in "
                f"max_seq_len={max_seq_len}; shorten the task prompt or explicitly "
                "segment the context before generation. Implicit left cropping is unsupported."
            )
        elif max_seq_len:
            max_new_tokens = min(max_new_tokens, max_seq_len - current_len)

        max_new_tokens = max(max_new_tokens, 1)

        return {
            "input_ids": input_ids,
            "attention_mask": torch.ones_like(input_ids),
            "max_new_tokens": max_new_tokens,
            "_agent_name": agent_name,
        }

    def parse_llm_output(
        self,
        llm_output: Dict[str, Any],
        state: AgentState,
    ) -> ParsedLLMOutput:
        """Decode new tokens from LLM output tensor."""
        rs: TensorResponseState = state.response_state

        # The hook returns the full unmodified context plus generated positions.
        # Validate before parsing tools or mutating Agent state; fabricated logprobs
        # or a different context would silently change the RL training record.
        output = {}
        for key in ("input_ids", "attention_mask", "logprobs"):
            if key not in llm_output or llm_output[key] is None:
                raise ValueError(f"Generation output is missing required {key}")
            value = torch.as_tensor(llm_output[key])
            if value.ndim == 2 and value.shape[0] == 1:
                value = value.squeeze(0)
            if value.ndim != 1:
                raise ValueError(f"Generation {key} must have shape [L] or [1, L]")
            output[key] = value
        token_ids = output["input_ids"]
        mask = output["attention_mask"]
        logprobs_tensor = output["logprobs"]
        if mask.numel() != token_ids.numel() or logprobs_tensor.numel() != token_ids.numel():
            raise ValueError("Generation IDs, attention_mask and logprobs must have identical lengths")
        if token_ids.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
            raise ValueError("Generation input_ids must contain integer token IDs")
        if (token_ids < 0).any().item():
            raise ValueError("Generation input_ids must be nonnegative")
        if not ((mask == 0) | (mask == 1)).all().item():
            raise ValueError("Generation attention_mask must contain only 0 or 1")
        if logprobs_tensor.is_complex() or not torch.isfinite(logprobs_tensor).all().item():
            raise ValueError("Generation logprobs must be finite real values")
        prompt_ids = torch.cat((state.prompt_state, rs.token_ids))
        prompt_length = prompt_ids.numel()
        if not torch.equal(token_ids[:prompt_length], prompt_ids):
            raise ValueError("Generation output must preserve the full Agent context prefix")
        if not mask[:prompt_length].bool().all().item():
            raise ValueError("Generation attention_mask must retain the full Agent context")
        generated_mask = mask[prompt_length:].bool()
        new_token_ids = token_ids[prompt_length:][generated_mask]
        new_logprobs = logprobs_tensor[prompt_length:][generated_mask]

        text = self.tokenizer.decode(
            new_token_ids.tolist(), skip_special_tokens=False, clean_up_tokenization_spaces=False
        )

        # Extract tool calls from text
        if self.tool_call_format == "xml":
            tool_calls = extract_xml_fn_calls(text)
        else:
            tool_calls = extract_all_fn_calls(text)

        return ParsedLLMOutput(
            text=text,
            tool_calls=tool_calls,
            response_delta={
                "token_ids": new_token_ids,
                "logprobs": new_logprobs,
            },
            raw_output=llm_output,
            memory_update=extract_memory_update(text),
        )

    def append_response(
        self,
        state: AgentState,
        parsed: ParsedLLMOutput,
    ) -> None:
        """Append assistant response tokens with mask=1."""
        rs: TensorResponseState = state.response_state
        delta = parsed.response_delta
        new_token_ids = delta["token_ids"]
        new_logprobs = delta["logprobs"]

        rs.token_ids = torch.cat((rs.token_ids, new_token_ids))
        rs.logprobs = torch.cat((rs.logprobs, new_logprobs))
        rs.assistant_mask = torch.cat((rs.assistant_mask, torch.ones_like(new_token_ids)))
        rs.token_msg_idx = torch.cat(
            (rs.token_msg_idx, torch.full_like(new_token_ids, state.new_msg_idx))
        )

    def append_observation(
        self,
        state: AgentState,
        observation: str,
        role: str = "tool",
        name: Optional[str] = None,
        tool_call_id: Optional[str] = None,
    ) -> None:
        """Encode and append observation tokens with mask=0.

        Also appends the generation prompt (assistant prefix + think tags if applicable)
        to match what apply_chat_template(..., add_generation_prompt=True) produces.
        This ensures the tensor context is identical to a full re-encode.
        """
        rs: TensorResponseState = state.response_state

        new_msg = {"role": role, "content": observation}
        if name:
            new_msg["name"] = name

        formatted = format_message_to_append(self.tokenizer, state.messages, new_msg)

        # Append generation prompt (next assistant turn prefix)
        # This matches apply_chat_template(..., add_generation_prompt=True)
        gen_prompt = "<|im_start|>assistant\n"
        if not self._enable_thinking:
            # Qwen3: enable_thinking=False adds empty think block as prompt prefix
            gen_prompt += "<think>\n\n</think>\n\n"
        formatted += gen_prompt

        content_ids = self.tokenizer.encode(formatted, add_special_tokens=False)
        content_tensor = torch.tensor(content_ids, dtype=torch.long)

        rs.token_ids = torch.cat((rs.token_ids, content_tensor))
        rs.logprobs = torch.cat((rs.logprobs, torch.zeros(len(content_ids), dtype=torch.float)))
        rs.assistant_mask = torch.cat((rs.assistant_mask, torch.zeros(len(content_ids), dtype=torch.long)))
        rs.token_msg_idx = torch.cat(
            (rs.token_msg_idx, torch.full((len(content_ids),), state.new_msg_idx, dtype=torch.long))
        )

    def get_trajectory(
        self,
        state: AgentState,
        max_tokens: int = 0,
        max_seq_len: int = 0,
    ) -> Dict[str, Any]:
        """Build training-compatible tensor trajectory."""
        rs: TensorResponseState = state.response_state
        prompt_len = state.prompt_state.size(0)

        input_ids = torch.cat((state.prompt_state, rs.token_ids))
        attention_mask = torch.ones_like(input_ids)
        all_logprobs = torch.cat((torch.zeros(prompt_len, dtype=torch.float), rs.logprobs))
        all_mask = torch.cat((torch.zeros(prompt_len, dtype=torch.long), rs.assistant_mask))
        all_msg_idx = torch.cat((torch.full((prompt_len,), -1, dtype=torch.long), rs.token_msg_idx))

        # Export must never repair a malformed sampling record with zero padding.
        seq_len = input_ids.numel()
        if any(t.numel() != seq_len for t in (all_logprobs, all_mask, all_msg_idx)):
            raise ValueError("Agent trajectory IDs, logprobs, masks and message indices are misaligned")

        # Truncate if needed
        trunc = 0
        if max_tokens:
            trunc = max(trunc, rs.token_ids.size(0) - max_tokens)
        if max_seq_len:
            trunc = max(trunc, input_ids.size(0) - max_seq_len)
        trunc = max(0, min(trunc, input_ids.size(0) - 1))

        if trunc > 0:
            input_ids = input_ids[:-trunc]
            attention_mask = attention_mask[:-trunc]
            all_logprobs = all_logprobs[:-trunc]
            all_mask = all_mask[:-trunc]
            all_msg_idx = all_msg_idx[:-trunc]

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "logprobs": all_logprobs,
            "assistant_mask": all_mask,
            "token_msg_idx": all_msg_idx,
            "msg_idxes": all_msg_idx,
            "messages": state.messages,
            "turn_counts": state.turn_count,
            "is_finish": state.completed,
        }

    def is_exceeded_max_token(
        self,
        state: AgentState,
        max_tokens: int,
        max_seq_len: int,
    ) -> bool:
        """Check if tensor token limits exceeded."""
        rs: TensorResponseState = state.response_state
        num_new = rs.token_ids.size(0)
        if num_new >= max_tokens:
            return True
        if state.prompt_state.size(0) + num_new >= max_seq_len:
            return True
        return False
