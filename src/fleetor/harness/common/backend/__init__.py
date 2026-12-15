"""Backend package for BranchHarness LLM I/O strategies.

Provides pluggable backends that handle all LLM-specific operations:
- VLLMTensorBackend: Token-level tensors for ARES training
- ChatAPIBackend: Pure message-level for LiteLLM/OpenAI debugging
- VLLMAPIBackend: Text-level for vLLM /completions API debugging
"""

from fleetor.harness.common.backend.base import AgentState, LLMBackend, ParsedLLMOutput

__all__ = [
    "AgentState",
    "LLMBackend",
    "ParsedLLMOutput",
    "create_backend",
]


def create_backend(
    backend_type: str = "vllm_tensor",
    tokenizer=None,
    model: str = "",
    base_url: str = "",
    **kwargs,
) -> LLMBackend:
    """Factory method to create the appropriate backend.

    Args:
        backend_type: One of "vllm_tensor", "chat_api", "vllm_api"
        tokenizer: HuggingFace tokenizer (required for vllm_tensor and vllm_api)
        model: Model name for API backends
        base_url: API endpoint URL for API backends
        **kwargs: Additional backend-specific options

    Returns:
        LLMBackend instance
    """
    if backend_type == "vllm_tensor":
        from fleetor.harness.common.backend.vllm_tensor import VLLMTensorBackend
        return VLLMTensorBackend(
            tokenizer=tokenizer,
            # Default xml: fleetor's R2E-Gym SWE prompt teaches the <function=...>
            # XML action format, so the tensor parser must match it. Pass "native"
            # explicitly for a JSON-teaching prompt (e.g. longcat/hermes).
            tool_call_format=kwargs.get("tool_call_format", "xml"),
        )

    elif backend_type == "chat_api":
        from fleetor.harness.common.backend.chat_api import ChatAPIBackend
        return ChatAPIBackend(
            model=model or "openai/qwen-72b",
            base_url=base_url or None,
            enable_xml_tool_fallback=kwargs.get("enable_xml_tool_fallback", False),
            tool_call_format=kwargs.get("tool_call_format", "native"),
        )

    elif backend_type == "vllm_api":
        from fleetor.harness.common.backend.vllm_api import VLLMAPIBackend
        return VLLMAPIBackend(
            tokenizer=tokenizer,
            model=model or "qwen-72b",
            base_url=base_url or "http://localhost:8000/v1",
            tool_call_format=kwargs.get("tool_call_format", "xml"),
        )

    else:
        raise ValueError(
            f"Unknown backend_type: '{backend_type}'. "
            f"Supported: 'vllm_tensor', 'chat_api', 'vllm_api'"
        )
