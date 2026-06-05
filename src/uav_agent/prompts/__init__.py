"""
Agent Prompts

所有 LLM 调用的 Prompt 模板。
每个 prompt 对应一个 ReAct 步骤。
"""
from .system_prompt import UAV_SYSTEM_PROMPT
from .intent_prompt import INTENT_EXTRACTION_PROMPT
from .task_decomp_prompt import TASK_DECOMPOSITION_PROMPT
from .tool_verify_prompt import TOOL_VERIFICATION_PROMPT
from .command_gen_prompt import COMMAND_GENERATION_PROMPT

__all__ = [
    "UAV_SYSTEM_PROMPT",
    "INTENT_EXTRACTION_PROMPT",
    "TASK_DECOMPOSITION_PROMPT",
    "TOOL_VERIFICATION_PROMPT",
    "COMMAND_GENERATION_PROMPT",
]
