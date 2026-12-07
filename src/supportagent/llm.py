import json
import re
from typing import Protocol

from tau2.data_model.message import AssistantMessage, Message
from tau2.environment.tool import Tool
from tau2.utils.llm_utils import generate


class LLM(Protocol):
    def __call__(
        self, messages: list[Message], tools: list[Tool] | None = None, call_name: str = ""
    ) -> AssistantMessage: ...


class TauLLM:
    """Calls a model through tau2's LiteLLM wrapper, so cost and token usage
    are recorded the same way as tau2's own agents.

    llm_args is kept by reference: tau2 sets a per-trial seed on the agent's
    dict, and that has to reach every call.
    """

    def __init__(self, model: str, llm_args: dict):
        self.model = model
        self.llm_args = llm_args

    def __call__(self, messages, tools=None, call_name=""):
        return generate(
            model=self.model,
            messages=messages,
            tools=tools or None,
            call_name=call_name or None,
            **self.llm_args,
        )


def parse_json(text: str | None) -> dict | None:
    """Pull the first JSON object out of a model reply. None if there isn't one."""
    if not text:
        return None
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        value = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None
