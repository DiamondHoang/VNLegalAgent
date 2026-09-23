"""Shared LangChain/LangGraph runtime for tool-calling agents."""

from collections.abc import Sequence
from typing import TypeVar, cast

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool
from pydantic import BaseModel


OutputT = TypeVar("OutputT", bound=BaseModel)


class ToolCallingAgent:
    """Run one constrained agent with only its explicitly supplied tools."""

    def __init__(self, model: BaseChatModel, *, system_prompt: str) -> None:
        self._model = model
        self._system_prompt = system_prompt

    async def run(
        self,
        user_message: str,
        *,
        tools: Sequence[BaseTool],
        output_model: type[OutputT],
    ) -> OutputT:
        graph = create_agent(
            model=self._model,
            tools=list(tools),
            system_prompt=self._system_prompt,
            response_format=output_model,
        )
        state = await graph.ainvoke(
            {"messages": [{"role": "user", "content": user_message}]}
        )
        return cast(OutputT, state["structured_response"])
