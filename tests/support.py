from __future__ import annotations

import copy
import itertools
import json
from collections.abc import AsyncGenerator, Callable, Iterable, Mapping
from typing import Any, Literal

from pydantic import BaseModel
from strands.models import Model
from strands.tools.tools import PythonAgentTool
from strands.types.content import Message, Messages
from strands.types.tools import ToolSpec

from strands_tool_graph import EdgeEvidence, ToolEdge, ToolGraph
from strands_tool_graph._builder import node_from_spec
from strands_tool_graph._prompts import CandidateScore, GoalSelection, GraphAdvice, ToolDependencies, ToolDependency

Plan = Callable[[Messages, list[str]], Message]
Answer = Callable[[str], BaseModel]

_ids = itertools.count(1)


def text_message(text: str) -> Message:
    return {"role": "assistant", "content": [{"text": text}]}


def call_message(*calls: tuple[str, Mapping[str, Any]]) -> Message:
    return {
        "role": "assistant",
        "content": [
            {"toolUse": {"toolUseId": f"call-{next(_ids)}", "name": name, "input": dict(arguments)}}
            for name, arguments in calls
        ],
    }


def tool_turn(
    name: str, arguments: Mapping[str, Any], result: Any, status: Literal["success", "error"] = "success"
) -> list[Message]:
    tool_use_id = f"call-{next(_ids)}"
    return [
        {
            "role": "assistant",
            "content": [{"toolUse": {"toolUseId": tool_use_id, "name": name, "input": dict(arguments)}}],
        },
        {
            "role": "user",
            "content": [{"toolResult": {"toolUseId": tool_use_id, "status": status, "content": [{"json": result}]}}],
        },
    ]


class ScriptedModel(Model):
    def __init__(
        self,
        plan: Plan | None = None,
        answers: Mapping[str, Answer] | None = None,
        tokens: int = 10,
    ) -> None:
        self.plan = plan or (lambda messages, tools: text_message("done"))
        self.answers = dict(answers or {})
        self.tokens = tokens
        self.stream_calls: list[dict[str, Any]] = []
        self.structured_calls: list[dict[str, Any]] = []
        self.config: dict[str, Any] = {"model_id": "scripted"}

    def update_config(self, **model_config: Any) -> None:
        self.config.update(model_config)

    def get_config(self) -> Any:
        return self.config

    def calls_for(self, output_type: str) -> list[dict[str, Any]]:
        return [call for call in self.structured_calls if call["type"] == output_type]

    async def structured_output(
        self, output_model: type[BaseModel], prompt: Messages, system_prompt: str | None = None, **kwargs: Any
    ) -> AsyncGenerator[Any, None]:
        raise NotImplementedError("ScriptedModel answers structured output through its tool")
        yield

    async def stream(
        self,
        messages: Messages,
        tool_specs: list[Any] | None = None,
        system_prompt: str | None = None,
        tool_choice: Any | None = None,
        *,
        system_prompt_content: Any = None,
        **kwargs: Any,
    ) -> AsyncGenerator[Any, None]:
        tools = [spec["name"] for spec in tool_specs or []]
        answer_type = next((name for name in tools if name in self.answers), None)
        if answer_type is None:
            self.stream_calls.append(
                {"messages": copy.deepcopy(messages), "tools": tools, "system_prompt": system_prompt}
            )
            message = self.plan(messages, tools)
        else:
            text = "\n".join(block.get("text", "") for item in messages for block in item["content"])
            self.structured_calls.append({"type": answer_type, "prompt": text, "system_prompt": system_prompt})
            answer = self.answers[answer_type](text)
            message = call_message((answer_type, answer.model_dump()))
        for event in _events(message, self._usage()):
            yield event

    def _usage(self) -> dict[str, int]:
        return {"inputTokens": self.tokens, "outputTokens": 1, "totalTokens": self.tokens + 1}


def _events(message: Message, usage: Mapping[str, int]) -> Iterable[dict[str, Any]]:
    stop_reason = "end_turn"
    yield {"messageStart": {"role": "assistant"}}
    for block in message["content"]:
        if "text" in block:
            yield {"contentBlockStart": {"start": {}}}
            yield {"contentBlockDelta": {"delta": {"text": block["text"]}}}
            yield {"contentBlockStop": {}}
        if "toolUse" in block:
            stop_reason = "tool_use"
            tool_use = block["toolUse"]
            yield {
                "contentBlockStart": {
                    "start": {"toolUse": {"name": tool_use["name"], "toolUseId": tool_use["toolUseId"]}}
                }
            }
            yield {"contentBlockDelta": {"delta": {"toolUse": {"input": json.dumps(tool_use["input"])}}}}
            yield {"contentBlockStop": {}}
    yield {"messageStop": {"stopReason": stop_reason}}
    yield {"metadata": {"usage": dict(usage), "metrics": {"latencyMs": 0}}}


def make_tool(
    name: str,
    description: str,
    inputs: Mapping[str, str],
    *,
    optional: Iterable[str] = (),
    outputs: Mapping[str, str] | None = None,
    result: Mapping[str, Any] | None = None,
) -> PythonAgentTool:
    spec: ToolSpec = {
        "name": name,
        "description": description,
        "inputSchema": {
            "json": {
                "type": "object",
                "properties": {field: {"type": kind, "description": f"The {field}."} for field, kind in inputs.items()},
                "required": [field for field in inputs if field not in set(optional)],
            }
        },
    }
    if outputs is not None:
        spec["outputSchema"] = {
            "json": {"type": "object", "properties": {field: {"type": kind} for field, kind in outputs.items()}}
        }

    def run(tool_use: Any, **_: Any) -> Any:
        return {"toolUseId": tool_use["toolUseId"], "status": "success", "content": [{"json": dict(result or {})}]}

    run.__name__ = name
    return PythonAgentTool(name, spec, run)


def shop_tools() -> list[PythonAgentTool]:
    return [
        make_tool("find_user", "Find a customer by email.", {"email": "string"}, result={"user_id": "u-1"}),
        make_tool("list_orders", "List the orders of a customer.", {"user_id": "string"}, result={"order_id": "o-7"}),
        make_tool(
            "refund_order",
            "Refund an order.",
            {"order_id": "string", "reason": "string"},
            result={"refunded": True},
        ),
        make_tool("get_weather", "Get the weather forecast for a city.", {"city": "string"}, result={"sky": "sun"}),
    ]


def edge(source: str, target: str, supplies: str, weight: float) -> ToolEdge:
    return ToolEdge(
        source=source,
        target=target,
        supplies=(supplies,),
        weight=weight,
        evidence=(EdgeEvidence("model", weight, {"input": supplies}),),
    )


def shop_graph(find_to_list: float = 0.9, list_to_refund: float = 0.8) -> ToolGraph:
    nodes = {tool.tool_name: node_from_spec(tool.tool_spec) for tool in shop_tools()}
    return ToolGraph(
        nodes=nodes,
        edges=(
            edge("find_user", "list_orders", "user_id", find_to_list),
            edge("list_orders", "refund_order", "order_id", list_to_refund),
        ),
    )


ASK = "Please refund my order. My email is ana@shop.test. The reason is damage."
ADVICE_TAG = "<tool_graph_advice>"


def finds_user_then_finishes(messages, tools):
    has_result = any("toolResult" in block for message in messages for block in message["content"])
    return text_message("done") if has_result else call_message(("find_user", {"email": "ana@shop.test"}))


def answers(goals=("refund_order",), score=8):
    return {
        "GoalSelection": lambda prompt: GoalSelection(goals=list(goals)),
        "CandidateScore": lambda prompt: CandidateScore(score=score, reason="It finds the user id."),
        "GraphAdvice": lambda prompt: GraphAdvice(feedback="Find the user first.", recommended_action="find_user"),
    }


SHOP_DEPENDENCIES = {
    "find_user": ("find_user", "list_orders", "user_id"),
    "list_orders": ("list_orders", "refund_order", "order_id"),
}


def shop_dependencies(prompt):
    focus = prompt.split("Focus tool:\n- ", 1)[1].split(":", 1)[0]
    if focus not in SHOP_DEPENDENCIES:
        return ToolDependencies(dependencies=[])
    source, target, field = SHOP_DEPENDENCIES[focus]
    found = ToolDependency(source=source, target=target, input=field, output=field, confidence=0.9, probe_query="q")
    return ToolDependencies(dependencies=[found])


def focuses(model):
    return [
        call["prompt"].split("Focus tool:\n- ", 1)[1].split(":", 1)[0] for call in model.calls_for("ToolDependencies")
    ]


def advised(call):
    last = call["messages"][-1]
    return [block["text"] for block in last["content"] if ADVICE_TAG in block.get("text", "")]
