from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

from strands import Agent
from strands.hooks import AfterInvocationEvent
from strands.tools.executors import SequentialToolExecutor
from strands_harness import create_harness

from strands_tool_graph import ToolGraphAdvisor

STATS_DIR = Path("/logs/agent")
STATS_FILE = "tool_graph.json"

_MANTLE_ROUTE_PREFIX = "openai."
_MANTLE_OPENAI_VENDOR_PREFIX = "openai.gpt"
_UNSUPPORTED_MARKERS = ("anthropic.claude-fable-", "amazon.hyrax")
_OFF_VALUES = ("0", "false", "off", "no")
_ADVICE_OPEN = "<tool_graph_advice>"
_MAX_RECORDED_FAILURES = 20


class MyAgent:
    def create_agent(self) -> Agent:
        task_workdir = os.environ.get("HARBOR_TASK_WORKDIR")
        if task_workdir:
            os.chdir(task_workdir)
        advisor = ToolGraphAdvisor() if tool_graph_on() else None
        agent = create_harness(**harness_kwargs(task_workdir, advisor))
        _record_stats(agent, advisor)
        return agent


def tool_graph_on() -> bool:
    return os.environ.get("TOOL_GRAPH", "1").strip().lower() not in _OFF_VALUES


def harness_kwargs(task_workdir: str | None, advisor: ToolGraphAdvisor | None) -> dict[str, Any]:
    effort = os.environ.get("HARBOR_REASONING_EFFORT")
    kwargs: dict[str, Any] = {
        "model": _model_string() if effort else _resolve_model(),
        "instructions": _task_instructions(task_workdir),
    }
    if effort:
        kwargs["effort"] = effort
    if os.environ.get("STRANDSHARNESS_SEQUENTIAL_TOOLS"):
        kwargs["tool_executor"] = SequentialToolExecutor()
    if advisor is not None:
        kwargs["plugins"] = [advisor]
    return kwargs


def _task_instructions(task_workdir: str | None) -> str | None:
    if not task_workdir:
        return None
    return (
        f"You are working inside a benchmark task container. The task root is {task_workdir}. "
        "Run `pwd` before acting, resolve task files relative to that root, and use absolute paths "
        "when writing or editing files."
    )


def _resolve_model() -> Any:
    model_id = _requested_model()
    if not model_id:
        return None
    if not model_id.startswith(_MANTLE_ROUTE_PREFIX):
        return model_id
    mantle_config: Any = {"region": os.environ.get("AWS_REGION", "us-east-1")}
    if "gpt-5" in model_id:
        from strands.models.openai_responses import OpenAIResponsesModel

        return OpenAIResponsesModel(model_id=model_id, bedrock_mantle_config=mantle_config)
    from strands.models.openai import OpenAIModel

    return OpenAIModel(model_id=_mantle_endpoint_model_id(model_id), bedrock_mantle_config=mantle_config)


def _mantle_endpoint_model_id(model_id: str) -> str:
    if model_id.startswith(_MANTLE_OPENAI_VENDOR_PREFIX):
        return model_id
    return model_id.removeprefix(_MANTLE_ROUTE_PREFIX)


def _model_string() -> str | None:
    model_id = _requested_model()
    if not model_id or "/" in model_id or not model_id.startswith(_MANTLE_ROUTE_PREFIX):
        return model_id
    return f"bedrock-mantle/{_mantle_endpoint_model_id(model_id)}"


def _requested_model() -> str | None:
    model_id = os.environ.get("STRANDS_MODEL")
    if model_id and any(marker in model_id for marker in _UNSUPPORTED_MARKERS):
        raise ValueError(f"this agent does not build {model_id}; Harbor's strandsharness agent does")
    return model_id


class _FailureLog(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)
        self.count = 0
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.count += 1
        if len(self.messages) < _MAX_RECORDED_FAILURES:
            self.messages.append(record.getMessage())


def _record_stats(agent: Agent, advisor: ToolGraphAdvisor | None) -> None:
    if not STATS_DIR.is_dir():
        return
    failures = _FailureLog()
    logging.getLogger("strands_tool_graph").addHandler(failures)

    def write(event: AfterInvocationEvent) -> None:
        (STATS_DIR / STATS_FILE).write_text(json.dumps(_stats(event.agent, advisor, failures), indent=2))

    agent.add_hook(write, AfterInvocationEvent)


def _stats(agent: Any, advisor: ToolGraphAdvisor | None, failures: _FailureLog) -> dict[str, Any]:
    graph = advisor.graph if advisor is not None else None
    return {
        "tool_graph": advisor is not None,
        "model": os.environ.get("STRANDS_MODEL"),
        "advised_model_calls": sum(
            block.get("text", "").lstrip().startswith(_ADVICE_OPEN)
            for message in agent.messages
            for block in message["content"]
        ),
        "advice_warnings": failures.count,
        "advice_warning_messages": failures.messages,
        "advisor_usage": advisor.usage if advisor is not None else None,
        "graph": None
        if graph is None
        else {"version": graph.version, "tools": len(graph.nodes), "edges": len(graph.edges)},
    }
