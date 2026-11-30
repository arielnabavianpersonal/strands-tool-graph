import json

import pytest
from strands.tools.executors import SequentialToolExecutor

import harbor_agent
from tests.support import (
    ASK,
    ScriptedModel,
    advised,
    answers,
    finds_user_then_finishes,
    shop_dependencies,
    shop_tools,
)


@pytest.fixture
def trial(tmp_path, monkeypatch):
    logs = tmp_path / "logs"
    logs.mkdir()
    workdir = tmp_path / "task"
    workdir.mkdir()
    model = ScriptedModel(plan=finds_user_then_finishes, answers={**answers(), "ToolDependencies": shop_dependencies})
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HARBOR_TASK_WORKDIR", str(workdir))
    monkeypatch.setenv("STRANDSHARNESS_SEQUENTIAL_TOOLS", "1")
    monkeypatch.setenv("STRANDS_MODEL", "scripted")
    monkeypatch.delenv("HARBOR_REASONING_EFFORT", raising=False)
    monkeypatch.setattr(harbor_agent, "STATS_DIR", logs)
    monkeypatch.setattr(harbor_agent, "_resolve_model", lambda: model)
    return model, logs


async def run_trial():
    agent = harbor_agent.MyAgent().create_agent()
    agent.tool_registry.process_tools(shop_tools())
    await agent.invoke_async(ASK)
    return agent


@pytest.mark.parametrize(("value", "on"), [(None, True), ("1", True), ("0", False), ("off", False)])
def test_tool_graph_is_on_unless_the_run_turns_it_off(monkeypatch, value, on):
    if value is None:
        monkeypatch.delenv("TOOL_GRAPH", raising=False)
    else:
        monkeypatch.setenv("TOOL_GRAPH", value)

    assert harbor_agent.tool_graph_on() is on


async def test_the_tool_graph_arm_advises_and_records_its_stats(trial, monkeypatch):
    model, logs = trial
    monkeypatch.delenv("TOOL_GRAPH", raising=False)

    agent = await run_trial()

    assert isinstance(agent.tool_executor, SequentialToolExecutor)
    assert len([call for call in model.stream_calls if advised(call)]) == 2
    stats = json.loads((logs / harbor_agent.STATS_FILE).read_text())
    assert stats["tool_graph"] is True
    assert stats["advised_model_calls"] == 2
    assert stats["advice_warnings"] == 0
    assert stats["graph"]["tools"] == len(agent.tool_registry.registry)
    assert stats["advisor_usage"]["totalTokens"] > 0


async def test_the_baseline_arm_runs_the_same_agent_without_advice(trial, monkeypatch):
    model, logs = trial
    monkeypatch.setenv("TOOL_GRAPH", "0")

    agent = await run_trial()

    assert isinstance(agent.tool_executor, SequentialToolExecutor)
    assert not any(advised(call) for call in model.stream_calls)
    assert model.structured_calls == []
    stats = json.loads((logs / harbor_agent.STATS_FILE).read_text())
    assert stats == {
        "tool_graph": False,
        "model": "scripted",
        "advised_model_calls": 0,
        "advice_warnings": 0,
        "advice_warning_messages": [],
        "advisor_usage": None,
        "graph": None,
    }


def test_refuses_a_model_that_needs_harbor_s_own_agent(monkeypatch):
    monkeypatch.setenv("STRANDS_MODEL", "global.anthropic.claude-fable-5-2")

    with pytest.raises(ValueError, match="strandsharness"):
        harbor_agent._resolve_model()


def test_gpt_models_run_on_mantle_chat_completions(monkeypatch):
    monkeypatch.setenv("STRANDS_MODEL", "openai.gpt-6-astra")
    monkeypatch.setenv("AWS_REGION", "us-east-1")

    model = harbor_agent._resolve_model()

    assert type(model).__name__ == "OpenAIModel"
    assert model.get_config()["model_id"] == "openai.gpt-6-astra"
