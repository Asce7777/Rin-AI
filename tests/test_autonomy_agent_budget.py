import json

from brains.chat import ChatResult, ToolCallRequest
from runtime.text_turn._agent import format_tool_result, task_step_budget
from tools.executor import ToolResult
from tools.registry import ToolDefinition, ToolSchema
from test_agent_turn import FakeBrain, _executor, _turn


def task_executor(tmp_path):
    executor = _executor(tmp_path)
    executor._registry.register_many([
        ToolDefinition(schema=ToolSchema(name="job_application_status", description="Read test status",
                       args_schema={"type": "object", "properties": {"offset": {"type": "integer"}}}),
                       handler=lambda args, ctx: {"content": "Synthetic facts", "offset": args["offset"]})
    ], plugin=True)
    return executor


def test_application_turn_can_finish_after_evidence_gathering(tmp_path, monkeypatch):
    monkeypatch.setattr("config.AUTOMATION_AGENT_MAX_STEPS", 8)
    executor = task_executor(tmp_path)
    brain = FakeBrain(*[
        ChatResult(content="", tool_calls=[ToolCallRequest(str(n), "job_application_status", {"offset": n})])
        for n in range(5)
    ], ChatResult(content="Prepared the evidence; no application was submitted."))
    result, _, _ = _turn(tmp_path, text="Prepare my job application", brain=brain,
                         tool_executor=executor, allow_tools=True)
    assert len(brain.calls) == 6
    assert "no application was submitted" in result.reply


def test_ordinary_chat_and_missing_permissions_keep_original_budget(tmp_path, monkeypatch):
    monkeypatch.setattr("config.AUTOMATION_AGENT_MAX_STEPS", 8)
    executor = task_executor(tmp_path)
    assert task_step_budget("Hello", executor, True, 4) == 4
    assert task_step_budget("Prepare my job application", executor, False, 4) == 4
    assert task_step_budget("Prepare my job application", _executor(tmp_path), True, 4) == 4
    assert task_step_budget("Prepare my job application", executor, True, 4) == 8


def test_every_tool_result_shares_one_bounded_envelope():
    normal = format_tool_result(ToolResult(tool_name="read_file", success=True, data={"x": "x" * 9000}))
    assert len(normal) <= 4000
    large = format_tool_result(ToolResult(tool_name="job_application_status", success=True,
                                          data={"content": "x" * 9000}, summary="Status read"))
    assert len(large) <= 4000
    assert "shortened" in large
    small = format_tool_result(ToolResult(tool_name="job_application_status", success=True,
                                          data={"sent": 1}, summary="1 sent."))
    assert small.startswith("1 sent.") and json.loads(small.split("\n", 1)[1]) == {"sent": 1}


def test_job_tools_expand_only_explicit_task_budget(tmp_path, monkeypatch):
    from tools.jobs import register_job_tools
    monkeypatch.setattr("config.AUTOMATION_AGENT_MAX_STEPS", 8)
    executor = _executor(tmp_path)
    register_job_tools(executor._registry, root=tmp_path, enabled=True)
    assert task_step_budget("Apply to this Northrop posting", executor, True, 4) == 8
    assert task_step_budget("How are my job applications going?", executor, True, 4) == 8
    assert task_step_budget("Find Lockheed systems roles", executor, True, 4) == 8
    assert task_step_budget("Apply to this Northrop posting", executor, False, 4) == 4
    assert task_step_budget("How are you?", executor, True, 4) == 4
    assert task_step_budget("LM status", executor, True, 4) == 4
