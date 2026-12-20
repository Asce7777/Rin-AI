"""Trusted plugins remain opt-in, atomic, and subject to tool argument checks."""
from types import SimpleNamespace

import pytest

from brains.chat import ChatCallers, ChatResult, ToolCallRequest
from contracts import IntentResult, RuntimeState, Transcript
from runtime.text_turn import _agent
from tools import plugins
from tools.executor import ToolExecutor
from tools.permissions import ToolPermissions
from tools.registry import ToolDefinition, ToolRegistry, ToolSchema


def _definition(name="extension", schema=None, handler=None, **flags):
    return ToolDefinition(
        schema=ToolSchema(name=name, description="Test extension", args_schema=schema or {"type": "object"}, **flags),
        handler=handler or (lambda args, ctx: {"ok": True}),
    )


def _executor(registry, tmp_path):
    return ToolExecutor(registry=registry, permissions=ToolPermissions(
        allowed_read_roots={tmp_path}, allowed_write_roots={tmp_path}, workspace_dir=tmp_path,
    ))


def test_broken_plugin_does_not_leak_partial_tools_or_block_next_plugin(monkeypatch):
    registry = ToolRegistry()
    registry.register(_definition("builtin"))

    def broken(staged):
        staged.register(_definition("partial"))
        raise RuntimeError("initialization failed")

    def working(staged):
        staged.register(_definition("complete"))

    modules = {"broken": SimpleNamespace(register=broken), "working": SimpleNamespace(register=working)}
    imports = []
    monkeypatch.setattr(plugins, "import_module", lambda name: imports.append(name) or modules[name])
    reports = plugins.load_tool_plugins(registry, ["broken:register", "working:register", "working:register"])

    assert [report["loaded"] for report in reports] == [False, True]
    assert set(registry.list()) == {"builtin", "complete"}
    assert registry.plugin_tool_names() == ("complete",)
    assert imports == ["broken", "working"]


@pytest.mark.parametrize("collision", ["builtin", "ask_expert"])
def test_plugin_collision_or_internal_expert_name_rejects_entire_batch(monkeypatch, collision):
    registry = ToolRegistry()
    original = _definition("builtin")
    registry.register(original)

    def register(staged):
        staged.register(_definition("otherwise_valid"))
        staged.register(_definition(collision))

    monkeypatch.setattr(plugins, "import_module", lambda name: SimpleNamespace(register=register))
    report = plugins.load_tool_plugins(registry, ["extension:register"])[0]

    assert report["loaded"] is False
    assert report["error"] == "ValueError"
    assert registry.list() == {"builtin": original}
    assert registry.plugin_tool_names() == ()


def test_malformed_specs_are_reported_without_imports_or_aborting(monkeypatch):
    imports = []
    monkeypatch.setattr(plugins, "import_module", lambda name: imports.append(name) or SimpleNamespace(register=lambda staged: None))
    reports = plugins.load_tool_plugins(ToolRegistry(), [[], {}, None, "../bad:register", "pkg:run()", "valid:register"])

    assert [report["loaded"] for report in reports] == [False] * 5 + [True]
    assert imports == ["valid"]


@pytest.mark.parametrize("entry", [None, 4, "not_callable"])
def test_noncallable_plugin_entry_point_is_rejected(monkeypatch, entry):
    monkeypatch.setattr(plugins, "import_module", lambda name: SimpleNamespace(register=entry))
    registry = ToolRegistry()
    assert not plugins.load_tool_plugins(registry, ["plugin:register"])[0]["loaded"]
    assert registry.list() == {}


@pytest.mark.parametrize("invalid", [
    {"properties": []}, {"properties": {"x": None}}, {"properties": {1: {}}},
    {"required": "x"}, {"required": [1]}, {"required": ["x", "x"]},
    {"items": []}, {"additionalProperties": "false"}, {"type": "typo"},
    {"properties": {"x": {"type": []}}}, {"enum": "x"}, {"enum": []},
    {"minimum": "0"}, {"maximum": True}, {"minimum": 2, "maximum": 1},
    {"minLength": -1}, {"maxItems": 1.5}, {"minItems": 2, "maxItems": 1},
    {"properties": {"x": {"pattern": "[0-9]+"}}}, {"anyOf": [{"type": "string"}]},
    {"minimum": float("nan")}, {"maximum": float("inf")},
])
def test_malformed_or_unsupported_schema_rejects_entire_registration(invalid):
    registry = ToolRegistry()
    with pytest.raises((ValueError, TypeError)):
        registry.register_many([
            _definition("valid"),
            _definition("invalid", schema={"type": "object", **invalid}),
        ], plugin=True)
    assert registry.list() == {}
    assert registry.plugin_tool_names() == ()


@pytest.mark.parametrize("definitions", [
    [_definition("same"), _definition("same")],
    [_definition("valid"), _definition("invalid", requires_confirmation="false")],
    [_definition("valid"), ToolDefinition(schema=None, handler=lambda args, ctx: None)],
])
def test_invalid_definition_batch_is_atomic(definitions):
    registry = ToolRegistry()
    with pytest.raises(ValueError):
        registry.register_many(definitions)
    assert registry.list() == {}


_NESTED_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["rows"],
    "properties": {"rows": {
        "type": "array", "minItems": 1, "maxItems": 2,
        "items": {
            "type": "object", "additionalProperties": False, "required": ["name", "count"],
            "properties": {
                "name": {"type": "string", "minLength": 2, "maxLength": 5},
                "count": {"type": "integer", "minimum": 1, "maximum": 3},
                "choice": {"enum": [1]},
                "maybe": {"type": ["string", "null"]},
            },
        },
    }},
}


@pytest.mark.parametrize("args,error", [
    ({}, "missing_required:rows"),
    ({"rows": []}, "invalid_length:rows"),
    ({"rows": [{}, {}, {}]}, "invalid_length:rows"),
    ({"rows": ["bad"]}, "invalid_type:rows[0]"),
    ({"rows": [{"name": "ok"}]}, "missing_required:rows[0].count"),
    ({"rows": [{"name": "x", "count": 1}]}, "invalid_length:rows[0].name"),
    ({"rows": [{"name": "toolong", "count": 1}]}, "invalid_length:rows[0].name"),
    ({"rows": [{"name": "ok", "count": 0}]}, "out_of_range:rows[0].count"),
    ({"rows": [{"name": "ok", "count": 4}]}, "out_of_range:rows[0].count"),
    ({"rows": [{"name": "ok", "count": True}]}, "invalid_type:rows[0].count"),
    ({"rows": [{"name": "ok", "count": 1, "choice": True}]}, "invalid_value:rows[0].choice"),
    ({"rows": [{"name": "ok", "count": 1, "extra": 2}]}, "unknown_argument:rows[0].extra"),
    ({"rows": [{"name": "ok", "count": 1, "maybe": 2}]}, "invalid_type:rows[0].maybe"),
])
def test_nested_arguments_rejected_before_handler(tmp_path, args, error):
    called = []
    registry = ToolRegistry()
    registry.register(_definition(schema=_NESTED_SCHEMA, handler=lambda args, ctx: called.append(args)))
    result = _executor(registry, tmp_path).execute("extension", args, user_prompt="test")
    assert not result.success
    assert result.error == error
    assert called == []


def test_valid_nested_arguments_and_union_types_reach_handler(tmp_path):
    called = []
    registry = ToolRegistry()
    registry.register(_definition(schema=_NESTED_SCHEMA, handler=lambda args, ctx: called.append(args)))
    args = {"rows": [{"name": "ok", "count": 1, "choice": 1, "maybe": None}, {"name": "fine", "count": 3, "maybe": "yes"}]}
    assert _executor(registry, tmp_path).execute("extension", args, user_prompt="test").success
    assert called == [args]


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
@pytest.mark.parametrize("schema", [{"type": "object"}, {"type": "object", "properties": {"free": True}}])
def test_nonfinite_untyped_nested_values_are_rejected(tmp_path, value, schema):
    registry = ToolRegistry()
    registry.register(_definition(schema=schema))
    result = _executor(registry, tmp_path).execute("extension", {"free": [{"nested": value}]}, user_prompt="test")
    assert not result.success
    assert result.error == "invalid_number:free[0].nested"


def test_cyclic_and_excessively_nested_arguments_return_errors(tmp_path):
    registry = ToolRegistry()
    registry.register(_definition())
    executor = _executor(registry, tmp_path)
    cyclic = {}
    cyclic["self"] = cyclic
    assert executor.execute("extension", cyclic, user_prompt="test").error == "args_not_json"
    nested = {}
    for _ in range(40):
        nested = {"nested": nested}
    assert executor.execute("extension", nested, user_prompt="test").error == "args_too_complex"


def test_boolean_child_schema_forbids_value_and_enum_distinguishes_nested_bool(tmp_path):
    registry = ToolRegistry()
    registry.register(_definition(schema={"type": "object", "properties": {
        "forbidden": False, "choice": {"enum": [{"items": [1]}]},
    }}))
    executor = _executor(registry, tmp_path)
    assert executor.execute("extension", {"forbidden": None}, user_prompt="test").error == "invalid_value:forbidden"
    assert executor.execute("extension", {"choice": {"items": [True]}}, user_prompt="test").error == "invalid_value:choice"
    assert executor.execute("extension", {"choice": {"items": [1]}}, user_prompt="test").success


class _Brain:
    def __init__(self, requested):
        self.results = [ChatResult(content="", tool_calls=[ToolCallRequest("plugin-call", requested, {"value": "hello"})]),
                        ChatResult(content="Finished.")]
        self.calls = []

    def __call__(self, messages, **kwargs):
        self.calls.append({"messages": list(messages), **kwargs})
        return self.results.pop(0)


def _native_turn(monkeypatch, executor, brain, *, allow=True, expert=None):
    monkeypatch.setattr(_agent, "style_extras", lambda text: ("", ""))
    monkeypatch.setattr(_agent, "get_recent_turns", lambda *args, **kwargs: [])
    state = RuntimeState(user_id="u-plugin", stt_mode="local", chat_mode="local", reminder_surface="discord:123")
    actions = []
    result = _agent.run_native_turn(
        chat_callers=ChatCallers(local=brain, openai=lambda *a, **kw: pytest.fail("Unexpected cloud call"), expert=expert),
        transcript=Transcript("plugin-trace", "use extension", "use extension"), intent_result=IntentResult("plugin-trace"),
        brain_knobs=SimpleNamespace(print_router_debug=False, fallback_to_cloud=False), state=state,
        context="", text_for_brain="use extension", trace_id="plugin-trace", tool_executor=executor,
        allow_tools=allow, on_sentence=None, speak=None, actions_executed=actions,
    )
    return result, state, actions


def test_only_opted_in_plugin_is_exposed_and_native_execution_has_user_context(monkeypatch, tmp_path):
    called = []
    registry = ToolRegistry()
    registry.register(_definition("hidden", handler=lambda args, ctx: pytest.fail("Hidden tool ran")))
    monkeypatch.setattr(plugins, "import_module", lambda name: SimpleNamespace(register=lambda staged: staged.register(
        _definition(handler=lambda args, ctx: called.append((args, ctx)) or {"result": "plugin result"}))))
    assert plugins.load_tool_plugins(registry, ["sample:register"])[0]["loaded"]
    executor = _executor(registry, tmp_path)
    assert executor.available_tool_names(("read_file", "read_file")) == ("read_file", "extension")
    brain = _Brain("extension")
    (draft, reply), state, actions = _native_turn(monkeypatch, executor, brain)

    assert reply == "Finished."
    assert {spec["function"]["name"] for spec in brain.calls[0]["tools"]} == {"extension"}
    assert len(called) == 1
    args, ctx = called[0]
    assert args == {"value": "hello"}
    assert (ctx.user_id, ctx.surface, ctx.trace_id) == (state.user_id, "discord:123", "plugin-trace")
    assert actions[0]["success"]
    assert "plugin result" in brain.calls[1]["messages"][-1]["content"]


@pytest.mark.parametrize("requested,allow,error", [("hidden", True, "unknown_tool"), ("extension", False, "restricted")])
def test_native_calls_cannot_bypass_visibility_or_speaker_permissions(monkeypatch, tmp_path, requested, allow, error):
    registry = ToolRegistry()
    handler = lambda args, ctx: pytest.fail("Unauthorized tool ran")
    registry.register(_definition("hidden", handler=handler))
    registry.register_many([_definition(handler=handler)], plugin=True)
    brain = _Brain(requested)
    expert = SimpleNamespace(available=lambda: True, ask=lambda *a, **kw: pytest.fail("Expert unexpectedly called"))
    _, _, actions = _native_turn(monkeypatch, _executor(registry, tmp_path), brain, allow=allow, expert=expert)
    assert actions[0]["error"] == error
    names = {spec["function"]["name"] for spec in brain.calls[0]["tools"]}
    assert "hidden" not in names
    assert ("extension" in names) is allow


def test_extension_confirmation_flag_stages_without_running(monkeypatch, tmp_path):
    registry = ToolRegistry()
    registry.register_many([_definition(requires_confirmation=True, side_effects=True,
        handler=lambda args, ctx: pytest.fail("Unconfirmed tool ran"))], plugin=True)
    (_, reply), state, actions = _native_turn(monkeypatch, _executor(registry, tmp_path), _Brain("extension"))
    assert state.pending_tool_call is not None
    assert state.pending_tool_call["name"] == "extension"
    assert reply
    assert not actions
