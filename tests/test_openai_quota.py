"""Cloud failures use mocked clients; never contact an API or load credentials."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import brains.openai_brain as cloud
from brains.expert import ExpertCaller


class ProviderError(Exception):
    def __init__(self, message="provider error", *, status=429, code=None, error_type=None, body=None):
        super().__init__(message)
        self.status_code = status
        self.code = code
        self.type = error_type
        self.body = body


class FakeStream:
    def __init__(self, events=(), error=None):
        self.events = events
        self.error = error
        self.close = Mock()

    def __iter__(self):
        yield from self.events
        if self.error:
            raise self.error


@pytest.fixture
def api(monkeypatch):
    client = Mock()
    client.responses.create.return_value = SimpleNamespace(output_text="answer", output=[])
    client.chat.completions.create.return_value = FakeStream()
    factory = Mock(return_value=client)
    clock = [100.0]
    monkeypatch.setattr(cloud, "OpenAI", factory)
    monkeypatch.setattr(cloud, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(cloud, "_quota_pauses", {})
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-one-not-a-real-credential")
    for name in ("OPENAI_BASE_URL", "OPENAI_ORG_ID", "OPENAI_PROJECT_ID"):
        monkeypatch.delenv(name, raising=False)
    return SimpleNamespace(client=client, factory=factory, clock=clock)


ENTRYPOINTS = {
    "chat": lambda: cloud.chat(cloud.OpenAIChatConfig("test-model"), "hello", "system"),
    "ask": lambda: cloud.ask("test-model", "system", "hello", timeout_s=12.0),
    "stream": lambda: cloud.chat_stream(cloud.OpenAIChatConfig("test-model"), "hello", "system", timeout_s=12.0),
    "native": lambda: cloud.chat_messages(cloud.OpenAIChatConfig("test-model"), [{"role": "user", "content": "hello"}], timeout_s=12.0),
}


def _quota_error(code="credit_balance_exhausted"):
    return ProviderError(code=code, error_type="insufficient_quota")


@pytest.mark.parametrize("entrypoint", list(ENTRYPOINTS))
def test_every_entrypoint_disables_sdk_retries_and_closes_client(api, entrypoint):
    if entrypoint == "stream":
        api.client.responses.create.return_value = FakeStream([
            SimpleNamespace(type="response.output_text.delta", delta="Hello."),
            SimpleNamespace(type="response.completed"),
        ])
    ENTRYPOINTS[entrypoint]()
    options = api.factory.call_args.kwargs
    assert options["max_retries"] == 0
    assert options["timeout"] == (60.0 if entrypoint == "chat" else 12.0)
    api.client.close.assert_called_once()


@pytest.mark.parametrize("entrypoint", list(ENTRYPOINTS))
def test_quota_from_any_entrypoint_pauses_all_other_cloud_calls(api, entrypoint):
    endpoint = api.client.chat.completions.create if entrypoint == "native" else api.client.responses.create
    endpoint.side_effect = _quota_error()
    with pytest.raises(cloud.OpenAIQuotaUnavailable, match="credits are exhausted"):
        ENTRYPOINTS[entrypoint]()
    assert not cloud.is_ready()
    assert "credits are exhausted" in cloud.unavailable_reason()
    assert "OPENAI_API_KEY" not in cloud.unavailable_reason()
    for call in ENTRYPOINTS.values():
        with pytest.raises(cloud.OpenAIQuotaUnavailable, match="requests paused"):
            call()
    assert api.factory.call_count == 1
    assert endpoint.call_count == 1
    assert "test-key-one" not in repr(cloud._quota_pauses)


@pytest.mark.parametrize("code", [
    "insufficient_quota", "credit_balance_exhausted", "organization_spend_limit_exceeded",
    "project_spend_limit_exceeded", "organization_usage_limit_exceeded", "billing_hard_limit_reached",
])
def test_structured_billing_codes_are_detected_without_matching_error_prose(api, code):
    api.client.responses.create.side_effect = ProviderError(body={"error": {"code": code}})
    with pytest.raises(cloud.OpenAIQuotaUnavailable) as caught:
        ENTRYPOINTS["chat"]()
    assert caught.value.code == code
    assert not cloud.is_ready()


@pytest.mark.parametrize("status,code,error_type", [
    (429, "rate_limit_exceeded", "rate_limit_error"),
    (429, "slow_down", "rate_limit_error"),
    (500, "server_error", "server_error"),
    (401, "invalid_api_key", "authentication_error"),
])
def test_transient_limits_and_other_errors_do_not_trip_billing_cooldown(api, status, code, error_type):
    # The prose deliberately contains "quota"; only structured billing fields count.
    error = ProviderError("request/token quota reached", status=status, code=code, error_type=error_type)
    api.client.responses.create.side_effect = error
    with pytest.raises(ProviderError):
        ENTRYPOINTS["chat"]()
    assert cloud.is_ready() and cloud.unavailable_reason() is None
    assert not cloud._quota_pauses
    assert api.client.responses.create.call_count == 1


def test_updated_credentials_bypass_old_cooldown_and_old_key_stays_paused(api, monkeypatch):
    api.client.responses.create.side_effect = _quota_error()
    with pytest.raises(cloud.OpenAIQuotaUnavailable):
        ENTRYPOINTS["chat"]()
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-two-not-a-real-credential")
    api.client.responses.create.side_effect = None
    assert cloud.is_ready()
    assert ENTRYPOINTS["chat"]() == "answer"
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-one-not-a-real-credential")
    assert not cloud.is_ready()
    assert api.factory.call_count == 2


def test_updated_project_and_expired_cooldown_allow_recovery(api, monkeypatch):
    api.client.responses.create.side_effect = _quota_error("project_spend_limit_exceeded")
    with pytest.raises(cloud.OpenAIQuotaUnavailable):
        ENTRYPOINTS["chat"]()
    monkeypatch.setenv("OPENAI_PROJECT_ID", "different-project")
    assert cloud.is_ready()
    monkeypatch.delenv("OPENAI_PROJECT_ID")
    assert not cloud.is_ready()
    api.clock[0] += cloud._QUOTA_COOLDOWN_SECONDS + 1
    api.client.responses.create.side_effect = None
    assert cloud.is_ready()
    assert ENTRYPOINTS["chat"]() == "answer"


@pytest.mark.parametrize("entrypoint", ["stream", "native"])
def test_quota_during_stream_iteration_closes_stream_and_opens_cooldown(api, entrypoint):
    stream = FakeStream(error=_quota_error())
    endpoint = api.client.chat.completions.create if entrypoint == "native" else api.client.responses.create
    endpoint.return_value = stream
    with pytest.raises(cloud.OpenAIQuotaUnavailable):
        ENTRYPOINTS[entrypoint]()
    stream.close.assert_called_once()
    api.client.close.assert_called_once()
    assert not cloud.is_ready()


@pytest.mark.parametrize("event_type", ["error", "response.failed"])
def test_responses_failure_event_is_not_silently_returned_as_success(api, event_type):
    failure = SimpleNamespace(code="credit_balance_exhausted", message="provider details")
    event = (SimpleNamespace(type="error", code=failure.code, message=failure.message) if event_type == "error"
             else SimpleNamespace(type="response.failed", response=SimpleNamespace(error=failure)))
    stream = FakeStream([event])
    api.client.responses.create.return_value = stream
    with pytest.raises(cloud.OpenAIQuotaUnavailable):
        ENTRYPOINTS["stream"]()
    stream.close.assert_called_once()


def test_failed_nonstream_response_uses_the_same_guard(api):
    api.client.responses.create.return_value = SimpleNamespace(
        status="failed", error=SimpleNamespace(code="insufficient_quota", message="billing"),
    )
    with pytest.raises(cloud.OpenAIQuotaUnavailable):
        ENTRYPOINTS["ask"]()
    assert not cloud.is_ready()


def test_reasoning_compatibility_retry_does_not_repeat_quota_failure(api):
    api.client.responses.create.side_effect = [
        ProviderError("reasoning is unsupported", status=400), _quota_error(),
    ]
    with pytest.raises(cloud.OpenAIQuotaUnavailable):
        cloud.ask("test-model", "system", "hello", reasoning_effort="high")
    assert api.client.responses.create.call_count == 2
    assert "reasoning" in api.client.responses.create.call_args_list[0].kwargs
    assert "reasoning" not in api.client.responses.create.call_args_list[1].kwargs


def test_optional_package_and_missing_key_remain_clear_and_make_no_client(api, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY")
    assert not cloud.is_ready() and "OPENAI_API_KEY is not set" in cloud.unavailable_reason()
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY is not set"):
        ENTRYPOINTS["chat"]()
    monkeypatch.setattr(cloud, "OpenAI", None)
    assert not cloud.is_ready() and "package not installed" in cloud.unavailable_reason()
    with pytest.raises(RuntimeError, match="package not installed"):
        ENTRYPOINTS["ask"]()
    api.factory.assert_not_called()


def test_provider_error_cannot_echo_credential(api):
    api.client.responses.create.side_effect = ProviderError(
        "invalid credential test-key-one-not-a-real-credential", status=401,
    )
    with pytest.raises(RuntimeError, match="redacted") as caught:
        ENTRYPOINTS["chat"]()
    assert "test-key-one" not in str(caught.value)
    assert caught.value.__suppress_context__


def test_expert_uses_shared_cooldown_and_recovers_immediately_with_new_key(api, monkeypatch):
    expert = ExpertCaller(backend="auto", cloud_ask=lambda prompt: ENTRYPOINTS["ask"](), cloud_label="cloud",
                          local_ask=lambda prompt: "local answer", local_label="local")
    api.client.responses.create.side_effect = _quota_error()
    assert expert.ask("hello") == ("local answer", "local")
    assert expert.ask("again") == ("local answer", "local")
    assert api.factory.call_count == 1
    monkeypatch.setenv("OPENAI_API_KEY", "test-new-key")
    api.client.responses.create.side_effect = None
    assert expert.ask("try repaired credentials") == ("answer", "cloud")


def test_orchestrator_reports_quota_instead_of_missing_credentials(api, monkeypatch):
    import brains.orchestrator as orchestrator

    monkeypatch.setattr(orchestrator, "build_expert_caller", lambda **k: None)
    api.client.responses.create.side_effect = _quota_error()
    with pytest.raises(cloud.OpenAIQuotaUnavailable):
        ENTRYPOINTS["chat"]()
    knobs = orchestrator.BrainKnobs(
        force_openai_words=(), local_max_chars=100, ollama_host="http://unused", local_model_name="unused",
        ollama_auto_start=False, ollama_auto_pull=False, ollama_keep_alive=None,
        openai_chat_model="test-model", openai_store=False, local_vision_model="unused",
    )
    brain_callers = orchestrator.build_brain_callers(knobs=knobs)
    calls = [
        lambda: brain_callers[1]("hello", "system", {}),
        lambda: brain_callers[3]("hello", "system", {}),
        lambda: orchestrator.build_chat_callers(knobs=knobs).openai([]),
    ]
    for call in calls:
        with pytest.raises(RuntimeError, match="credits are exhausted") as caught:
            call()
        assert "missing" not in str(caught.value)
    assert api.factory.call_count == 1


@pytest.mark.parametrize("first_path", ["vision", "chat"])
def test_screen_and_chat_share_quota_cooldown_without_loading_images_when_paused(api, monkeypatch, first_path):
    from runtime.screen_awareness import _analyze_openai
    import brains.local_brain as local

    encode = Mock(return_value="fake-image-base64")
    monkeypatch.setattr(local, "encode_image_b64", encode)
    api.client.responses.create.side_effect = _quota_error()
    if first_path == "vision":
        assert _analyze_openai("unused.png", prompt="screen", model="test-model") == ""
        encode.assert_called_once()
    else:
        with pytest.raises(cloud.OpenAIQuotaUnavailable):
            ENTRYPOINTS["chat"]()
    encode.reset_mock()
    assert _analyze_openai("unused.png", prompt="screen", model="test-model") == ""
    encode.assert_not_called()
    with pytest.raises(cloud.OpenAIQuotaUnavailable):
        ENTRYPOINTS["chat"]()
    assert api.factory.call_count == 1
    monkeypatch.setenv("OPENAI_API_KEY", "test-repaired-key")
    api.client.responses.create.side_effect = None
    assert _analyze_openai("unused.png", prompt="screen", model="test-model") == "answer"
    assert api.factory.call_args.kwargs["max_retries"] == 0
    assert api.factory.call_args.kwargs["timeout"] == 30.0


def test_expert_constructed_during_quota_pause_remains_recoverable(api, monkeypatch):
    import brains.orchestrator as orchestrator
    import config

    monkeypatch.setattr(config, "EXPERT_BACKEND", "auto")
    monkeypatch.setattr(config, "EXPERT_MODEL", "test-expert")
    monkeypatch.setattr(orchestrator, "ensure_server_running", lambda cfg: None)
    monkeypatch.setattr(orchestrator, "ollama_chat_messages", lambda *a, **k: SimpleNamespace(content="local"))
    api.client.responses.create.side_effect = _quota_error()
    with pytest.raises(cloud.OpenAIQuotaUnavailable):
        ENTRYPOINTS["chat"]()
    knobs = orchestrator.BrainKnobs(
        force_openai_words=(), local_max_chars=100, ollama_host="http://unused", local_model_name="unused",
        ollama_auto_start=False, ollama_auto_pull=False, ollama_keep_alive=None,
        openai_chat_model="test-model", openai_store=False,
    )
    expert = orchestrator.build_expert_caller(knobs=knobs)
    assert expert.ask("hello")[0] == "local"
    monkeypatch.setenv("OPENAI_API_KEY", "test-repaired-key")
    api.client.responses.create.side_effect = None
    assert expert.ask("again") == ("answer", "test-expert")
