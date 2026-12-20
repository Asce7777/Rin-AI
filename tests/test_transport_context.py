"""Private tools use transport proof, not model arguments or mutable aliases."""
import __future__
import ast
import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

from discord_app import permissions
from tools.registry import ToolContext
from tools.transport_context import private_discord_turn, tool_owner


def context(surface="discord:1", user="alice"):
    return ToolContext(user_prompt="help", user_id=user, surface=surface)


def test_private_scope_binds_owner_to_account_and_restores_after_exception(monkeypatch):
    monkeypatch.setattr(permissions, "ADMIN_USER_IDS", {"1", "2"})
    with pytest.raises(PermissionError):
        tool_owner(context())
    with private_discord_turn("1"):
        assert tool_owner(context(user="claimed-name")) == "discord:1"
        with pytest.raises(PermissionError):
            tool_owner(context("local", "claimed-name"))
        with pytest.raises(RuntimeError):
            with private_discord_turn("2"):
                assert tool_owner(context("discord:2")) == "discord:2"
                raise RuntimeError("turn failure")
        assert tool_owner(context()) == "discord:1"
        with private_discord_turn(None):
            with pytest.raises(PermissionError):
                tool_owner(context())
        assert tool_owner(context()) == "discord:1"
    with pytest.raises(PermissionError):
        tool_owner(context())
    assert tool_owner(context("local")) == "local:alice"


@pytest.mark.parametrize("surface,scope,admins", [
    ("discord:1", "2", {"1", "2"}),
    ("discord:1", "1", {"2"}),
    ("discord:1", None, {"1"}),
    ("discord:1 ", "1", {"1"}),
    ("discord:01", "1", {"1"}),
    ("local", "1", {"1"}),
    ("local", None, {"1"}),
    ("voice", "1", {"1"}),
])
def test_scope_mismatch_unauthorized_and_server_context_fail_closed(monkeypatch, surface, scope, admins):
    monkeypatch.setattr(permissions, "ADMIN_USER_IDS", admins)
    with private_discord_turn(scope):
        with pytest.raises(PermissionError):
            tool_owner(context(surface))


@pytest.mark.parametrize("account", [" 1", "one", "١", "1\n", True, "1" * 33])
def test_invalid_private_account_does_not_grant_scope(account):
    with pytest.raises(ValueError):
        with private_discord_turn(account):
            pytest.fail("invalid account must not enter scope")
    with pytest.raises(PermissionError):
        tool_owner(context())


def test_thread_turn_scopes_do_not_leak_or_share_between_accounts(monkeypatch):
    monkeypatch.setattr(permissions, "ADMIN_USER_IDS", {"1", "2"})

    def run(account):
        with private_discord_turn(account):
            return tool_owner(context(f"discord:{account}"))

    def denied():
        with pytest.raises(PermissionError):
            tool_owner(context())

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(run, ["1", "2", "1", "2"])) == ["discord:1", "discord:2"] * 2
        pool.submit(denied).result()


@pytest.mark.parametrize("guild,author,expected", [(None, 1, "discord:1"), (object(), 1, None), (None, 2, None)])
def test_production_message_handler_supplies_only_actual_private_transport(monkeypatch, guild, author, expected):
    """Exercise the real entry-point function without loading models or Discord."""
    monkeypatch.setattr(permissions, "ADMIN_USER_IDS", {"1"})
    path = Path(__file__).resolve().parents[1] / "discord_bot.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    handler = next(node for node in tree.body if isinstance(node, ast.AsyncFunctionDef) and node.name == "on_message")
    handler.decorator_list = []
    module = ast.fix_missing_locations(ast.Module(body=[handler], type_ignores=[]))
    observed = []

    async def ignore(*args):
        pass

    def process(**kwargs):
        try:
            observed.append(tool_owner(context(kwargs["reminder_surface"], "shared-alias")))
        except PermissionError:
            observed.append(None)
        return SimpleNamespace(reply="", allow_persistence=True, should_exit=False, should_sleep=False)

    namespace = {
        "asyncio": asyncio, "bot": SimpleNamespace(user=object(), process_commands=ignore),
        "_allow_discord_context": lambda message: True, "addressed_text": lambda *args: "run check",
        "DISCORD_COMMAND_PREFIX": "!", "IDENTITY": SimpleNamespace(resolve=lambda **kwargs: "shared-alias"),
        "get_state_for_canonical": lambda value: SimpleNamespace(), "_discord_user_label": lambda author: "Alice",
        "_screen_context_for": lambda user: "", "_ollama_coord": SimpleNamespace(user_turn_start=lambda: None, user_turn_end=lambda: None),
        "_touch_ollama_activity": lambda: None, "_text_turn_lock": asyncio.Lock(), "process_text_turn": process,
        "mem_store": None, "tool_executor": None, "voice_store": None, "voice_recognizer": None,
        "brain_knobs": None, "call_local": None, "call_openai": None, "_allow_tools_for_discord_text": lambda *args: True,
        "nlu_parse": None, "_chat_callers": None, "TRAINING_DATA_ENABLED": False,
    }
    exec(compile(module, str(path), "exec", flags=__future__.annotations.compiler_flag), namespace)
    message = SimpleNamespace(author=SimpleNamespace(id=author, bot=False), guild=guild)
    asyncio.run(namespace["on_message"](message))
    assert observed == [expected]
    with pytest.raises(PermissionError):
        tool_owner(context())
