from types import SimpleNamespace

import pytest

from discord_app.messaging import addressed_text


BOT = SimpleNamespace(id=42, name="rin", display_name="Rin")


def message(text="hello", *, dm=False, mentions=(), roles=(), reply_to=None, author_bot=False):
    return SimpleNamespace(
        content=text, guild=None if dm else object(),
        author=SimpleNamespace(bot=author_bot), mentions=mentions, role_mentions=roles,
        reference=SimpleNamespace(resolved=SimpleNamespace(author=reply_to)),
    )


def test_dm_and_direct_reply_do_not_require_repeated_mentions():
    assert addressed_text(message(dm=True), BOT) == "hello"
    assert addressed_text(message(reply_to=BOT), BOT) == "hello"


def test_ambient_group_chat_and_other_peoples_replies_are_ignored():
    assert addressed_text(message(), BOT) is None
    assert addressed_text(message(reply_to=SimpleNamespace(id=7)), BOT) is None


@pytest.mark.parametrize("text", ["<@42> hello", "<@!42> hello", "hello <@42>"])
def test_mentions_are_removed_from_the_request(text):
    assert addressed_text(message(text, mentions=[BOT]), BOT) == "hello"


def test_display_and_role_aliases_only_remove_rins_address():
    assert addressed_text(message("@Rin, hello"), BOT) == "hello"
    assert addressed_text(message("@Rinny hello"), BOT) is None
    role = SimpleNamespace(id=25, name="Rin")
    assert addressed_text(message("<@&25> ask <@&99>", roles=[role]), BOT) == "ask <@&99>"


@pytest.mark.parametrize("text", ["!help", "!join", "", "<@42>"])
def test_commands_and_empty_requests_do_not_generate_chat(text):
    assert addressed_text(message(text, dm=True), BOT) is None


def test_bot_messages_and_uninitialized_bot_are_ignored():
    assert addressed_text(message(dm=True, author_bot=True), BOT) is None
    assert addressed_text(message(dm=True), None) is None


def test_custom_command_prefix():
    assert addressed_text(message("/join", dm=True), BOT, "/") is None
    assert addressed_text(message("!that is surprising", dm=True), BOT, "/") == "!that is surprising"
