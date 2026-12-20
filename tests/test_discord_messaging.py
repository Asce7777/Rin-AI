"""Discord formatting and delivery tests without a Discord connection."""
import asyncio

import pytest

from discord_app.messaging import send_discord_message, split_discord_message


@pytest.mark.parametrize("text", ["", " \t\r\n ", None])
def test_empty_messages_have_no_chunks(text):
    assert split_discord_message(text) == []


@pytest.mark.parametrize("limit", [0, -1, 2.5, True])
def test_invalid_limits_are_rejected_instead_of_looping(limit):
    with pytest.raises(ValueError, match="positive integer"):
        split_discord_message("hello", limit)


def test_short_message_is_unchanged_including_indentation():
    text = "    keep this indentation\n"
    assert split_discord_message(text) == [text]


def test_plain_text_keeps_content_and_respects_boundaries():
    text = "A paragraph with several words.\n\nAnother paragraph.\nAnd another line. " * 20
    chunks = split_discord_message(text, limit=80)
    assert len(chunks) > 1
    assert all(0 < len(chunk) <= 80 for chunk in chunks)
    assert "".join(chunks) == text


@pytest.mark.parametrize("limit", [1, 2, 7])
def test_leading_whitespace_and_tiny_limits_always_make_progress(limit):
    chunks = split_discord_message(" " * 30 + "content", limit)
    assert all(chunk.strip() and len(chunk) <= limit for chunk in chunks)
    assert "".join(chunks).strip() == "content"


def _body(chunk, header="```python\n", fence="```"):
    assert chunk.startswith(header)
    assert chunk.endswith("\n" + fence)
    return chunk[len(header):-len(fence)]


def test_long_code_reopens_language_and_preserves_indentation_blank_lines_and_trailing_spaces():
    body = "def example():\n" + "    value = 1  \n\n\tprint(value)\n" * 30
    chunks = split_discord_message("```python\n" + body + "```", limit=100)
    assert len(chunks) > 1
    assert all(len(chunk) <= 100 for chunk in chunks)
    assert "".join(_body(chunk) for chunk in chunks) == body


def test_a_long_code_line_is_hard_split_without_losing_characters():
    body = "    value = '" + "x" * 500 + "'"
    chunks = split_discord_message("```python\n" + body + "\n```", limit=80)
    assert all(len(chunk) <= 80 for chunk in chunks)
    # The only added characters in the payload are the line breaks required
    # before synthetic closing fences, including when a long line is split.
    assert "".join(_body(chunk).removesuffix("\n") for chunk in chunks) == body


def test_prose_around_multiple_code_blocks_is_kept():
    text = "Here is Python.\n```python\n" + "    pass\n" * 20 + "```\nThen shell.\n```sh\n" + "echo hello\n" * 20 + "```\nDone."
    chunks = split_discord_message(text, limit=90)
    assert all(len(chunk) <= 90 for chunk in chunks)
    prose = "".join(chunk for chunk in chunks if not chunk.startswith("```"))
    assert prose == "Here is Python.\nThen shell.\nDone."
    assert "".join(_body(chunk) for chunk in chunks if chunk.startswith("```python")) == "    pass\n" * 20
    assert "".join(_body(chunk, "```sh\n") for chunk in chunks if chunk.startswith("```sh")) == "echo hello\n" * 20


def test_shorter_fences_inside_a_longer_fenced_block_are_literal_content():
    body = "Show this Markdown:\n```python\nprint('hello')\n```\n" * 10
    chunks = split_discord_message("````markdown\n" + body + "````", limit=110)
    assert all(len(chunk) <= 110 for chunk in chunks)
    assert "".join(_body(chunk, "````markdown\n", "````") for chunk in chunks) == body


def test_unclosed_long_code_block_is_closed_in_every_chunk():
    body = "    print('hello')\n" * 20 + "    return 3  "
    chunks = split_discord_message("```python\n" + body, limit=100)
    restored = "".join(_body(chunk) for chunk in chunks)
    assert restored == body + "\n"
    assert all(len(chunk) <= 100 for chunk in chunks)


def test_windows_code_line_endings_are_preserved():
    body = "    print('hello')\r\n" * 20
    chunks = split_discord_message("```python\r\n" + body + "```", limit=100)
    assert "".join(_body(chunk, "```python\r\n") for chunk in chunks) == body


@pytest.mark.parametrize("limit", [1, 7, 10])
def test_limits_that_cannot_fit_code_fences_fail_clearly(limit):
    with pytest.raises(ValueError, match="too small for this code fence"):
        split_discord_message("```python\nhello\n```", limit=limit)


def test_send_helper_disables_all_mentions_for_every_chunk():
    class Channel:
        def __init__(self):
            self.sent = []

        async def send(self, text, *, allowed_mentions):
            self.sent.append((text, allowed_mentions))

    channel = Channel()
    text = "@everyone <@123> <@&456>\n" + "x" * 4500
    asyncio.run(send_discord_message(channel, text))
    assert len(channel.sent) >= 3
    assert "".join(text for text, _ in channel.sent) == text
    for part, mentions in channel.sent:
        assert len(part) <= 2000
        assert mentions.to_dict() == {"parse": []}


def test_send_helper_skips_empty_input():
    class Channel:
        async def send(self, *_args, **_kwargs):
            pytest.fail("Whitespace-only message should not be sent")

    asyncio.run(send_discord_message(Channel(), " \n "))
