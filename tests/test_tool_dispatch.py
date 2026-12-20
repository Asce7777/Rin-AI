import pytest

from runtime.tool_dispatch import format_tool_preview, is_common_tld, parse_natural_tool_request


def test_open_file_reaches_file_routing():
    call = parse_natural_tool_request("please open file notes.txt")
    assert call["name"] == "read_file"
    assert call["args"] == {"path": "notes.txt"}
    assert not call["needs_confirm"]


@pytest.mark.parametrize("number", [1, 2, 3, 10, 20, 21, 30, 40, 50])
def test_search_result_numbers_are_not_prefix_matched(number):
    call = parse_natural_tool_request(f"open result {number}")
    assert call["name"] == "open_search_result"
    assert call["args"]["index"] == number - 1


def test_zero_is_not_the_first_search_result():
    assert parse_natural_tool_request("open result 0") is None


@pytest.mark.parametrize("url,expected", [
    ("https://example.com:8443/path", True),
    ("ftp://example.com", False),
    ("https://example.com@other.net", False),
    ("https://example.com", True),
])
def test_site_recognition_uses_the_http_hostname(url, expected):
    assert is_common_tld(url) is expected


def test_plugin_confirmation_includes_arguments_and_bounds_large_previews():
    preview = format_tool_preview("create_calendar_event", {"title": "Call Sam", "time": "14:00"})
    assert "Call Sam" in preview and "14:00" in preview
    long_preview = format_tool_preview("custom_action", {"text": "x" * 2000})
    assert len(long_preview) < 600 and "shortened" in long_preview


def test_saved_item_delete_preview_identifies_the_target():
    assert format_tool_preview("delete_saved_item", {"kind": "note", "id": "note_123"}) == "delete saved note note_123"
