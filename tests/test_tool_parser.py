import json

from tools.parser import MAX_TOOL_ARGS_CHARS, parse_tool_calls


def test_parse_tool_calls_accepts_valid_json():
    line = 'ACTION:TOOL name=read_file args={"path": "foo.txt"}'
    calls, cleaned, errors = parse_tool_calls(line)
    assert errors == []
    assert cleaned == ""
    assert len(calls) == 1
    assert calls[0].name == "read_file"
    assert calls[0].args == {"path": "foo.txt"}


def test_parse_tool_calls_rejects_large_args():
    big = "x" * (MAX_TOOL_ARGS_CHARS + 1)
    raw = {"path": big}
    line = f'ACTION:TOOL name=read_file args={json.dumps(raw)}'
    calls, cleaned, errors = parse_tool_calls(line)
    assert calls == []
    assert errors


def test_protocol_examples_in_fenced_code_are_inert():
    example = '```text\nACTION:TOOL name=write_file args={"path":"demo.txt","content":"example"}\n```'
    calls, cleaned, errors = parse_tool_calls(example)
    assert calls == []
    assert errors == []
    assert cleaned == example
