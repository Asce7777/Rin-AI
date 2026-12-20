from tools.builtins import build_default_registry
from tools.executor import ToolExecutor
from tools.permissions import ToolPermissions


def _executor(root):
    return ToolExecutor(
        registry=build_default_registry(),
        permissions=ToolPermissions(allowed_read_roots={root}, allowed_write_roots={root}),
    )


def test_recursive_discovery_finds_source_and_excludes_secrets_and_internal_directories(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "hello.py").write_text("print('hello')")
    (tmp_path / ".env").write_text("fake test secret")
    (tmp_path / "example.db").write_bytes(b"fake db")
    for name in (".git", ".venv", ".hidden", "node_modules", "venv"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "hidden.py").write_text("hidden")
    executor = _executor(tmp_path)
    result = executor.execute("list_files", {"recursive": True, "pattern": "*.py"}, user_prompt="find code")
    assert result.success
    assert [entry["name"] for entry in result.data["entries"]] == ["src/hello.py"]
    read = executor.execute("read_file", {"path": result.data["entries"][0]["path"]}, user_prompt="read code")
    assert read.success and "hello" in read.data["content"]
    all_files = executor.execute("list_files", {"recursive": True}, user_prompt="list files")
    assert {entry["name"] for entry in all_files.data["entries"]} == {"src", "src/hello.py"}


def test_discovery_cannot_traverse_outside_allowed_roots(tmp_path):
    result = _executor(tmp_path).execute("list_files", {"path": str(tmp_path.parent)}, user_prompt="list files")
    assert result.error == "path_not_allowed"


def test_discovery_reports_truncation(tmp_path):
    for i in range(4):
        (tmp_path / f"file{i}.txt").write_text("example")
    result = _executor(tmp_path).execute("list_files", {"max_results": 2}, user_prompt="list files")
    assert result.success
    assert len(result.data["entries"]) == 2
    assert result.data["truncated"] is True
    assert "narrow" in result.summary
