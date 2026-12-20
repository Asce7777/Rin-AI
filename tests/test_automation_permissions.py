from tools.permissions import is_path_allowed


def test_control_configuration_is_not_accessible_even_with_broad_file_roots(tmp_path):
    for name in ("automation.json", "jobs.sqlite3", "settings.json"):
        assert not is_path_allowed(tmp_path / ".rin" / name, {tmp_path})
        assert not is_path_allowed(tmp_path / ".RIN" / name, {tmp_path})
    assert is_path_allowed(tmp_path / "rin_workspace" / "application-draft.txt", {tmp_path})
