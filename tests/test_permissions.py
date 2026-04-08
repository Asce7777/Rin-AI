from pathlib import Path

from tools.permissions import is_path_allowed


def test_is_path_allowed_within_root(tmp_path: Path):
    allowed = {tmp_path}
    p = tmp_path / "data.txt"
    p.write_text("ok", encoding="utf-8")
    assert is_path_allowed(p, allowed)


def test_is_path_allowed_outside_root(tmp_path: Path):
    allowed = {tmp_path}
    other = tmp_path.parent / "outside.txt"
    other.write_text("no", encoding="utf-8")
    assert not is_path_allowed(other, allowed)
