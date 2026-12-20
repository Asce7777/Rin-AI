"""Personal organization through the actual tool registry and executor."""
import json
from types import SimpleNamespace

import pytest

from runtime.organizer import OrganizerStore
from runtime.text_turn._agent import TOOL_RESULT_MAX_CHARS, format_tool_result
from tools import productivity
from tools.builtins import build_default_registry
from tools.executor import ToolExecutor
from tools.permissions import ToolPermissions


@pytest.fixture
def organizer(tmp_path, monkeypatch):
    path = tmp_path / "organizer.db"
    holder = {"store": OrganizerStore(str(path))}
    monkeypatch.setattr(productivity, "get_organizer_store", lambda: holder["store"])
    audit = []
    executor = ToolExecutor(
        registry=build_default_registry(),
        permissions=ToolPermissions(allowed_read_roots={tmp_path}, allowed_write_roots={tmp_path}),
        audit_logger=SimpleNamespace(log=audit.append),
    )

    def call(name, args, *, user="alice", **kwargs):
        return executor.execute(name, args, user_id=user, user_prompt="organize my saved items", **kwargs)

    yield SimpleNamespace(call=call, holder=holder, path=path, audit=audit, executor=executor)
    holder["store"].close()


def saved_note(organizer, title="Project", text="Draft outline", **kwargs):
    result = organizer.call("save_note", {"title": title, "text": text}, **kwargs)
    assert result.success, result.error
    return result.data["item"]


def test_save_update_and_restart_preserve_owned_content(organizer):
    body = "    indented_code()\n\n  second_line()\n"
    item = saved_note(organizer, title="  Code sample  ", text=body)
    assert item["title"] == "Code sample"
    assert "body" not in item
    assert organizer.call("query_saved_items", {"kind": "note", "id": item["id"]}).data["item"]["body"] == body
    updated = organizer.call("save_note", {"id": item["id"], "title": "Revised sample", "text": body + "\n"})
    assert updated.success
    assert updated.data["item"]["id"] == item["id"]
    assert updated.data["item"]["created_ts"] == item["created_ts"]
    organizer.holder["store"].close()
    organizer.holder["store"] = OrganizerStore(str(organizer.path))
    read = organizer.call("query_saved_items", {"kind": "note", "id": item["id"]})
    assert read.success
    assert read.data["item"]["body"] == body + "\n"
    assert read.data["item"]["title"] == "Revised sample"
    assert len(organizer.call("query_saved_items", {"kind": "note"}).data["items"]) == 1


def test_task_complete_reopen_update_and_default_open_filter(organizer):
    added = organizer.call("manage_tasks", {"action": "add", "title": "Fix launcher", "text": "Check logs"})
    assert added.success
    item = added.data["item"]
    assert item["status"] == "open"
    complete = organizer.call("manage_tasks", {"action": "complete", "id": item["id"]})
    assert complete.success and complete.data["item"]["status"] == "completed"
    assert "body" not in complete.data["item"]
    assert organizer.call("query_saved_items", {"kind": "task"}).data["items"] == []
    completed = organizer.call("query_saved_items", {"kind": "task", "status": "completed"})
    assert [row["id"] for row in completed.data["items"]] == [item["id"]]
    update = organizer.call("manage_tasks", {"action": "add", "id": item["id"], "title": "Launcher fixed"})
    assert update.success and update.data["item"]["status"] == "completed"
    organizer.holder["store"].close()
    organizer.holder["store"] = OrganizerStore(str(organizer.path))
    reopened = organizer.call("manage_tasks", {"action": "reopen", "id": item["id"]})
    assert reopened.success and reopened.data["item"]["status"] == "open"
    assert reopened.data["item"]["title"] == "Launcher fixed"


def test_task_title_update_preserves_details_but_explicit_empty_text_clears(organizer):
    added = organizer.call("manage_tasks", {"action": "add", "title": "Original", "text": "  Keep these details\n"})
    assert added.success
    item_id = added.data["item"]["id"]
    updated = organizer.call("manage_tasks", {"action": "add", "id": item_id, "title": "Renamed"})
    assert updated.success
    read = organizer.call("query_saved_items", {"kind": "task", "id": item_id})
    assert read.data["item"]["title"] == "Renamed"
    assert read.data["item"]["body"] == "  Keep these details\n"
    cleared = organizer.call("manage_tasks", {"action": "add", "id": item_id, "title": "Renamed", "text": ""})
    assert cleared.success
    read = organizer.call("query_saved_items", {"kind": "task", "id": item_id})
    assert read.data["item"]["body"] == "" and read.data["total_chars"] == 0


@pytest.mark.parametrize("query", ["%", "_", "x' OR 1=1 --", "mIxEd"])
def test_queries_are_literal_and_case_insensitive(organizer, query):
    wanted = saved_note(organizer, title="Matching", text=f"literal {query.upper()} content")
    saved_note(organizer, title="Other", text="Unrelated material")
    found = organizer.call("query_saved_items", {"kind": "note", "query": query})
    assert found.success
    assert [row["id"] for row in found.data["items"]] == [wanted["id"]]


def test_list_limit_truncation_and_full_read(organizer):
    body = "x" * 8000
    first = saved_note(organizer, title="Long note", text=body)
    for index in range(11):
        saved_note(organizer, title=f"Note {index}", text=body)
    limited = organizer.call("query_saved_items", {"kind": "note"})
    assert limited.success and len(limited.data["items"]) == 10
    assert limited.data["truncated"] is True
    assert all(len(item["preview"]) == 240 for item in limited.data["items"])
    complete = organizer.call("query_saved_items", {"kind": "note", "limit": 12})
    assert len(complete.data["items"]) == 12 and complete.data["truncated"] is False
    read = organizer.call("query_saved_items", {"kind": "note", "id": first["id"]})
    assert read.data["item"]["body"] == body[:2000]
    assert read.data["total_chars"] == 8000 and read.data["next_offset"] == 2000


def test_read_paging_reconstructs_exact_body_without_skips(organizer):
    body = ("  \"escaped\" \\ code\n\t\u03a9\U0001f642\r\n" * 400)[:8000]
    item = saved_note(organizer, text=body)
    offset, pages = 0, []
    while offset is not None:
        result = organizer.call("query_saved_items", {
            "kind": "note", "id": item["id"], "offset": offset, "max_chars": 2500,
        })
        assert result.success, result.error
        data = result.data
        assert data["offset"] == offset and data["total_chars"] == len(body)
        assert len(data["item"]["body"]) <= 2500
        assert data["truncated"] == (data["next_offset"] is not None)
        pages.append(data["item"]["body"])
        offset = data["next_offset"]
        assert len(pages) <= 4
    assert "".join(pages) == body
    end = organizer.call("query_saved_items", {"kind": "note", "id": item["id"], "offset": len(body)})
    assert end.success and end.data["item"]["body"] == "" and end.data["next_offset"] is None


def test_model_visible_note_pages_preserve_quotes_and_control_characters(organizer):
    # JSON escaping would expand this page past the model's result budget.
    body = ('"\\\x01\n\t\r' * 1000)[:6000]
    item = saved_note(organizer, title='Quoted "note"', text=body)
    offset, visible_pages = 0, []
    while offset is not None:
        result = organizer.call("query_saved_items", {
            "kind": "note", "id": item["id"], "offset": offset, "max_chars": 2500,
        })
        assert result.success
        rendered = format_tool_result(result)
        header, paging, visible_body = rendered.split("\n", 2)
        assert item["id"] in header and item["title"] in header
        assert f"Total characters: {len(body)}" in paging
        assert f"next_offset: {result.data['next_offset']}" in paging
        assert f"truncated: {result.data['truncated']}" in paging
        assert visible_body == result.data["item"]["body"] == body[offset:offset + 2500]
        assert len(rendered) <= TOOL_RESULT_MAX_CHARS
        visible_pages.append(visible_body)
        offset = result.data["next_offset"]
        assert len(visible_pages) <= 4
    assert "".join(visible_pages) == body


@pytest.mark.parametrize("kind", ["note", "task"])
def test_model_visible_fifty_item_list_keeps_every_id_with_long_titles(organizer, kind):
    for index in range(51):
        title = f"Item {index:02} " + "long title " * 20
        args = {"title": title[:200], "text": "long preview " * 25}
        if kind == "task":
            result = organizer.call("manage_tasks", {**args, "action": "add"})
            assert result.success
            if index % 2:
                assert organizer.call("manage_tasks", {
                    "action": "complete", "id": result.data["item"]["id"],
                }).success
        else:
            saved_note(organizer, **args)
    result = organizer.call("query_saved_items", {"kind": kind, "limit": 50, "status": "all"})
    assert result.success and len(result.data["items"]) == 50
    rendered = format_tool_result(result)
    assert len(rendered) <= TOOL_RESULT_MAX_CHARS
    assert "next_page: 2; truncated: True" in rendered
    assert "shortened" in rendered
    for item in result.data["items"]:
        assert rendered.count(item["id"]) == 1
        assert f"{item['id']} ({item['status']})" in rendered
    # The shortened preview still supplies an intact id that retrieves content.
    selected = result.data["items"][0]
    read = organizer.call("query_saved_items", {"kind": kind, "id": selected["id"]})
    assert read.success
    assert selected["title"] in format_tool_result(read)
    assert read.data["item"]["body"] == "long preview " * 25


def test_empty_note_and_offset_past_end(organizer):
    item = saved_note(organizer, text="")
    result = organizer.call("query_saved_items", {"kind": "note", "id": item["id"]})
    assert result.success and result.data["total_chars"] == 0
    assert result.data["item"]["body"] == "" and result.data["next_offset"] is None
    assert not organizer.call("query_saved_items", {"kind": "note", "id": item["id"], "offset": 1}).success


def test_list_paging_reaches_all_matching_items_without_cross_owner_leak(organizer, monkeypatch):
    # Equal timestamps also exercise the stable id tiebreaker across pages.
    monkeypatch.setattr("runtime.organizer.time.time", lambda: 1000.0)
    wanted = {saved_note(organizer, title=f"Match {index}")["id"] for index in range(7)}
    saved_note(organizer, title="Unrelated")
    saved_note(organizer, title="Match other user", user="bob")
    page, found = 1, []
    while page is not None:
        result = organizer.call("query_saved_items", {"kind": "note", "query": "Match", "page": page, "limit": 2})
        assert result.success
        assert result.data["page"] == page
        assert len(result.data["items"]) <= 2
        found.extend(row["id"] for row in result.data["items"])
        page = result.data["next_page"]
        assert len(found) <= 7
    assert len(found) == len(wanted) and set(found) == wanted
    past_end = organizer.call("query_saved_items", {"kind": "note", "query": "Match", "page": 20, "limit": 2})
    assert past_end.data["items"] == [] and past_end.data["next_page"] is None


def test_owner_isolation_covers_reads_updates_status_and_deletion(organizer):
    note = saved_note(organizer, title="Alice secret", text="private note body")
    task = organizer.call("manage_tasks", {"action": "add", "title": "Alice task"}).data["item"]
    for kind in ("note", "task"):
        assert organizer.call("query_saved_items", {"kind": kind}, user="bob").data["items"] == []
    attempts = [
        ("query_saved_items", {"kind": "note", "id": note["id"]}),
        ("query_saved_items", {"kind": "task", "id": task["id"]}),
        ("save_note", {"id": note["id"], "title": "Hijack", "text": "changed"}),
        ("manage_tasks", {"action": "add", "id": task["id"], "title": "Hijack"}),
        ("manage_tasks", {"action": "complete", "id": task["id"]}),
        ("manage_tasks", {"action": "reopen", "id": task["id"]}),
        ("delete_saved_item", {"kind": "note", "id": note["id"]}),
        ("delete_saved_item", {"kind": "task", "id": task["id"]}),
    ]
    for name, args in attempts:
        denied = organizer.call(name, args, user="bob", confirmed=True)
        assert not denied.success and "not found" in denied.error
        assert "secret" not in denied.error and denied.data is None
    assert organizer.call("query_saved_items", {"kind": "note", "id": note["id"]}).data["item"]["body"] == "private note body"
    assert organizer.call("query_saved_items", {"kind": "task", "id": task["id"]}).data["item"]["status"] == "open"


def test_kind_cannot_be_changed_by_reusing_an_id(organizer):
    note = saved_note(organizer)
    assert not organizer.call("manage_tasks", {"action": "add", "id": note["id"], "title": "Task"}).success
    assert not organizer.call("manage_tasks", {"action": "complete", "id": note["id"]}).success
    assert not organizer.call("delete_saved_item", {"kind": "task", "id": note["id"]}, confirmed=True).success
    assert organizer.call("query_saved_items", {"kind": "note", "id": note["id"]}).success


def test_delete_requires_confirmation_and_only_deletes_selected_item(organizer):
    item = saved_note(organizer)
    other = saved_note(organizer, title="Keep this")
    args = {"kind": "note", "id": item["id"]}
    denied = organizer.call("delete_saved_item", args)
    assert denied.error == "confirmation_required"
    assert organizer.call("query_saved_items", args).success
    assert organizer.call("delete_saved_item", args, confirmed=True).success
    assert not organizer.call("query_saved_items", args).success
    assert organizer.call("query_saved_items", {"kind": "note", "id": other["id"]}).success


@pytest.mark.parametrize("user", [None, "", "   "])
def test_missing_owner_cannot_create_or_query(organizer, user):
    for name, args in [("save_note", {"title": "No owner", "text": "private"}),
                       ("query_saved_items", {"kind": "note"}),
                       ("manage_tasks", {"action": "add", "title": "No owner"})]:
        result = organizer.call(name, args, user=user)
        assert not result.success and "known user" in result.error
    assert organizer.call("query_saved_items", {"kind": "note"}).data["items"] == []


def test_private_tool_audit_omits_content_on_success_and_failure(organizer):
    item = saved_note(organizer, title="private-title-token", text="private-body-token", private=True)
    organizer.call("query_saved_items", {"kind": "note", "id": item["id"]}, private=True)
    organizer.call("query_saved_items", {"kind": "note", "id": "private-id-token"}, private=True)
    assert len(organizer.audit) == 3
    assert all(entry["private"] is True for entry in organizer.audit)
    assert {entry["success"] for entry in organizer.audit} == {True, False}
    serialized = json.dumps(organizer.audit)
    for forbidden in ("private-title-token", "private-body-token", "private-id-token", item["id"], "organize my saved items"):
        assert forbidden not in serialized
    assert all(not {"args", "summary", "error", "user_prompt"}.intersection(entry) for entry in organizer.audit)


@pytest.mark.parametrize("name,args", [
    ("save_note", {"title": "Title"}),
    ("save_note", {"title": 42, "text": "body"}),
    ("save_note", {"title": "x" * 201, "text": "body"}),
    ("save_note", {"title": "Title", "text": "x" * 8001}),
    ("save_note", {"title": "Title", "text": "body", "user_id": "bob"}),
    ("manage_tasks", {"action": "erase"}),
    ("manage_tasks", {"action": "complete", "id": 3}),
    ("query_saved_items", {"kind": "memory"}),
    ("query_saved_items", {"kind": "note", "status": "deleted"}),
    ("query_saved_items", {"kind": "note", "limit": 0}),
    ("query_saved_items", {"kind": "note", "limit": 51}),
    ("query_saved_items", {"kind": "note", "limit": True}),
    ("query_saved_items", {"kind": "note", "limit": 1.5}),
    ("query_saved_items", {"kind": "note", "page": 0}),
    ("query_saved_items", {"kind": "note", "page": True}),
    ("query_saved_items", {"kind": "note", "offset": -1}),
    ("query_saved_items", {"kind": "note", "offset": 8001}),
    ("query_saved_items", {"kind": "note", "max_chars": 0}),
    ("query_saved_items", {"kind": "note", "max_chars": 2501}),
    ("query_saved_items", {"kind": "note", "query": "x" * 201}),
    ("query_saved_items", {"kind": "note", "user_id": "bob"}),
    ("delete_saved_item", {"kind": "note"}),
    ("delete_saved_item", {"kind": "note", "id": "id", "confirmed": True}),
])
def test_malformed_tool_args_rejected_before_accessing_store(organizer, monkeypatch, name, args):
    accesses = []
    monkeypatch.setattr(productivity, "get_organizer_store", lambda: accesses.append(True))
    result = organizer.call(name, args, confirmed=True)
    assert not result.success
    assert result.error.startswith(("missing_required:", "invalid_type:", "invalid_value:", "out_of_range:", "invalid_length:", "unknown_argument:"))
    assert accesses == []


@pytest.mark.parametrize("name,args", [
    ("save_note", {"title": "   ", "text": "body"}),
    ("manage_tasks", {"action": "add"}),
    ("manage_tasks", {"action": "complete"}),
    ("manage_tasks", {"action": "reopen", "id": " "}),
    ("save_note", {"id": "nonexistent", "title": "Title", "text": "body"}),
])
def test_missing_action_fields_or_update_target_do_not_create_items(organizer, name, args):
    assert not organizer.call(name, args).success
    for kind in ("note", "task"):
        assert organizer.call("query_saved_items", {"kind": kind}).data["items"] == []


def test_registry_declares_persistence_and_confirmation(organizer):
    for name in ("save_note", "manage_tasks", "delete_saved_item"):
        assert organizer.executor.has_side_effects(name)
    assert not organizer.executor.has_side_effects("query_saved_items")
    assert organizer.executor.requires_confirmation("delete_saved_item")
    assert not organizer.executor.requires_confirmation("save_note")
