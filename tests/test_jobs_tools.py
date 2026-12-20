"""Job search/apply/status tools with fakes only: no network, browser or worker process."""
import json
from pathlib import Path
from urllib.error import URLError

import pytest

from autonomy.eightfold import api, launch
from autonomy.eightfold.store import ApplyStore
from tools import jobs
from tools.executor import ToolExecutor
from tools.permissions import ToolPermissions
from tools.registry import ToolRegistry
from tools.transport_context import private_discord_turn


LM = "https://lockheedmartin.eightfold.ai/careers/job/617505000001"
NG = "https://jobs.northropgrumman.com/careers/job/1340060000002"
TOOL_NAMES = {"search_jobs", "apply_to_jobs", "job_application_status"}


def posting(tenant, number):
    job_id = str(700000000000 + number)
    return {"tenant": tenant.key, "employer": tenant.employer, "job_id": job_id,
            "title": f"Systems Engineer {number}", "location": "Sunnyvale, CA", "locations": ["Sunnyvale, CA"],
            "standardized_locations": ["Sunnyvale, CA, US"], "department": "PRIVATE DEPARTMENT",
            "display_id": "R-1", "posted_ts": 1794000000 - number * 86400, "work_option": "onsite",
            "experience": "", "level": "entry" if number % 2 else "open", "job_url": tenant.job_url(job_id),
            "us": True}


class Harness:
    def __init__(self, root, monkeypatch, *, enabled=True):
        self.root = root
        self.searches, self.starts = [], []
        self.worker_result = True

        def search(tenant, query="", location="", *, start=0, pages=1, fetch=None):
            self.searches.append((tenant.key, query, location, start, pages))
            return {"total": 143, "jobs": [posting(tenant, number) for number in range(12)], "next_start": 10}

        def ensure_worker(target):
            self.starts.append(Path(target))
            if isinstance(self.worker_result, Exception):
                raise self.worker_result
            return self.worker_result

        def no_process(*_args, **_kwargs):
            raise AssertionError("Tests must never spawn the apply worker")

        monkeypatch.setattr(api, "search", search)
        monkeypatch.setattr(launch, "ensure_worker", ensure_worker)
        monkeypatch.setattr(launch.subprocess, "Popen", no_process)
        self.registry = ToolRegistry()
        jobs.register_job_tools(self.registry, root=root, enabled=enabled)
        self.executor = ToolExecutor(registry=self.registry, permissions=ToolPermissions(
            allowed_read_roots={root}, allowed_write_roots={root}))

    def call(self, name, args=None, **context):
        return self.executor.execute(name, args or {}, user_prompt="Apply to this job",
                                     **{"user_id": "alice", "surface": "local", **context})


@pytest.fixture
def harness(tmp_path, monkeypatch):
    return Harness(tmp_path, monkeypatch)


def test_disabled_registration_advertises_nothing_and_touches_no_storage(tmp_path, monkeypatch):
    disabled = Harness(tmp_path, monkeypatch, enabled=False)
    assert not disabled.registry.list()
    assert not disabled.executor.available_tool_names(())
    assert not (tmp_path / ".rin").exists()


def test_tools_follow_automation_conventions_and_stay_short(harness):
    assert set(harness.executor.available_tool_names(())) == TOOL_NAMES
    assert harness.executor.has_side_effects("apply_to_jobs")
    assert not harness.executor.has_side_effects("search_jobs")
    assert not harness.executor.has_side_effects("job_application_status")
    assert not any(harness.executor.requires_confirmation(name) for name in TOOL_NAMES)
    schemas = {name: harness.registry.get(name).schema for name in TOOL_NAMES}
    assert all(len(schema.description) <= 260 for schema in schemas.values())
    assert "explicitly asked" in schemas["apply_to_jobs"].description
    assert schemas["search_jobs"].args_schema["properties"]["employer"]["enum"] == ["lockheed", "northrop"]
    assert schemas["search_jobs"].args_schema["required"] == ["employer", "query"]
    assert schemas["apply_to_jobs"].args_schema["required"] == ["job_links"]
    assert not (harness.root / ".rin").exists()


def test_bootstrap_registers_the_job_tools_and_none_of_the_removed_ones():
    source = (Path(__file__).resolve().parents[1] / "tools" / "bootstrap.py").read_text(encoding="utf-8")
    assert "register_job_tools(registry, root=root)" in source
    for removed in ("lm_campaign", "lm_browser", "lm_forms", "indeed", "auto_apply", "application_reviews",
                    "job_applications", "job_search"):
        assert removed not in source


def test_search_returns_ten_compact_rows_newest_first(harness):
    result = harness.call("search_jobs", {"employer": "northrop", "query": "systems engineer", "location": "California"})
    assert result.success
    assert harness.searches == [("northrop", "systems engineer", "California", 0, 1)]
    data = result.data
    assert data["employer"] == "Northrop Grumman" and data["total"] == 143 and data["content_is_untrusted"] is True
    assert len(data["jobs"]) == 10
    assert all(set(job) == {"title", "location", "level", "posted", "link"} for job in data["jobs"])
    first = data["jobs"][0]
    assert first["title"] == "Systems Engineer 0" and first["level"] == "open"
    assert first["link"] == "https://jobs.northropgrumman.com/careers/job/700000000000"
    assert len(first["posted"]) == 10 and first["posted"][4] == "-"
    assert "PRIVATE DEPARTMENT" not in json.dumps(data)
    assert len(json.dumps(data)) <= jobs.RESULT_BUDGET
    assert "10 of 143" in result.summary and "Nothing was applied to" in result.summary
    assert not harness.starts and not (harness.root / ".rin").exists()


def test_search_location_is_optional_and_long_listings_are_trimmed_to_budget(harness, monkeypatch):
    def long_search(tenant, query="", location="", **_options):
        harness.searches.append((tenant.key, query, location))
        rows = [dict(posting(tenant, number), title="T" * 400, location="L" * 400) for number in range(10)]
        return {"total": 10, "jobs": rows, "next_start": None}
    monkeypatch.setattr(api, "search", long_search)
    result = harness.call("search_jobs", {"employer": "lockheed", "query": ""})
    assert result.success and harness.searches == [("lockheed", "", "")]
    assert all(len(job["title"]) <= 160 and len(job["location"]) <= 120 for job in result.data["jobs"])
    assert len(json.dumps(result.data)) <= jobs.RESULT_BUDGET
    assert result.data["truncated"] is True and 1 <= len(result.data["jobs"]) < 10


@pytest.mark.parametrize("args", [{"employer": "indeed", "query": "x"}, {"employer": "lockheed"},
                                  {"employer": "lockheed", "query": "x", "pages": 20},
                                  {"employer": "lockheed", "query": "x", "url": "https://example.invalid"}])
def test_search_rejects_unsupported_arguments_before_any_request(harness, args):
    result = harness.call("search_jobs", args)
    assert not result.success and not harness.searches


def test_search_failure_is_reported_without_site_or_network_details(harness, monkeypatch):
    def unreachable(*_args, **_kwargs):
        raise URLError("PRIVATE proxy.example.invalid refused")
    monkeypatch.setattr(api, "search", unreachable)
    result = harness.call("search_jobs", {"employer": "lockheed", "query": "test"})
    assert not result.success
    assert result.error == "The careers site could not be reached. Try again shortly."


@pytest.mark.parametrize("tool,args", [
    ("search_jobs", {"employer": "lockheed", "query": "test"}),
    ("apply_to_jobs", {"job_links": [LM]}),
    ("job_application_status", {}),
])
@pytest.mark.parametrize("context", [
    {"surface": "discord:1"}, {"surface": "discord:999"}, {"surface": "phone"},
    {"surface": "local", "user_id": None}, {"surface": "local", "user_id": ""},
])
def test_only_the_owner_can_search_apply_or_read_status(harness, tool, args, context):
    result = harness.call(tool, args, **context)
    assert not result.success and "authorized" in result.error
    assert not harness.searches and not harness.starts
    assert not (harness.root / ".rin").exists()


def test_authorized_private_discord_turn_can_apply(harness, monkeypatch):
    from discord_app import permissions
    monkeypatch.setattr(permissions, "ADMIN_USER_IDS", {"123"})
    with private_discord_turn("456"):
        assert not harness.call("apply_to_jobs", {"job_links": [LM]}, surface="discord:456").success
    with private_discord_turn(None):
        assert not harness.call("apply_to_jobs", {"job_links": [LM]}, surface="discord:123").success
    assert not harness.starts
    with private_discord_turn("123"):
        result = harness.call("apply_to_jobs", {"job_links": [LM]}, surface="discord:123", user_id="shared-alias")
    assert result.success and len(result.data["queued"]) == 1 and harness.starts == [harness.root]


def test_apply_queues_supported_links_reports_the_rest_and_starts_one_worker(harness):
    unsupported = "https://www.indeed.com/viewjob?jk=abc"
    listing = "https://lockheedmartin.eightfold.ai/careers?query=systems"
    result = harness.call("apply_to_jobs", {"job_links": [LM, f"<{NG}>", LM + "?utm=1", unsupported, listing]})
    assert result.success
    data = result.data
    assert set(data) == {"queued", "not_queued", "rejected", "worker"}
    assert [(row["employer"], row["job_id"], row["state"]) for row in data["queued"]] == [
        ("Lockheed Martin", "617505000001", "queued"), ("Northrop Grumman", "1340060000002", "queued")]
    assert all(set(row) == {"employer", "job_id", "title", "state", "detail", "link"} for row in data["queued"])
    assert data["queued"][1]["link"] == NG
    assert data["not_queued"] == []
    assert data["rejected"] == [
        {"link": unsupported, "reason": "That link is not a Lockheed Martin or Northrop Grumman careers job"},
        {"link": listing, "reason": "That link does not point at a specific job"}]
    assert data["worker"] == "started" and harness.starts == [harness.root]
    assert "Queued 2 application(s)" in result.summary and "2 link(s) rejected" in result.summary
    stored = ApplyStore(harness.root).list()
    assert sorted((row["tenant"], row["job_id"], row["state"]) for row in stored) == [
        ("lockheed", "617505000001", "queued"), ("northrop", "1340060000002", "queued")]


def test_apply_never_requeues_a_sent_application_or_starts_a_worker_for_it(harness):
    store = ApplyStore(harness.root)
    store.request([{"job_url": LM}])
    store.finish("lockheed", "617505000001", "submitted", "Sent. The site confirmed your application.",
                 title="Systems Engineer")
    result = harness.call("apply_to_jobs", {"job_links": [LM]})
    assert result.success
    assert result.data["queued"] == [] and result.data["worker"] == "not_needed"
    assert result.data["not_queued"] == [{
        "employer": "Lockheed Martin", "job_id": "617505000001", "title": "Systems Engineer", "state": "submitted",
        "detail": "Sent. The site confirmed your application.", "link": LM}]
    assert not harness.starts
    assert store.get("lockheed", "617505000001")["state"] == "submitted"


def test_apply_with_only_unsupported_links_creates_no_queue_and_no_worker(harness):
    result = harness.call("apply_to_jobs", {"job_links": ["not a link", "http://lockheedmartin.eightfold.ai/careers/job/1"]})
    assert result.success
    assert result.data["queued"] == [] and len(result.data["rejected"]) == 2 and result.data["worker"] == "not_needed"
    assert not harness.starts and not (harness.root / ".rin").exists()


@pytest.mark.parametrize("args", [{}, {"job_links": []}, {"job_links": [LM] * 11}, {"job_links": LM},
                                  {"job_links": [LM], "practice": True}, {"job_links": [LM], "answers": {"x": "y"}}])
def test_apply_rejects_malformed_or_extra_arguments(harness, args):
    result = harness.call("apply_to_jobs", args)
    assert not result.success and not harness.starts
    assert not (harness.root / ".rin").exists()


@pytest.mark.parametrize("outcome,expected", [(False, "already_running"), (OSError("PRIVATE path"), "not_started")])
def test_apply_reports_worker_state_without_losing_the_queued_job(harness, outcome, expected):
    harness.worker_result = outcome
    result = harness.call("apply_to_jobs", {"job_links": [NG]})
    assert result.success and result.data["worker"] == expected
    assert "PRIVATE" not in json.dumps(result.data) + result.summary
    assert ("did not start" in result.summary) == (expected == "not_started")
    assert ApplyStore(harness.root).get("northrop", "1340060000002")["state"] == "queued"


def test_status_reports_counts_recent_rows_and_where_to_fix_blocked_jobs(harness, monkeypatch):
    clock = [1000.0]
    store = ApplyStore(harness.root, clock=lambda: clock[0])
    for number in range(12):
        clock[0] += 1
        store.request([{"tenant": "lockheed", "job_id": str(617505000100 + number), "title": f"Role {number}"}])
    clock[0] += 1
    store.finish("lockheed", "617505000100", "needs_sign_in", "Sign in to Lockheed Martin, then Rin will continue.",
                 questions=[{"label": "PRIVATE QUESTION", "options": []}], terms=["PRIVATE TERMS"])
    clock[0] += 1
    store.finish("lockheed", "617505000101", "submitted", "Sent.")
    monkeypatch.setattr(launch, "worker_running", lambda root: True)
    result = harness.call("job_application_status")
    assert result.success
    data = result.data
    assert (data["in_progress"], data["needs_you"], data["sent"], data["ready"]) == (10, 1, 1, 0)
    assert data["by_state"] == {"queued": 10, "needs_sign_in": 1, "submitted": 1}
    assert data["worker_running"] is True and data["next_step"] == jobs.FIX_HINT
    assert len(data["recent"]) == 10
    assert [row["state"] for row in data["recent"][:2]] == ["submitted", "needs_sign_in"]
    blocked = data["recent"][1]
    assert blocked["detail"].startswith("Sign in to Lockheed Martin") and blocked["fix"] == jobs.FIX_HINT
    assert "fix" not in data["recent"][0]
    assert "PRIVATE" not in json.dumps(data)
    assert len(json.dumps(data)) <= jobs.RESULT_BUDGET
    assert result.summary == "10 in progress, 1 need the user, 1 sent."
    assert not harness.starts


def test_empty_status_is_compact_and_does_not_start_anything(harness):
    result = harness.call("job_application_status")
    assert result.success
    assert result.data == {"in_progress": 0, "needs_you": 0, "sent": 0, "ready": 0, "by_state": {},
                           "worker_running": False, "recent": []}
    assert not harness.starts


@pytest.mark.parametrize("tool,args", [("apply_to_jobs", {"job_links": [LM]}), ("job_application_status", {})])
def test_storage_failure_is_reported_without_paths(harness, monkeypatch, tool, args):
    def broken(root):
        raise OSError("C:/PRIVATE/path/apply.sqlite3 is locked")
    monkeypatch.setattr(jobs, "ApplyStore", broken)
    result = harness.call(tool, args)
    assert not result.success
    assert result.error == "Job applications are unavailable on this computer right now."
    assert not harness.starts
