"""Tenants, public search, saved facts, the queue and the worker loop - no browser, no network."""
from __future__ import annotations

from contextlib import contextmanager
import json

import pytest

from autonomy.eightfold import api, facts, launch, worker
from autonomy.eightfold.answers import Context, pick_option, resolve
from autonomy.eightfold.apply import Outcome
from autonomy.eightfold.store import ApplyStore
from autonomy.eightfold.tenants import parse_job_url, tenant


# ---- employers and links ----------------------------------------------------------------

@pytest.mark.parametrize("url,key,job_id", [
    ("https://lockheedmartin.eightfold.ai/careers/job/996477794968", "lockheed", "996477794968"),
    ("https://lockheedmartin.eightfold.ai/careers/apply?pid=996477794968&domain=lockheedmartin.com", "lockheed", "996477794968"),
    ("https://lockheedmartin.eightfold.ai/careers?pid=996477794968&sort_by=timestamp&src=share", "lockheed", "996477794968"),
    ("https://jobs.northropgrumman.com/careers/job/1340075191166", "northrop", "1340075191166"),
    ("https://jobs.northropgrumman.com/careers/job/1340075191166-systems-engineer?utm_source=x", "northrop", "1340075191166"),
])
def test_every_common_link_shape_identifies_the_job(url, key, job_id):
    found, parsed = parse_job_url(url)
    assert (found.key, parsed) == (key, job_id)


@pytest.mark.parametrize("url", [
    "http://lockheedmartin.eightfold.ai/careers/job/996477794968", "https://lockheedmartin.eightfold.ai/careers",
    "https://lockheedmartin.eightfold.ai.evil.example/careers/job/996477794968", "https://example.com/careers/job/996477794968",
    "https://ngc.eightfold.ai/careers/job/1340075191166", "javascript:alert(1)", "", None,
])
def test_other_sites_and_non_job_links_are_refused(url):
    with pytest.raises(ValueError):
        parse_job_url(url)


def test_apply_links_carry_the_employer_domain():
    assert tenant("lockheed").apply_url("996477794968") == (
        "https://lockheedmartin.eightfold.ai/careers/apply?pid=996477794968&domain=lockheedmartin.com")
    assert tenant("northrop").apply_url("1340075191166").endswith("pid=1340075191166&domain=ngc.com")


# ---- public search ----------------------------------------------------------------------

def _positions(start, count):
    return [{"id": 1000 + index, "name": f"Systems Engineer {index}", "locations": ["Fort Worth, TX"],
             "standardizedLocations": ["Fort Worth, TX, US"], "postedTs": 1_700_000_000 + index} for index in range(start, start + count)]


def test_search_pages_through_results_without_duplicates():
    requested = []

    def fetch(url):
        requested.append(url)
        start = int(url.split("start=")[1].split("&")[0])
        return {"data": {"count": 23, "positions": _positions(start, min(10, 23 - start))}}
    result = api.search(tenant("lockheed"), "systems engineer", "Texas", pages=5, fetch=fetch)
    assert len(result["jobs"]) == 23 and result["total"] == 23 and result["next_start"] is None
    assert len(requested) == 3 and "domain=lockheedmartin.com" in requested[0] and "sort_by=timestamp" in requested[0]
    assert result["jobs"][0]["job_url"] == "https://lockheedmartin.eightfold.ai/careers/job/1000" and result["jobs"][0]["us"]


def test_closed_posting_is_reported_as_gone():
    with pytest.raises(LookupError):
        api.position(tenant("northrop"), "1340075191166", fetch=lambda url: {"data": None})


@pytest.mark.parametrize("title,level", [
    ("Systems Engineer - Early Career", "entry"), ("Electro Mechanical Engineer Asc - Level 1", "entry"),
    ("Systems Engineer Sr", "senior"), ("Flight Test Engineer Stf", "senior"), ("Chief Engineer", "senior"),
    ("Software Engineering Intern", "senior"), ("Manager Systems Engineering 2", "senior"),
    ("Systems Engineer", "open"), ("Radar Systems Engineer", "open"),
])
def test_title_level_is_advisory_and_recognises_common_seniority_words(title, level):
    assert api.title_level(title) == level


@pytest.mark.parametrize("locations,us", [
    (["Fort Worth, TX"], True), (["United States-California-Northridge"], True), (["King of Prussia, PA, US"], True),
    (["Fort Worth, TX", "Ottawa, ON, Canada"], False), (["Canberra, Australia"], False), ([], False),
])
def test_a_job_is_us_only_when_every_location_is(locations, us):
    assert api.is_us_job(locations) is us


# ---- saved facts ------------------------------------------------------------------------

def _settings(root, answers):
    rin = root / ".rin"
    rin.mkdir(exist_ok=True)
    (rin / "application-settings.json").write_text(json.dumps({
        "answers": answers, "answer_provenance": {key: "user_provided" for key in answers},
        "preferences": {"application_contact": {"first_name": "Ada", "last_name": "Lovelace", "email": "a@example.com"}}}),
        encoding="utf-8")


def test_an_earlier_certification_grant_carries_over_once(tmp_path):
    grant = tmp_path / ".rin" / "standing-consent" / "abc"
    grant.mkdir(parents=True)
    (grant / "grant.json").write_text(json.dumps({"value": {
        "state": "granted", "legal_name": "Ada B. Lovelace", "granted_at": 5.0,
        "template": {"agreements": ["I certify all of the information is accurate."],
                     "instructions": ["Lockheed Martin must comply with the export control laws of the United States."]}}}),
        encoding="utf-8")
    loaded = facts.load_authorization(tmp_path)
    assert loaded["legal_name"] == "Ada B. Lovelace" and len(loaded["terms"]["lockheed"]) == 2
    facts.revoke_authorization(tmp_path)          # revoking must not silently come back from the old grant
    assert facts.load_authorization(tmp_path)["legal_name"] is None


def test_accepted_text_matches_however_the_page_splits_it(tmp_path):
    facts.accept_terms(tmp_path, "lockheed", ["I certify all of the information and the resume I have provided are complete "
                                              "and accurate.", "I acknowledge falsification may be grounds to refuse employment."])
    saved = facts.load_facts(tmp_path)
    merged = ("I certify all of the information and the resume I have provided are complete and accurate.  I acknowledge "
              "falsification may be grounds to refuse employment.")
    assert facts.unaccepted_terms(saved, "lockheed", [merged]) == []
    changed = "I certify that I will also relocate at my own expense if hired."
    assert facts.unaccepted_terms(saved, "lockheed", [merged, changed]) == [changed]
    assert facts.unaccepted_terms(saved, "northrop", [merged]) == [merged]       # acceptance is per employer
    # Field hints and definitions are not something a signature commits to.
    assert facts.unaccepted_terms(saved, "lockheed", ["If YES, please select Military Branch and Military Status below."]) == []


def test_only_user_provided_answers_count_and_missing_ones_are_never_guessed(tmp_path):
    _settings(tmp_path, {"sponsorship_required": False, "citizenships": ["United States"]})
    data = json.loads((tmp_path / ".rin" / "application-settings.json").read_text(encoding="utf-8"))
    data["answers"]["work_authorization"] = "Authorized to work in the United States"      # present but not user-provided
    (tmp_path / ".rin" / "application-settings.json").write_text(json.dumps(data), encoding="utf-8")
    ctx = Context(facts=facts.load_facts(tmp_path), tenant=tenant("lockheed"))
    field = lambda label: {"label": label, "kind": "combobox", "required": True}       # noqa: E731
    assert resolve(field("Will you require sponsorship for an employment Visa?"), ctx)["option"] == [r"^no$"]
    assert resolve(field("Are you legally authorized to work in the country of the job for which you are applying?"), ctx) is None
    assert resolve(field("Are you willing to travel 25% of the time?"), ctx) is None
    # Country-specific answers are not projected onto a role outside the US.
    abroad = Context(facts=ctx.facts, tenant=ctx.tenant, us_job=False)
    assert resolve(field("Will you require sponsorship for an employment Visa?"), abroad) is None


def test_a_saved_answer_is_reused_and_scoped_by_employer_wording(tmp_path):
    _settings(tmp_path, {"prior_lockheed_work": False})
    facts.save_answer(tmp_path, "Have you ever worked for Northrop Grumman?", "No")
    saved = facts.load_facts(tmp_path)
    question = {"label": "Have you ever worked for Northrop Grumman?", "kind": "combobox", "required": True}
    assert resolve(question, Context(facts=saved, tenant=tenant("northrop")))["source"] == "your earlier answer"
    lockheed = {"label": "Have you ever worked for Lockheed Martin - either as a direct employee or contractor?",
                "kind": "combobox", "required": True}
    assert resolve(lockheed, Context(facts=saved, tenant=tenant("lockheed")))["option"] == [r"^no$"]


def test_an_option_is_chosen_only_when_it_is_unambiguous():
    options = ["A citizen of the U.S.", "A U.S. asylee", "None of the Above"]
    assert pick_option(options, [r"^a citizen of the u\.?s\.?$"]) == "A citizen of the U.S."
    assert pick_option(options, [r"u\.s\."]) is None                         # two options match
    assert pick_option(["Yes", "No"], [r"^maybe$"]) is None


# ---- the queue --------------------------------------------------------------------------

LM = "https://lockheedmartin.eightfold.ai/careers/job/996470000001"
NG = "https://jobs.northropgrumman.com/careers/job/1340070000002"


def test_asking_again_requeues_but_sent_applications_are_never_repeated(tmp_path):
    store = ApplyStore(tmp_path)
    assert [item["queued"] for item in store.request([{"job_url": LM}, {"job_url": NG}])] == [True, True]
    job = store.next_queued()
    assert job["job_id"] == "996470000001" and store.get("lockheed", "996470000001")["state"] == "working"
    store.finish("lockheed", "996470000001", "needs_answers", "1 question needs your answer.",
                 questions=[{"key": "q", "label": "Q?", "kind": "text", "options": []}])
    assert store.request([{"job_url": LM}])[0]["queued"]                    # a second ask is always meaningful
    assert store.get("lockheed", "996470000001")["questions"] == []
    store.next_queued()
    store.finish("lockheed", "996470000001", "submitted", "Confirmed.", confirmation="Thank you")
    again = store.request([{"job_url": LM}])[0]
    assert not again["queued"] and again["state"] == "submitted"
    assert store.counts()["sent"] == 1 and store.sent_since(0) == 1
    with pytest.raises(ValueError):
        store.request([{"job_url": "https://example.com/careers/job/1"}])


def test_account_wide_blockers_hold_every_queued_job_of_that_employer_and_release_together(tmp_path):
    store = ApplyStore(tmp_path)
    store.request([{"job_url": LM}, {"job_url": LM.replace("0001", "0003")}, {"job_url": NG}])
    job = store.next_queued()
    store.finish(job["tenant"], job["job_id"], "needs_sign_in", "Sign in to Lockheed Martin.")
    assert store.hold_queued("lockheed", "needs_sign_in", "Sign in to Lockheed Martin.") == 1
    assert store.counts()["by_state"] == {"needs_sign_in": 2, "queued": 1}
    assert store.next_queued()["tenant"] == "northrop"                        # the other employer keeps going
    assert store.requeue(tenant_key="lockheed") == 2
    assert store.counts()["by_state"]["queued"] == 2


def test_an_interrupted_run_is_requeued_unless_submit_was_already_clicked(tmp_path):
    store = ApplyStore(tmp_path)
    store.request([{"job_url": LM}, {"job_url": NG}])
    first = store.next_queued()
    store.stage(first["tenant"], first["job_id"], "Answering questions")
    second = store.next_queued()
    store.stage(second["tenant"], second["job_id"], "Submitting")
    assert store.recover_interrupted() == 2
    assert store.get(first["tenant"], first["job_id"])["state"] == "queued"
    assert store.get(second["tenant"], second["job_id"])["state"] == "unconfirmed"    # never resent automatically
    assert not store.request([{"job_url": NG}])[0]["queued"]


def test_earlier_self_reported_applications_are_carried_over(tmp_path):
    import sqlite3
    rin = tmp_path / ".rin"
    rin.mkdir()
    with sqlite3.connect(rin / "manual-submissions.sqlite3") as old:
        old.execute("CREATE TABLE manual_submissions(owner, job_url, title, applied_date, portal_status, reported_at)")
        old.execute("INSERT INTO manual_submissions VALUES('o', ?, 'Systems Engineer', '2026-11-09', 'Processing', 10.0)", (LM,))
    store = ApplyStore(tmp_path)
    row = store.get("lockheed", "996470000001")
    assert row["state"] == "applied_by_you" and not store.request([{"job_url": LM}])[0]["queued"]


# ---- the worker loop --------------------------------------------------------------------

class FakeApplier:
    outcomes: dict = {}
    seen: list = []

    def __init__(self, root, report=None, note=None):
        self.report = report

    def run(self, page, job, *, submit=True):
        FakeApplier.seen.append((job["job_id"], submit))
        self.report("Answering questions")
        return FakeApplier.outcomes[job["job_id"]]


@pytest.fixture
def fake_run(monkeypatch, tmp_path):
    @contextmanager
    def browser(root, *, headless, wait_seconds=120.0):
        yield object()
    FakeApplier.outcomes, FakeApplier.seen = {}, []
    monkeypatch.setattr(worker, "open_browser", browser)
    monkeypatch.setattr(worker, "Applier", FakeApplier)
    monkeypatch.setattr(worker.api, "position", lambda found, job_id: {"title": "Role " + job_id, "location": "Fort Worth, TX", "us": True})
    worker.save_settings(tmp_path, pause_seconds=0)
    return tmp_path


def test_worker_drains_the_queue_and_stops_an_employer_at_sign_in(fake_run):
    store = ApplyStore(fake_run)
    store.request([{"job_url": LM}, {"job_url": LM.replace("0001", "0003")}, {"job_url": NG}])
    FakeApplier.outcomes = {"996470000001": Outcome("needs_sign_in", "Sign in to Lockheed Martin."),
                            "1340070000002": Outcome("submitted", "Northrop Grumman confirmed the application.", confirmation="Thank you")}
    summary = worker.run_worker(fake_run, say=lambda message: None)
    assert summary == {"processed": 2, "submitted": 1, "needs_you": 1, "failed": 0, "already_applied": 0}
    # The second Lockheed job was held without opening its form.
    assert [job_id for job_id, _ in FakeApplier.seen] == ["996470000001", "1340070000002"]
    states = {row["job_id"]: row["state"] for row in store.list()}
    assert states == {"996470000001": "needs_sign_in", "996470000003": "needs_sign_in", "1340070000002": "submitted"}
    assert store.get("northrop", "1340070000002")["title"] == "Role 1340070000002"      # filled in from the posting


def test_practice_jobs_never_submit_and_the_daily_limit_is_respected(fake_run):
    store = ApplyStore(fake_run)
    worker.save_settings(fake_run, daily_limit=1)
    store.request([{"job_url": LM}], practice=True)
    store.request([{"job_url": NG}, {"job_url": NG.replace("0002", "0004")}])
    FakeApplier.outcomes = {"996470000001": Outcome("ready", "Practice run finished."),
                            "1340070000002": Outcome("submitted", "Confirmed."), "1340070000004": Outcome("submitted", "Confirmed.")}
    worker.run_worker(fake_run, say=lambda message: None)
    assert FakeApplier.seen == [("996470000001", False), ("1340070000002", True)]
    held = store.get("northrop", "1340070000004")
    assert held["state"] == "failed" and "Daily limit of 1" in held["detail"]


def test_a_stop_request_ends_the_run_and_only_one_worker_runs(fake_run):
    store = ApplyStore(fake_run)
    store.request([{"job_url": LM}, {"job_url": NG}])

    class Stopper(FakeApplier):
        def run(self, page, job, *, submit=True):
            launch.request_stop(fake_run)
            return Outcome("failed", "The page did not load.")
    worker.Applier = Stopper
    with launch.worker_lock(fake_run) as held:
        assert held and worker.run_worker(fake_run, say=lambda message: None)["already_running"]
    worker.run_worker(fake_run, say=lambda message: None)
    assert store.counts()["by_state"] == {"failed": 1, "queued": 1}           # the second job stays queued for next time
    assert not launch.worker_running(fake_run)


# ---- applications already on the employer account ---------------------------------------

ON_FILE = {"title": "Systems Engineer", "location": "Orlando, FL", "applied_on": "Nov 13 2026", "applied_at": 1794610609}


def test_applications_on_the_account_are_never_applied_to_again(tmp_path):
    store = ApplyStore(tmp_path)
    ids = {name: f"99647000001{index}" for index, name in enumerate(["new", "queued", "failed", "unconfirmed", "sent", "working"])}
    store.request([{"tenant": "lockheed", "job_id": ids[name]} for name in ("queued", "failed", "unconfirmed", "sent", "working")])
    store.finish("lockheed", ids["failed"], "failed", "The page did not load.")
    store.finish("lockheed", ids["unconfirmed"], "unconfirmed", "No confirmation appeared.")
    store.finish("lockheed", ids["sent"], "submitted", "Confirmed.", confirmation="Thank you")
    with store._connect() as database:
        database.execute("UPDATE applications SET state='working' WHERE job_id=?", (ids["working"],))

    changed = store.record_applied("lockheed", [{"job_id": job_id, **ON_FILE} for job_id in ids.values()] + [{"job_id": "not-a-job"}])
    assert changed == 4                                               # new, queued, failed, unconfirmed
    states = {name: store.get("lockheed", job_id)["state"] for name, job_id in ids.items()}
    assert states == {"new": "already_applied", "queued": "already_applied", "failed": "already_applied",
                      "unconfirmed": "submitted", "sent": "submitted", "working": "working"}
    added = store.get("lockheed", ids["new"])
    assert added["title"] == "Systems Engineer" and "applied on Nov 13 2026" in added["detail"]
    assert store.get("lockheed", ids["unconfirmed"])["detail"].startswith("Confirmed: Lockheed Martin has your application")
    assert store.get("lockheed", ids["sent"])["detail"] == "Confirmed."     # Rin's own record is left as it was
    assert not store.request([{"tenant": "lockheed", "job_id": ids["new"]}])[0]["queued"]
    assert store.record_applied("lockheed", [{"job_id": ids["new"], **ON_FILE}]) == 0     # reading the list again changes nothing
    assert store.sent_since(0) == 2                                   # jobs applied by hand do not count against Rin's daily limit


def test_the_worker_skips_jobs_already_on_the_account_without_opening_their_forms(fake_run, monkeypatch):
    store = ApplyStore(fake_run)
    store.request([{"job_url": LM}, {"job_url": LM.replace("0001", "0003")}, {"job_url": NG}])
    read = []

    def account(page, found, target):
        read.append(found.key)
        if found.key != "lockheed":
            return None                                               # signed out of the other employer: nothing known
        return target.record_applied("lockheed", [{"job_id": "996470000001", **ON_FILE}])
    monkeypatch.setattr(worker, "sync_applied", account)
    FakeApplier.outcomes = {"996470000003": Outcome("already_applied", "Lockheed Martin has your application on file."),
                            "1340070000002": Outcome("submitted", "Confirmed.")}
    said = []
    summary = worker.run_worker(fake_run, say=said.append)
    assert [job_id for job_id, _ in FakeApplier.seen] == ["996470000003", "1340070000002"]
    assert read == ["lockheed", "northrop"]                           # each account is read once per run
    assert summary == {"processed": 2, "submitted": 1, "needs_you": 0, "failed": 0, "already_applied": 2}
    assert store.get("lockheed", "996470000001")["state"] == "already_applied"
    assert any("1 job skipped: Lockheed Martin already has your application" in line for line in said)


def test_a_closed_browser_window_is_reopened_once_and_then_the_run_stops(monkeypatch, tmp_path):
    opened = []

    class Window:
        def __init__(self):
            self.closed = False

        def is_closed(self):
            return self.closed

    @contextmanager
    def browser(root, *, headless, wait_seconds=120.0):
        opened.append(Window())
        yield opened[-1]

    class Closer:
        seen: list = []

        def __init__(self, root, report=None, note=None):
            pass

        def run(self, page, job, *, submit=True):
            Closer.seen.append(job["job_id"])
            if len(Closer.seen) in (1, 3):                              # the user closes the window twice
                page.closed = True
                return Outcome("failed", "Rin's browser window was closed before she finished this job. Nothing was sent.")
            return Outcome("submitted", "Confirmed.")
    monkeypatch.setattr(worker, "open_browser", browser)
    monkeypatch.setattr(worker, "Applier", Closer)
    monkeypatch.setattr(worker, "sync_applied", lambda page, found, target: None)
    worker.save_settings(tmp_path, pause_seconds=0)
    store = ApplyStore(tmp_path)
    jobs = [{"tenant": "lockheed", "job_id": f"99647000002{index}", "title": f"Role {index}"} for index in range(4)]
    store.request(jobs)
    summary = worker.run_worker(tmp_path, say=lambda message: None)
    # First close: the same job is started again in a new window. Second close: Rin stops and says why.
    assert Closer.seen == ["996470000020", "996470000020", "996470000021"] and len(opened) == 2
    states = [store.get("lockheed", job["job_id"])["state"] for job in jobs]
    assert states == ["submitted", "failed", "failed", "failed"] and summary["submitted"] == 1 and summary["failed"] == 3
    assert "closed again" in store.get("lockheed", "996470000023")["detail"]


# ---- shutting down ---------------------------------------------------------------------

def _background(tmp_path, name, *arguments):
    """A stand-in for one of Rin's background processes (same command-line shape)."""
    import subprocess
    import sys
    process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)", *arguments])
    (tmp_path / ".rin" / "apply").mkdir(parents=True, exist_ok=True)
    (tmp_path / ".rin" / "apply" / f"{name}.pid").write_text(str(process.pid), encoding="ascii")
    return process


def test_stop_now_ends_rins_worker_and_check_and_puts_the_interrupted_job_back(tmp_path):
    store = ApplyStore(tmp_path)
    store.request([{"job_url": LM}, {"job_url": NG}])
    first = store.next_queued()
    store.stage(first["tenant"], first["job_id"], "Answering questions")
    worker_process = _background(tmp_path, "worker", "-m", "autonomy.eightfold", "worker")
    check_process = _background(tmp_path, "scout", "-m", "autonomy.eightfold", "scout")
    try:
        result = launch.stop_now(tmp_path)
        assert result["worker"] and result["checks"] and result["recovered"] == 1
        assert worker_process.wait(timeout=10) is not None and check_process.wait(timeout=10) is not None
        assert store.counts()["by_state"] == {"queued": 2}                 # nothing was sent, so nothing is lost
        assert not launch.stop_requested(tmp_path)
    finally:
        for process in (worker_process, check_process):
            process.kill()


def test_stop_now_never_touches_a_process_that_is_not_rins(tmp_path):
    stranger = _background(tmp_path, "worker", "some", "other", "program")      # a reused process id, say
    try:
        assert launch.stop_now(tmp_path)["worker"] is False
        assert stranger.poll() is None
    finally:
        stranger.kill()


def test_a_job_stopped_on_the_submit_step_is_never_resent_automatically(tmp_path):
    store = ApplyStore(tmp_path)
    store.request([{"job_url": LM}])
    job = store.next_queued()
    store.stage(job["tenant"], job["job_id"], "Submitting")
    launch.stop_now(tmp_path)
    assert store.get(job["tenant"], job["job_id"])["state"] == "unconfirmed"


def test_the_background_status_refresh_is_a_setting_that_stays_off_once_turned_off(tmp_path):
    assert worker.load_settings(tmp_path)["refresh_statuses"] is True
    assert worker.save_settings(tmp_path, refresh_statuses=False)["refresh_statuses"] is False
    assert worker.save_settings(tmp_path, daily_limit=10) == {"show_browser": True, "daily_limit": 10, "pause_seconds": 8,
                                                              "refresh_statuses": False}


# ---- a careers site that limits how fast it is read -------------------------------------

def test_a_refused_request_is_told_apart_from_a_posting_that_is_gone(monkeypatch):
    from urllib.error import HTTPError

    def refuse(code):
        def urlopen(request, timeout=0):
            raise HTTPError(request.full_url, code, "no", {"Retry-After": "30"}, None)
        return urlopen
    monkeypatch.setattr(api, "_MIN_GAP", 0)
    monkeypatch.setattr(api, "urlopen", refuse(403))
    with pytest.raises(api.SiteBusy) as blocked:
        api.position(tenant("lockheed"), "996470000001")
    assert blocked.value.status == 403 and blocked.value.retry_after == 30 and "HTTP 403" in str(blocked.value)
    monkeypatch.setattr(api, "urlopen", refuse(404))
    with pytest.raises(LookupError):
        api.position(tenant("lockheed"), "996470000001")


def test_a_search_cut_short_by_the_site_keeps_the_pages_it_already_read():
    def fetch(url):
        start = int(url.split("start=")[1].split("&")[0])
        if start >= 20:
            raise api.SiteBusy(429)
        return {"data": {"count": 55, "positions": [{"id": 996470000100 + start + n, "name": "Systems Engineer",
                                                      "locations": ["Denver, CO"]} for n in range(10)]}}
    result = api.search(tenant("lockheed"), "systems engineer", pages=5, fetch=fetch)
    assert len(result["jobs"]) == 20 and result["next_start"] == 20 and result["partial"]
    with pytest.raises(api.SiteBusy):                       # nothing read at all: the caller is told why
        api.search(tenant("lockheed"), "systems engineer", start=20, pages=2, fetch=fetch)


# ---- signing in inside Rin's own window --------------------------------------------------

def test_with_her_window_showing_rin_waits_for_the_sign_in_and_then_carries_on(fake_run, monkeypatch):
    store = ApplyStore(fake_run)
    store.request([{"job_url": LM}, {"job_url": LM.replace("0001", "0003")}])
    waited, stages = [], []

    def user_signs_in(page, found, *, timeout, stop=None):
        waited.append(found.key)
        stages.append(store.get("lockheed", "996470000001")["stage"])
        return page

    class SignedOutFirst(FakeApplier):
        def run(self, page, job, *, submit=True):
            FakeApplier.seen.append((job["job_id"], submit))
            return Outcome("needs_sign_in", "Sign in to Lockheed Martin.") if not waited else Outcome("submitted", "Confirmed.")
    monkeypatch.setattr(worker, "wait_for_sign_in", user_signs_in)
    monkeypatch.setattr(worker, "Applier", SignedOutFirst)
    read = []
    monkeypatch.setattr(worker, "sync_applied", lambda page, found, target: read.append(found.key))
    summary = worker.run_worker(fake_run, say=lambda message: None)
    # One wait, in the same window; then the same job again, then the next one.
    assert waited == ["lockheed"] and stages == ["Waiting for you to sign in to Lockheed Martin in Rin's Chrome window"]
    assert [job_id for job_id, _ in FakeApplier.seen] == ["996470000001", "996470000001", "996470000003"]
    assert summary["submitted"] == 2 and summary["needs_you"] == 0
    assert read == ["lockheed", "lockheed"]            # the account's applications are read again once signed in
    assert any("You signed in" in event["message"] for event in store.events("lockheed", "996470000001"))


def test_no_sign_in_within_the_wait_leaves_the_jobs_for_the_sign_in_button(fake_run, monkeypatch):
    store = ApplyStore(fake_run)
    store.request([{"job_url": LM}, {"job_url": LM.replace("0001", "0003")}])
    waited = []
    monkeypatch.setattr(worker, "wait_for_sign_in", lambda page, found, *, timeout, stop=None: waited.append(found.key))
    FakeApplier.outcomes = {"996470000001": Outcome("needs_sign_in", "Sign in to Lockheed Martin.")}
    summary = worker.run_worker(fake_run, say=lambda message: None)
    assert waited == ["lockheed"] and summary["needs_you"] == 1
    assert {row["job_id"]: row["state"] for row in store.list()} == {"996470000001": "needs_sign_in", "996470000003": "needs_sign_in"}


def test_a_hidden_browser_never_waits_for_a_sign_in_nobody_can_see(fake_run, monkeypatch):
    store = ApplyStore(fake_run)
    store.request([{"job_url": LM}])
    monkeypatch.setattr(worker, "wait_for_sign_in", lambda *args, **kwargs: pytest.fail("nothing to sign in to"))
    FakeApplier.outcomes = {"996470000001": Outcome("needs_sign_in", "Sign in to Lockheed Martin.")}
    worker.run_worker(fake_run, headless=True, say=lambda message: None)
    assert store.get("lockheed", "996470000001")["state"] == "needs_sign_in"


# ---- a form that stops Rin stays on screen ----------------------------------------------

QUESTION = {"key": "willing to travel?", "label": "Willing to travel?", "kind": "choice", "options": ["Yes", "No"],
            "required": True, "reason": ""}


class FormWindow:
    """Rin's visible window with one job's application form on screen."""

    def __init__(self, job_id="996470000001"):
        self.url = f"https://lockheedmartin.eightfold.ai/careers/apply?pid={job_id}&domain=lockheedmartin.com"
        self.closed, self.confirmed, self.waits, self.you = False, False, 0, None
        self.context, self.first = self, self
        self.pages = [self]

    def is_closed(self):
        return self.closed

    def evaluate(self, script, *arguments):
        return True                      # the Submit button is there

    def locator(self, selector):
        return self

    def is_visible(self):                # the employer's confirmation
        return self.confirmed

    def wait_for_timeout(self, milliseconds):
        self.waits += 1
        if self.you is not None:
            self.you(self)


class Asker:
    """Stops on a question the first time; finishes once the job comes back."""
    seen: list = []
    first = Outcome("needs_answers", "1 question needs your answer.", questions=[QUESTION])

    def __init__(self, root, report=None, note=None):
        pass

    def run(self, page, job, *, submit=True, resume=False):
        Asker.seen.append((job["job_id"], resume))
        mine = [entry for entry in Asker.seen if entry[0] == job["job_id"]]
        return Outcome(Asker.first.state, Asker.first.detail, questions=list(Asker.first.questions)) if len(mine) == 1 \
            else Outcome("submitted", "Confirmed.")


@pytest.fixture
def open_form(monkeypatch, tmp_path):
    window = FormWindow()

    @contextmanager
    def browser(root, *, headless, wait_seconds=120.0):
        yield window
    Asker.seen, Asker.first = [], Outcome("needs_answers", "1 question needs your answer.", questions=[QUESTION])
    monkeypatch.setattr(worker, "open_browser", browser)
    monkeypatch.setattr(worker, "Applier", Asker)
    monkeypatch.setattr(worker, "sync_applied", lambda page, found, target: None)
    worker.save_settings(tmp_path, pause_seconds=0)
    store = ApplyStore(tmp_path)
    store.request([{"tenant": "lockheed", "job_id": "996470000001", "title": "Role 1"}])
    return tmp_path, store, window


def test_a_form_that_stops_rin_stays_open_and_she_carries_on_in_it_once_you_answer(open_form):
    root, store, window = open_form
    seen_while_open = []

    def you_answer_in_the_app(page):
        if page.waits == 2:
            seen_while_open.append(store.get("lockheed", "996470000001"))
            facts.save_answer(root, QUESTION["label"], "Yes")
            store.requeue(states=("needs_answers",))
    window.you = you_answer_in_the_app
    summary = worker.run_worker(root, say=lambda message: None)
    # While she waited the job was listed as needing your answer, questions included, and said the window was open.
    waiting = seen_while_open[0]
    assert waiting["state"] == "needs_answers" and waiting["questions"] == [QUESTION]
    assert "keeps her window on this form for 15 minutes" in waiting["detail"]
    # Then the same job again, in the same form, and it counts once - as sent.
    assert Asker.seen == [("996470000001", False), ("996470000001", True)]
    assert store.get("lockheed", "996470000001")["state"] == "submitted"
    assert summary == {"processed": 1, "submitted": 1, "needs_you": 0, "failed": 0, "already_applied": 0}
    assert not launch.worker_running(root)


def test_finishing_the_open_form_yourself_is_recorded_and_rin_does_not_touch_it_again(open_form):
    root, store, window = open_form
    Asker.first = Outcome("failed", "Still empty: Willing to travel?. ")

    def you_press_submit(page):
        if page.waits == 3:
            page.url = "https://lockheedmartin.eightfold.ai/careers/apply/success"
            page.confirmed = True
    window.you = you_press_submit
    summary = worker.run_worker(root, say=lambda message: None)
    row = store.get("lockheed", "996470000001")
    assert row["state"] == "applied_by_you" and row["detail"] == worker.SENT_BY_YOU and row["submitted_at"]
    assert Asker.seen == [("996470000001", False)] and summary["failed"] == 0 and summary["needs_you"] == 0
    assert any("finish it there yourself" in event["message"] for event in store.events("lockheed", "996470000001"))


def test_a_confirmation_for_some_other_job_in_the_window_is_not_taken_for_this_one(open_form, monkeypatch):
    root, store, window = open_form

    def you_send_another_job(page):
        if page.waits == 1:
            page.url = "https://lockheedmartin.eightfold.ai/careers/apply?pid=996470000777&domain=lockheedmartin.com"
        elif page.waits == 2:
            page.url = "https://lockheedmartin.eightfold.ai/careers/apply/success"
            page.confirmed = True
        elif page.waits == 4:
            launch.request_stop(root)
    window.you = you_send_another_job
    worker.run_worker(root, say=lambda message: None)
    assert store.get("lockheed", "996470000001")["state"] == "needs_answers"


def test_the_open_form_is_given_up_on_stop_a_closed_window_the_time_limit_or_new_work(open_form, monkeypatch):
    root, store, window = open_form
    window.you = lambda page: launch.request_stop(root)                       # Stop in the app
    worker.run_worker(root, say=lambda message: None)
    assert store.get("lockheed", "996470000001")["state"] == "needs_answers" and Asker.seen == [("996470000001", False)]

    def close(page):
        page.closed = True
    for give_up, limit in ((close, 900), (None, 0)):                           # the window is closed; nobody comes
        Asker.seen, window.closed, window.waits, window.you = [], False, 0, give_up
        monkeypatch.setattr(worker, "HOLD_SECONDS", limit)
        store.request([{"tenant": "lockheed", "job_id": "996470000001"}])
        summary = worker.run_worker(root, say=lambda message: None)
        assert store.get("lockheed", "996470000001")["state"] == "needs_answers" and summary["needs_you"] == 1
        assert Asker.seen == [("996470000001", False)]
    assert any("then closed her window" in event["message"] for event in store.events("lockheed", "996470000001"))

    # Another job is queued while she waits: she gets on with it; the first one still waits for your answer.
    Asker.seen, window.closed, window.waits = [], False, 0
    monkeypatch.setattr(worker, "HOLD_SECONDS", 900)
    window.you = lambda page: page.waits == 1 and store.request([{"tenant": "lockheed", "job_id": "996470000005", "title": "Role 5"}])
    store.request([{"tenant": "lockheed", "job_id": "996470000001"}])
    worker.run_worker(root, say=lambda message: None)
    assert [entry[0] for entry in Asker.seen] == ["996470000001", "996470000005"]
    assert store.get("lockheed", "996470000001")["state"] == "needs_answers"


def test_rin_does_not_wait_on_a_form_while_other_jobs_are_queued_or_her_window_is_hidden(open_form):
    root, store, window = open_form
    store.request([{"tenant": "lockheed", "job_id": "996470000005", "title": "Role 5"}])
    window.you = lambda page: pytest.fail("she must not wait here")
    summary = worker.run_worker(root, say=lambda message: None)
    first = store.get("lockheed", "996470000001")
    assert first["state"] == "needs_answers" and first["detail"] == "1 question needs your answer."
    # (The second job asks something too; its form is not the one on screen, so no waiting there either.)
    assert summary["needs_you"] == 2 and [entry[0] for entry in Asker.seen] == ["996470000001", "996470000005"]

    Asker.seen = []
    store.request([{"tenant": "lockheed", "job_id": "996470000001"}])
    worker.run_worker(root, headless=True, say=lambda message: None)          # hidden browser: nothing to look at
    assert Asker.seen == [("996470000001", False)] and store.get("lockheed", "996470000001")["detail"] == "1 question needs your answer."
