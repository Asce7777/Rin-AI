"""Fit scoring and auto-apply: rules from saved facts, a stand-in for the local model, no network."""
from __future__ import annotations

import json
import time

import pytest

from autonomy.eightfold import facts as facts_module, match, scout
from autonomy.eightfold.answers import Context, resolve
from autonomy.eightfold.store import ApplyStore, status_kind
from autonomy.eightfold.tenants import TENANTS

POSTING = """Standard Job Description
You will integrate and test spacecraft subsystems and verify requirements.

Basic Qualifications

• Bachelor's degree in engineering or a related technical field
• 2+ years of relevant experience
• Experience with MATLAB or Simulink
• Ability to obtain a Secret security clearance.

Desired Skills

Experience with DOORS
10 years of leadership experience
"""


def make_root(tmp_path, **criteria):
    rin = tmp_path / ".rin"
    rin.mkdir(exist_ok=True)
    resume = tmp_path / "resume.pdf"
    resume.write_bytes(b"%PDF-1.4 test")
    (rin / "job-profile.json").write_text(json.dumps({
        "source": str(resume), "sha256": "0" * 64, "text": "M.S. Mechanical Engineering. Thesis used MATLAB and Simulink.",
        "preferences": {"target_families": ["test_integration", "controls"]}}), encoding="utf-8")
    answers = {"citizenships": ["United States"], "current_clearance": "None currently held"}
    (rin / "application-settings.json").write_text(json.dumps({
        "version": 1, "answers": answers, "answer_provenance": {key: "user_provided" for key in answers},
        "preferences": {"application_contact": {"first_name": "Ada", "last_name": "Lovelace", "email": "person@example.com"}}}),
        encoding="utf-8")
    return match.save_criteria(tmp_path, degree="master", degree_field="Mechanical Engineering", years_experience=0,
                               **{"interests": ["systems integration and test"], "searches": ["test engineer"], **criteria})


def model(interest=85, unmet=()):
    """Stands in for the local model: meets every line it is asked about except `unmet`."""
    asked = []

    def judge(prompt):
        asked.append(prompt)
        numbers = [int(line.split(".")[0]) for line in prompt.split("QUALIFICATIONS TO JUDGE")[1].splitlines()
                   if line[:1].isdigit()]
        return {"qualifications": [{"n": n, "met": n not in unmet, "reason": "from the resume"} for n in numbers],
                "interest": interest, "interest_reason": "integration and test work"}
    judge.asked = asked
    return judge


def test_first_use_starts_from_the_interests_saved_with_the_resume(tmp_path):
    (tmp_path / ".rin").mkdir()
    (tmp_path / ".rin" / "job-profile.json").write_text(json.dumps({"preferences": {"target_families": ["gnc", "systems"]}}),
                                                        encoding="utf-8")
    criteria = match.load_criteria(tmp_path)
    assert criteria["interests"] == ["guidance, navigation and control", "systems engineering"]
    assert criteria["auto_apply"] is False and criteria["min_interest"] == 70 and criteria["min_qualifications"] == 70
    assert match.criteria_problems(criteria) == ["Choose your highest degree."]


def test_only_the_basic_qualifications_are_read_from_a_posting():
    bullets, duties = match.qualifications(POSTING)
    assert bullets == ["Bachelor's degree in engineering or a related technical field", "2+ years of relevant experience",
                       "Experience with MATLAB or Simulink", "Ability to obtain a Secret security clearance."]
    assert "integrate and test spacecraft" in duties and "DOORS" not in duties
    assert match.qualifications("No such section here")[0] == []


@pytest.mark.parametrize("line,met,kind", [
    ("Bachelor's degree in Electrical Engineering from an accredited institution", True, "degree"),
    ("2+ years of relevant experience", True, "experience"),                       # a Master's counts for 2 years
    ("5 or more years of experience with radar", False, "experience"),
    ("Bachelors degree with 2 years of experience; or no experience required with a related Masters degree", True, "degree"),
    ("BS degree and 5 years of experience, MS and 3 years, or PhD and 0 years", False, "degree"),
    ("PhD in physics", False, "degree"),
    ("Ability to obtain a Secret security clearance", True, "clearance"),
    ("Must be a US Citizen; this position will require a government security clearance", True, "clearance"),
    ("DOD active Secret clearance required to start", False, "clearance"),
    ("No clearance required prior to start", True, "clearance"),
    ("Must be a U.S. citizen", True, "citizenship"),
])
def test_degree_experience_clearance_and_citizenship_lines_are_decided_by_rule(line, met, kind):
    criteria = {**match.DEFAULTS, "degree": "master", "years_experience": 0}
    verdict = match.judge_by_rule(line, criteria, us_citizen=True, has_clearance=False, required_degree=2)
    assert verdict["met"] is met and verdict["kind"] == kind and verdict["why"]


@pytest.mark.parametrize("line", ["Experience with MATLAB", "Proficient in MS Office", "Must be at least 18 years of age"])
def test_everything_else_is_left_to_reading_the_resume(line):
    criteria = {**match.DEFAULTS, "degree": "master", "years_experience": 0}
    assert match.judge_by_rule(line, criteria, us_citizen=True, has_clearance=False, required_degree=2) is None


def test_a_bachelors_holder_does_not_get_the_masters_experience_credit():
    criteria = {**match.DEFAULTS, "degree": "bachelor", "years_experience": 1}
    verdict = match.judge_by_rule("2+ years of relevant experience", criteria, us_citizen=True, has_clearance=False, required_degree=2)
    assert verdict["met"] is False and "you have 1" in verdict["why"]


def test_a_fitting_posting_is_a_match_and_says_why_line_by_line(tmp_path):
    criteria = make_root(tmp_path)
    judge = model()
    fit = match.evaluate({"title": "Systems Integration/Test Engineer - E2", "description": POSTING}, criteria, tmp_path, judge=judge)
    assert fit["eligible"] and fit["qualification_score"] == 100 and fit["interest"] == 85 and fit["level_ok"]
    assert [(line["by"], line["met"]) for line in fit["qualifications"]] == [("rule", True), ("rule", True), ("model", True), ("rule", True)]
    assert "Match" in fit["summary"]
    # The model saw the resume and only the lines the rules could not settle (plus the degree's field of study).
    prompt = judge.asked[0]
    assert "Thesis used MATLAB" in prompt and "3. Experience with MATLAB" in prompt
    asked = prompt.split("QUALIFICATIONS TO JUDGE")[1]
    assert "Bachelor's degree" not in asked and "2+ years" not in asked      # "engineering or a related field" needs no judgement


def test_low_interest_or_missing_qualifications_are_not_a_match(tmp_path):
    criteria = make_root(tmp_path)
    job = {"title": "Systems Integration/Test Engineer - E2", "description": POSTING}
    fit = match.evaluate(job, criteria, tmp_path, judge=model(interest=40))
    assert not fit["eligible"] and "40% match for what you want" in fit["summary"]
    fit = match.evaluate(job, {**criteria, "min_qualifications": 90}, tmp_path, judge=model(unmet=(3,)))
    assert not fit["eligible"] and fit["qualification_score"] == 75 and "75% of the basic qualifications" in fit["summary"]
    # A degree line naming one specific other field is the model's call; a mismatch fails the degree line itself.
    specific = {**job, "description": POSTING.replace("in engineering or a related technical field", "in Electrical Engineering")}
    judge = model(unmet=(1,))
    fit = match.evaluate(specific, criteria, tmp_path, judge=judge)
    assert "1. [degree field only] Bachelor's degree in Electrical Engineering" in judge.asked[0]
    assert not fit["eligible"] and not fit["level_ok"]
    assert match.evaluate(specific, criteria, tmp_path, judge=model())["eligible"]


def test_jobs_the_rules_rule_out_never_reach_the_model(tmp_path):
    criteria = make_root(tmp_path)
    judge = model()
    senior = match.evaluate({"title": "Systems Engineer Sr - E4", "description": POSTING}, criteria, tmp_path, judge=judge)
    too_much = match.evaluate({"title": "Radar Engineer", "description": POSTING.replace("2+ years", "8+ years")},
                              criteria, tmp_path, judge=judge)
    cleared = match.evaluate({"title": "Test Engineer", "description": "Basic Qualifications\nActive TS/SCI clearance\nMust hold a current polygraph"},
                             criteria, tmp_path, judge=judge)
    unreadable = match.evaluate({"title": "Test Engineer", "description": "Come work with us."}, criteria, tmp_path, judge=judge)
    assert judge.asked == []
    assert not senior["eligible"] and "senior or intern title" in senior["summary"]
    assert not too_much["eligible"] and "requires 8 years of experience" in too_much["summary"]
    assert not cleared["eligible"] and cleared["qualification_score"] == 0
    assert not unreadable["eligible"] and "no basic qualifications" in unreadable["summary"]


def test_without_the_model_nothing_is_called_a_match(tmp_path):
    criteria = make_root(tmp_path)

    def down(prompt):
        raise match.ModelUnavailable("Rin's language model did not answer.")
    with pytest.raises(match.ModelUnavailable):
        match.evaluate({"title": "Test Engineer", "description": POSTING}, criteria, tmp_path, judge=down)


# ---- auto-apply ---------------------------------------------------------------------------

def site(now):
    """Three postings on a pretend employer site: one fits, one asks for 8 years, one is senior."""
    jobs = {
        "996470000101": ("Systems Integration/Test Engineer - E2", POSTING, now - 86400),
        "996470000102": ("Radar Engineer", POSTING.replace("2+ years", "8+ years"), now - 2 * 86400),
        "996470000103": ("Systems Engineer Sr", POSTING, now - 3 * 86400),
        "996470000104": ("Test Engineer", POSTING, now - 40 * 86400),                 # too old
        "996470000105": ("Controls Engineer", POSTING, now - 4 * 86400),              # outside the U.S.
    }
    searched = []

    def search(found, query, location, *, pages=1, start=0):
        searched.append((found.key, query))
        listed = [{"tenant": found.key, "employer": found.employer, "job_id": job_id, "title": title, "location": "Denver, CO",
                   "posted_ts": posted, "us": job_id != "996470000105", "job_url": found.job_url(job_id),
                   "level": "senior" if "Sr" in title else "open"} for job_id, (title, _, posted) in jobs.items()]
        return {"total": len(listed), "jobs": listed if found.key == "lockheed" else [], "next_start": None}

    def position(found, job_id):
        return {"title": jobs[job_id][0], "location": "Denver, CO", "description": jobs[job_id][1]}
    return search, position, searched


def test_a_check_scores_new_postings_but_queues_nothing_while_auto_apply_is_off(tmp_path):
    make_root(tmp_path)
    facts_module.set_legal_name(tmp_path, "Ada B. Lovelace")
    search, position, searched = site(time.time())
    started = []
    summary = scout.run_scout(tmp_path, say=lambda message: None, judge=model(), search=search, position=position,
                              start_worker=started.append)
    assert summary["checked"] == 2 and summary["matched"] == 1 and summary["queued"] == 0 and summary["waiting"] == 1
    assert "Auto-apply is off" in summary["message"] and started == []
    assert ApplyStore(tmp_path).counts()["active"] == 0
    assert ("lockheed", "test engineer") in searched and ("northrop", "test engineer") in searched
    # The scores are kept, so the Find list can show them and the next check does not redo them.
    scores = ApplyStore(tmp_path).fit_scores(match.criteria_key(match.load_criteria(tmp_path)))
    assert scores == {"lockheed/996470000101": [True, 100, 85], "lockheed/996470000102": [False, None, None]}
    again = scout.run_scout(tmp_path, say=lambda message: None, judge=model(), search=search, position=position)
    assert again["checked"] == 0 and again["waiting"] == 1


def test_with_auto_apply_on_matches_are_queued_within_the_daily_limit_and_never_twice(tmp_path):
    make_root(tmp_path, auto_apply=True)
    facts_module.set_legal_name(tmp_path, "Ada B. Lovelace")
    search, position, _ = site(time.time())
    started = []
    summary = scout.run_scout(tmp_path, say=lambda message: None, judge=model(), search=search, position=position,
                              start_worker=started.append)
    store = ApplyStore(tmp_path)
    assert summary["queued"] == 1 and len(started) == 1 and "1 match queued" in summary["message"]
    row = store.get("lockheed", "996470000101")
    assert row["state"] == "queued" and not row["practice"]
    assert any("Queued by auto-apply" in event["message"] for event in store.events("lockheed", "996470000101"))
    assert store.get("lockheed", "996470000102") is None and store.get("lockheed", "996470000103") is None
    assert scout.last_pass(store)["queued"] == 1
    # A second check finds nothing new: the job is already in the queue.
    again = scout.run_scout(tmp_path, say=lambda message: None, judge=model(), search=search, position=position,
                            start_worker=started.append)
    assert again["queued"] == 0 and len(started) == 1


def test_a_check_says_what_is_missing_instead_of_guessing(tmp_path):
    make_root(tmp_path, auto_apply=True)
    match.save_criteria(tmp_path, degree="")
    summary = scout.run_scout(tmp_path, say=lambda message: None, judge=model(), search=site(time.time())[0])
    assert "Choose your highest degree" in summary["message"] and summary["queued"] == 0

    make_root(tmp_path, auto_apply=True)
    search, position, _ = site(time.time())

    def down(prompt):
        raise match.ModelUnavailable("Rin's language model did not answer.")
    summary = scout.run_scout(tmp_path, say=lambda message: None, judge=down, search=search, position=position)
    assert "language model did not answer" in summary["message"] and ApplyStore(tmp_path).counts()["active"] == 0


# ---- the employer's status, and answers you gave -------------------------------------------

@pytest.mark.parametrize("status,kind", [
    ("Thank you for applying.", "received"), ("Rejected", "rejected"), ("Position Closed", "closed"),
    ("Your Next Step: Additional information needed.", "action"), ("We are currently reviewing all applications.", "review"), ("", "")])
def test_employer_status_wording_is_sorted_into_what_it_means_for_you(status, kind):
    assert status_kind(status) == kind


def test_status_changes_on_the_account_are_kept_with_the_application(tmp_path):
    store = ApplyStore(tmp_path)
    item = {"job_id": "996470000201", "title": "Systems Engineer", "applied_on": "Nov 13 2026", "applied_at": 1794610609}
    store.record_applied("lockheed", [{**item, "status": "Thank you for applying."}])
    row = store.get("lockheed", "996470000201")
    assert row["status"] == "Thank you for applying." and row["status_kind"] == "received"
    assert store.record_applied("lockheed", [{**item, "status": "Rejected"}]) == 0            # same application, new status
    row = store.get("lockheed", "996470000201")
    assert row["state"] == "already_applied" and row["status_kind"] == "rejected"
    assert any("changed the status to: Rejected" in event["message"] for event in store.events("lockheed", "996470000201"))


def test_your_own_answer_to_a_question_beats_the_built_in_rule(tmp_path):
    # A form whose options the built-in answer does not fit asks you; what you say must then be used,
    # or the same question comes back forever.
    make_root(tmp_path)
    field = {"label": "Sex", "kind": "combobox", "required": True}
    context = Context(facts=facts_module.load_facts(tmp_path), tenant=TENANTS["lockheed"], us_job=True)
    assert resolve(field, context) is None or resolve(field, context)["source"] == "saved facts"
    facts_module.save_answer(tmp_path, "Sex", "Male")
    context = Context(facts=facts_module.load_facts(tmp_path), tenant=TENANTS["lockheed"], us_job=True)
    answer = resolve(field, context)
    assert answer["source"] == "your earlier answer" and answer["option"] == ["^male$"]


@pytest.mark.parametrize("line,is_open", [
    ("Bachelor's degree in engineering or a related technical field", True),
    ("Bachelor's degree in Electrical Engineering from an accredited college or a related discipline", True),
    ("Bachelors or Masters degree in Mechanical Engineering", True),                     # names your own field
    ("Bachelor's degree with 2 years of experience; Master's degree with 0 years", True),  # names no field
    ("Bachelor of Science in a STEM discipline", True),
    ("Bachelor's degree in Electrical Engineering", False),
    ("Bachelor's degree in Computer Science", False),
])
def test_a_degree_line_needs_judgement_only_when_it_names_a_specific_other_field(line, is_open):
    assert match.field_is_open(line, {"degree_field": "Mechanical Engineering"}) is is_open


@pytest.mark.parametrize("title,level", [
    ("College Student - Technical - N3", "senior"), ("(Skillbridge) - Engineering Technician - 4", "senior"),
    ("Research Engineering Asc Mgr - L4", "senior"), ("Electronics Engineer - 3", "senior"),
    ("Electronics Engineer - 2", "open"), ("Engineer Propulsion - Lvl 1/2", "open"),
    ("Asc Member Engineering Stf", "entry"), ("Mechanical Engineer - E2", "open"), ("Systems Engineer Sr", "senior"),
])
def test_student_management_and_late_career_titles_are_never_treated_as_entry_level(title, level):
    from autonomy.eightfold.api import title_level
    assert title_level(title) == level


def test_auto_apply_stays_under_an_employers_cap_on_open_applications(tmp_path, monkeypatch):
    import dataclasses
    make_root(tmp_path, auto_apply=True)
    facts_module.set_legal_name(tmp_path, "Ada B. Lovelace")
    capped = {**TENANTS, "lockheed": dataclasses.replace(TENANTS["lockheed"], active_limit=2)}
    monkeypatch.setattr(scout, "TENANTS", capped)
    store = ApplyStore(tmp_path)
    store.record_applied("lockheed", [
        {"job_id": "996470000301", "title": "Open one", "status": "Under Consideration"},
        {"job_id": "996470000302", "title": "Open two", "status": "Thank you for applying."},
        {"job_id": "996470000303", "title": "Ended", "status": "Rejected"}])            # an ended application does not count
    search, position, _ = site(time.time())
    summary = scout.run_scout(tmp_path, say=lambda message: None, judge=model(), search=search, position=position,
                              start_worker=lambda root: None)
    assert summary["queued"] == 0 and summary["waiting"] == 1
    assert "Lockheed Martin already has its maximum number of open applications" in summary["message"]


# ---- when the careers site or the model is not answering ------------------------------------

def paged_site(now, pages):
    """A pretend employer whose search has several result pages (newest first), ten per page."""
    calls = []

    def search(found, query, location, *, pages=1, start=0):
        calls.append((found.key, start))
        if found.key != "lockheed":
            return {"total": 0, "jobs": [], "next_start": None}
        index = start // 10
        listed = [{"tenant": "lockheed", "employer": found.employer, "job_id": job_id, "title": "Systems Integration/Test Engineer",
                   "location": "Denver, CO", "posted_ts": posted, "us": True, "job_url": found.job_url(job_id), "level": "open"}
                  for job_id, posted in globals_pages[index]]
        return {"total": 10 * len(globals_pages), "jobs": listed, "next_start": start + 10 if index + 1 < len(globals_pages) else None}
    globals_pages = pages

    def position(found, job_id):
        return {"title": "Systems Integration/Test Engineer", "location": "Denver, CO", "description": POSTING}
    return search, position, calls


def test_a_site_that_starts_refusing_requests_ends_that_employers_part_of_the_check(tmp_path):
    make_root(tmp_path)
    facts_module.set_legal_name(tmp_path, "Ada B. Lovelace")
    now = time.time()
    search, position, _ = paged_site(now, [[(f"99647000040{n}", now - 3600 * (n + 1)) for n in range(5)]])
    read = []

    def limited(found, job_id):
        read.append(job_id)
        if len(read) > 2:
            raise scout.api.SiteBusy(403)
        return position(found, job_id)
    said = []
    summary = scout.run_scout(tmp_path, say=said.append, judge=model(), search=search, position=limited)
    # Two were scored; the third was refused, and Rin did not go on asking for the fourth and fifth.
    assert summary["checked"] == 2 and len(read) == 3 and summary["unread"] == 3
    assert "Lockheed Martin stopped answering" in summary["message"] and "3 postings were left unread" in summary["message"]
    assert "picks up where she left off" in summary["message"]
    # Nothing is lost: the next check scores exactly the ones that were left.
    again = scout.run_scout(tmp_path, say=said.append, judge=model(), search=search, position=position)
    assert again["checked"] == 3 and again["unread"] == 0 and "stopped answering" not in again["message"]


def test_a_refused_search_stops_the_searches_for_that_employer_only(tmp_path):
    make_root(tmp_path, searches=["test engineer", "systems engineer", "controls engineer"])
    asked = []

    def search(found, query, location, *, pages=1, start=0):
        asked.append((found.key, query))
        if found.key == "lockheed":
            raise scout.api.SiteBusy(429)
        return {"total": 0, "jobs": [], "next_start": None}
    summary = scout.run_scout(tmp_path, say=lambda message: None, judge=model(), search=search)
    assert [key for key, _ in asked] == ["lockheed", "northrop", "northrop", "northrop"]
    assert "Lockheed Martin stopped answering" in summary["message"]


def test_after_a_full_check_the_next_one_reads_only_the_newest_page_of_each_search(tmp_path):
    make_root(tmp_path)
    now = time.time()
    pages = [[(f"9964700005{page}{n}", now - 3600 * (page * 10 + n + 1)) for n in range(10)] for page in range(3)]
    search, position, calls = paged_site(now, pages)
    first = scout.run_scout(tmp_path, say=lambda message: None, judge=model(), search=search, position=position)
    assert first["checked"] == 30 and [start for key, start in calls if key == "lockheed"] == [0, 10, 20]
    calls.clear()
    # Nothing new: the first page already reaches postings the last check saw, so the rest is not asked for.
    second = scout.run_scout(tmp_path, say=lambda message: None, judge=model(), search=search, position=position)
    assert second["checked"] == 0 and [start for key, start in calls if key == "lockheed"] == [0]
    # A full page of new postings pushes the old ones down: Rin keeps reading until she reaches them.
    pages.insert(0, [(f"99647000059{n}", time.time() - n) for n in range(10)])
    calls.clear()
    third = scout.run_scout(tmp_path, say=lambda message: None, judge=model(), search=search, position=position)
    assert third["checked"] == 10 and [start for key, start in calls if key == "lockheed"] == [0, 10]
    # A check that could not finish is followed by one that reads every page again.
    pages.insert(0, [(f"99647000058{n}", time.time() - n) for n in range(10)])

    def refusing(found, job_id):
        raise scout.api.SiteBusy(403)
    scout.run_scout(tmp_path, say=lambda message: None, judge=model(), search=search, position=refusing)
    calls.clear()
    scout.run_scout(tmp_path, say=lambda message: None, judge=model(), search=search, position=position)
    assert [start for key, start in calls if key == "lockheed"] == [0, 10, 20]


def test_the_model_is_started_when_it_is_not_running_and_asked_once_more(tmp_path, monkeypatch):
    make_root(tmp_path)
    from urllib.error import URLError
    attempts, started = [], []

    class Reply:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return json.dumps({"message": {"content": json.dumps({"qualifications": [], "interest": 80, "interest_reason": "ok"})}}).encode()

    def urlopen(request, timeout=0):
        attempts.append(request.full_url)
        if len(attempts) == 1:
            raise URLError(ConnectionRefusedError(10061, "refused"))
        return Reply()
    monkeypatch.setattr(match, "urlopen", urlopen)
    monkeypatch.setattr(match, "_model_settings", lambda root: ("http://127.0.0.1:11434", "test-model"))
    monkeypatch.setattr(match, "start_ollama", lambda host: started.append(host) or True)
    assert match.ask_model("question", tmp_path)["interest"] == 80
    assert started == ["http://127.0.0.1:11434"] and len(attempts) == 2
    # It cannot be started (not installed, or it lives on another machine): the plain message stays.
    attempts.clear()
    monkeypatch.setattr(match, "start_ollama", lambda host: False)
    with pytest.raises(match.ModelUnavailable, match="did not answer"):
        match.ask_model("question", tmp_path)


def test_a_job_question_asks_for_the_context_size_the_chat_already_loaded(tmp_path, monkeypatch):
    # Ollama reloads a model when a request names another context size (about ten seconds each way),
    # so screening asks for the size Rin's voice uses. A chat size too small for a posting, or none,
    # keeps the size a posting needs.
    make_root(tmp_path)
    sent = []

    class Reply:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return json.dumps({"message": {"content": json.dumps({"qualifications": [], "interest": 80, "interest_reason": "ok"})}}).encode()

    def urlopen(request, timeout=0):
        sent.append(json.loads(request.data)["options"]["num_ctx"])
        return Reply()
    monkeypatch.setattr(match, "urlopen", urlopen)
    monkeypatch.setattr(match, "_model_settings", lambda root: ("http://127.0.0.1:11434", "test-model"))
    for setting in ("65536", "65536  # 64k context", "4096", "0", "", "not a number"):
        monkeypatch.setenv("RIN_OLLAMA_NUM_CTX", setting)
        match.ask_model("question", tmp_path)
    assert sent == [65536, 65536, 12288, 12288, 12288, 12288]


def test_rin_only_ever_starts_a_model_server_on_this_computer(monkeypatch):
    import subprocess
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: pytest.fail("must not start anything"))
    monkeypatch.setattr(match, "_ollama_answers", lambda host, timeout=1.5: False)
    assert match.start_ollama("http://192.168.1.20:11434") is False
