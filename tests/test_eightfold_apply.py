"""End-to-end application runs against a synthetic Eightfold form in a real (headless,
throwaway) browser. Every request is intercepted: nothing reaches the network."""
from __future__ import annotations

import json
from pathlib import Path
import time

import pytest

from autonomy.eightfold import facts as facts_module
from autonomy.eightfold.apply import WINDOW_CLOSED, Applier

pytest.importorskip("playwright.sync_api")
FIXTURE = (Path(__file__).parent / "fixtures" / "eightfold_apply.html").read_text(encoding="utf-8")
LEGAL = [
    "For Example Corp to ensure compliance with U.S. export control laws and regulations, please respond to the question "
    "posed below. U.S. persons include U.S. citizens, U.S. nationals, lawful permanent residents, asylees and refugees.",
    "I certify all of the information and the resume I have provided are complete and accurate. I acknowledge "
    "falsification, misrepresentation, or omission may be grounds to refuse employment.",
]
JOB = {"tenant": "lockheed", "job_id": "996470000001", "us": True}


@pytest.fixture(scope="module")
def browser():
    from playwright.sync_api import sync_playwright
    with sync_playwright() as playwright:
        instance = None
        for channel in ("chrome", "msedge"):
            try:
                instance = playwright.chromium.launch(channel=channel, headless=True)
                break
            except Exception:  # noqa: BLE001 - that browser is not installed here
                continue
        if instance is None:
            pytest.skip("Neither Google Chrome nor Microsoft Edge is available")
        yield instance
        instance.close()


def make_root(tmp_path, *, legal_name="Ada B. Lovelace", terms=True, answers=None):
    rin = tmp_path / ".rin"
    rin.mkdir()
    resume = tmp_path / "resume.pdf"
    resume.write_bytes(b"%PDF-1.4 test resume")
    (rin / "job-profile.json").write_text(json.dumps({"source": str(resume), "sha256": "0" * 64}), encoding="utf-8")
    values = {"citizenships": ["United States"], "current_clearance": "None currently held",
              "work_authorization": "Authorized to work in the United States", "sponsorship_required": False,
              "lm_discovery_source": "company_website", "age_16_or_older": True, "prior_lockheed_work": False,
              "prior_us_military_service": False, "clearance_held_past_two_years": False,
              "voluntary_disclosures": "decline_where_offered", **(answers or {})}
    (rin / "application-settings.json").write_text(json.dumps({
        "version": 1, "answers": values, "answer_provenance": {key: "user_provided" for key in values},
        "preferences": {"application_contact": {"first_name": "Ada", "last_name": "Lovelace", "email": "person@example.com",
                                                "phone": "+1 (555) 010-0199", "country_code": "+1",
                                                "country_name": "United States of America"}}}), encoding="utf-8")
    if legal_name:
        facts_module.set_legal_name(tmp_path, legal_name)
    if terms:
        facts_module.accept_terms(tmp_path, "lockheed", LEGAL)
    return tmp_path


# What a signed-in account gets instead of the form when the site will not take an application:
# the job listing, with a notice.
LISTING = """<!doctype html><html><body>
<button role="button" aria-haspopup="menu" aria-label="Test Person account">TP</button>
<h1>Jobs</h1><div role="alert">NOTICE</div></body></html>"""


class Site:
    """Serves the fixture for the apply page and records what the form posts."""

    def __init__(self, browser, mode="", submit_body=None, *, action=None, notice=None):
        self.posts, self.mode, self.action, self.notice = [], mode, action, notice
        self.login = None           # the sign-in page, for tests of signing in inside Rin's window
        self.submit_body = submit_body or {"data": {"success": True}}
        self.context = browser.new_context()
        self.context.route("**/*", self._handle)
        self.page = self.context.new_page()

    def _handle(self, route):
        url = route.request.url
        if "/careers/login" in url and self.login is not None:
            route.fulfill(status=200, content_type="text/html", body=self.login)
        elif "/careers/apply" in url:
            body = LISTING.replace("NOTICE", self.notice) if self.notice is not None else \
                FIXTURE.replace("params.get('mode') || ''", json.dumps(self.mode))
            route.fulfill(status=200, content_type="text/html", body=body)
        elif "/api/pcsx/position_details" in url and self.action is not None:
            route.fulfill(status=200, content_type="application/json",
                          body=json.dumps({"data": {"positionUserActions": {"isSaved": False, "applyAction": self.action}}}))
        elif "/api/application/v2/submit" in url:
            self.posts.append(json.loads(route.request.post_data))
            route.fulfill(status=200, content_type="application/json", body=json.dumps(self.submit_body))
        else:
            route.abort()

    def close(self):
        self.context.close()


@pytest.fixture
def site(browser):
    created = []

    def build(mode="", submit_body=None, **kwargs):
        created.append(Site(browser, mode, submit_body, **kwargs))
        return created[-1]
    yield build
    for item in created:
        item.close()


def run(root, target, **kwargs):
    stages, notes = [], []
    outcome = Applier(root, report=stages.append, note=notes.append).run(target.page, dict(JOB), **kwargs)
    return outcome, stages, notes


def test_full_application_is_answered_from_facts_and_confirmed(tmp_path, site):
    root, target = make_root(tmp_path), site()
    outcome, stages, _ = run(root, target)
    assert outcome.state == "submitted", outcome.detail
    assert "Thank you for your application" in outcome.confirmation
    assert stages[-1] == "Submitting" and "Signing" in stages
    assert len(target.posts) == 1
    sent = target.posts[0]
    assert sent["first"] == "Ada" and sent["last"] == "Lovelace"        # resume parsing was overwritten
    assert sent["phone"] == "5550100199" and "United States" in sent["country"]
    assert sent["resume"] == "resume.pdf" and sent["signature"] == "Ada B. Lovelace"
    assert sent["customSourcePrimary"] == "Company Website"
    assert sent["customSourceSecondary_q_customSourcePrimary_82200"] == "Example Corp Career Site"   # appeared after the first answer
    assert sent["cust16yearsage"] == "Yes" and sent["customPreviousEmployee"] == "No"
    assert sent["customWorkAuth"] == "Yes" and sent["customVisa"] == "No"
    assert sent["customVisaYes"] == "A citizen of the U.S." and sent["customCitizenshipStatus"] == "Yes"
    assert sent["customCitizenshipStatus2"].startswith("Confirming my response")                      # only option
    assert sent["customCOI"] == "No" and sent["customMilitaryBranch_US"] == "N/A"
    assert sent["customSecurityClearance"] == "None of the Above"
    assert sent["customClearanceInactiveHightest"] == "None of the Above"
    assert sent["custGender"] == "I do not wish to self-identify"
    assert sent["veteranStatus"].startswith("I am not a protected Veteran")
    assert sent["customUSNDAacknowledgementResponse1"] == "Yes"
    assert "prefPronoun" not in sent and sent["preferred"] == ""                                      # optional: left alone


def test_practice_run_fills_everything_but_never_submits(tmp_path, site):
    root, target = make_root(tmp_path), site()
    outcome, _, _ = run(root, target, submit=False)
    assert outcome.state == "ready" and target.posts == []
    assert target.page.locator("#Application_Questions_q_disclaimerAcknowledge").input_value() == "Ada B. Lovelace"
    assert Path(outcome.screenshot).is_file()


def test_signed_out_account_stops_before_touching_the_form(tmp_path, site):
    root, target = make_root(tmp_path), site("signed_out")
    outcome, _, _ = run(root, target)
    assert outcome.state == "needs_sign_in" and target.posts == []
    assert target.page.locator("#Contact_Information_lastname").input_value() == ""


def test_unknown_required_question_is_asked_once_then_remembered(tmp_path, site):
    root, target = make_root(tmp_path), site("extra")
    outcome, _, _ = run(root, target)
    assert outcome.state == "needs_answers" and target.posts == []
    assert [item["label"] for item in outcome.questions] == ["Are you willing to relocate for this role?"]
    assert outcome.questions[0]["options"] == ["Yes", "No", "Maybe"] and outcome.questions[0]["kind"] == "choice"
    # Nothing was signed while a question was open.
    assert target.page.locator("#Application_Questions_q_disclaimerAcknowledge").input_value() == ""

    facts_module.save_answer(root, outcome.questions[0]["label"], "Maybe")
    again = site("extra")
    outcome, _, _ = run(root, again)
    assert outcome.state == "submitted", outcome.detail
    assert again.posts[0]["customRelocate"] == "Maybe"


def test_new_certification_text_must_be_accepted_before_signing(tmp_path, site):
    root, target = make_root(tmp_path, terms=False), site()
    outcome, _, _ = run(root, target)
    assert outcome.state == "needs_terms" and target.posts == []
    assert any(text.startswith("I certify all of the information") for text in outcome.terms)
    assert target.page.locator("#Application_Questions_q_disclaimerAcknowledge").input_value() == ""
    assert target.page.locator('[data-q="customUSNDAacknowledgementResponse1"] input').input_value() == ""

    facts_module.accept_terms(root, "lockheed", outcome.terms)
    outcome, _, _ = run(root, site())
    assert outcome.state == "submitted", outcome.detail


def test_missing_legal_name_is_a_setup_step(tmp_path, site):
    root, target = make_root(tmp_path, legal_name=None), site()
    outcome, _, _ = run(root, target)
    assert outcome.state == "needs_setup" and "legal name" in outcome.detail and target.posts == []


def test_resume_already_on_file_is_selected_instead_of_uploaded_again(tmp_path, site):
    root, target = make_root(tmp_path), site("onfile")
    outcome, _, notes = run(root, target)
    assert outcome.state == "submitted", outcome.detail
    assert target.posts[0]["resume"] == "resume.pdf"
    assert target.page.evaluate("() => window.__uploaded") is None
    assert any("already on file" in note for note in notes)


def test_prefilled_choice_that_contradicts_saved_facts_is_corrected(tmp_path, site):
    root, target = make_root(tmp_path), site("prefilled")
    outcome, _, _ = run(root, target)
    assert outcome.state == "submitted", outcome.detail
    assert target.posts[0]["custGender"] == "I do not wish to self-identify"


def test_accepted_response_counts_without_a_visible_message(tmp_path, site):
    root, target = make_root(tmp_path), site("silent")
    outcome, _, _ = run(root, target)
    assert outcome.state == "submitted" and outcome.confirmation


def test_server_rejection_is_reported_and_not_recorded_as_sent(tmp_path, site):
    root, target = make_root(tmp_path), site(submit_body={"data": {"success": False, "error": "Duplicate application"}})
    outcome, _, _ = run(root, target)
    assert outcome.state == "failed" and "Duplicate application" in outcome.detail


def test_fact_missing_for_a_known_question_goes_to_the_user(tmp_path, site):
    # No saved sponsorship answer: Rin must ask rather than guess.
    root, target = make_root(tmp_path, answers={"sponsorship_required": None}), site()
    outcome, _, _ = run(root, target)
    assert outcome.state == "needs_answers" and target.posts == []
    assert [item["label"] for item in outcome.questions] == ["Will you require sponsorship for an employment Visa?"]


def test_site_validation_after_submit_is_reported_in_the_sites_words_and_nothing_is_sent(tmp_path, site):
    root, target = make_root(tmp_path), site("blocked")
    outcome, _, _ = run(root, target)
    assert outcome.state == "failed" and target.posts == []
    assert "Signature does not match your account name" in outcome.detail and "Nothing was sent" in outcome.detail


def test_a_submit_button_that_does_nothing_is_a_safe_failure(tmp_path, site):
    root, target = make_root(tmp_path), site("inert")
    outcome, _, _ = run(root, target)
    assert outcome.state == "failed" and "did nothing" in outcome.detail and target.posts == []


def test_an_email_locked_by_the_account_is_kept_not_fought(tmp_path, site):
    root, target = make_root(tmp_path), site("other_email")
    outcome, _, notes = run(root, target)
    assert outcome.state == "submitted", outcome.detail
    assert any("locked by your Lockheed Martin account" in note for note in notes)


def test_a_form_the_site_already_filled_in_is_left_alone_and_only_the_gaps_are_answered(tmp_path, site):
    root, target = make_root(tmp_path), site("autofill")
    outcome, _, notes = run(root, target)
    assert outcome.state == "submitted", outcome.detail
    sent = target.posts[0]
    # The resume on file is used as is: no upload, even though its file name differs.
    assert sent["resume"] == "old.pdf" and target.page.evaluate("() => window.__uploaded") is None
    assert any("already on file" in note for note in notes)
    # Values the site wrote are not retyped (the phone keeps the site's own formatting).
    assert sent["phone"] == "(555) 010-0199" and sent["first"] == "Ada" and sent["last"] == "Lovelace"
    typed = target.page.evaluate("() => window.__typed")
    assert "Contact_Information_phone" not in typed and "Contact_Information_firstname" not in typed
    # An optional answer saved on the account stays; a saved answer that contradicts the user's facts is corrected.
    assert sent["prefPronoun"] == "She/Her/Hers"
    assert sent["customSourcePrimary"] == "Company Website"
    # Everything the site left empty is still answered, and the form is signed.
    assert sent["customSecurityClearance"] == "None of the Above" and sent["signature"] == "Ada B. Lovelace"
    assert any("already filled in correctly by the site" in note for note in notes)


def test_a_job_the_account_already_applied_to_is_recognised_at_once(tmp_path, site):
    root = make_root(tmp_path)
    # The account says so directly...
    target = site(action={"status": "applied", "ineligibilityText": "Applied on Nov 13 2026"},
                  notice="You have already applied for this position.")
    started = time.monotonic()
    outcome, stages, _ = run(root, target)
    assert outcome.state == "already_applied" and "applied on Nov 13 2026" in outcome.detail
    assert time.monotonic() - started < 15 and stages == ["Opening the application form"]
    # ...and when that answer is unavailable, the notice the site shows instead of the form is enough.
    target = site(notice="You have already applied for this position.")
    outcome, _, _ = run(root, target)
    assert outcome.state == "already_applied" and target.posts == []


def test_an_account_that_may_apply_gets_the_form_and_other_refusals_are_reported_in_the_sites_words(tmp_path, site):
    root = make_root(tmp_path)
    outcome, _, _ = run(root, site(action={"status": "allowed"}), submit=False)
    assert outcome.state == "ready"
    outcome, stages, _ = run(root, site(action={"status": "log_in"}))      # what a signed-out Northrop account answers
    assert outcome.state == "needs_sign_in" and stages == ["Opening the application form"]
    started = time.monotonic()
    outcome, _, _ = run(root, site(notice="Ineligible to apply to Example Role. Please select a different position and try again."))
    assert outcome.state == "failed" and "would not open the application form" in outcome.detail
    assert "Ineligible to apply to Example Role" in outcome.detail and time.monotonic() - started < 30


def test_closing_the_browser_window_mid_run_is_reported_plainly(tmp_path, site):
    root, target = make_root(tmp_path), site()
    target.page.close()
    outcome, _, _ = run(root, target)
    assert outcome.state == "failed" and outcome.detail == WINDOW_CLOSED


DECLINED = "I do not wish to answer. (United States of America)"


def test_a_tick_box_question_is_one_question_and_the_terms_box_is_a_certification(tmp_path, site):
    root, target = make_root(tmp_path), site("checks")
    outcome, stages, _ = run(root, target)
    assert outcome.state == "submitted", outcome.detail
    sent = target.posts[0]
    assert sent["ethnicity"] == [DECLINED]                       # one tick from your saved preference, not six empty "required" boxes
    assert sent["terms"] is True and "Signing" in stages         # ticked as a certification, after the text was accepted
    assert sent["preferredNameBox"] is False                     # an optional box nobody asked for stays empty


def test_the_terms_box_is_never_ticked_before_you_accept_the_text(tmp_path, site):
    root, target = make_root(tmp_path, terms=False), site("checks")
    outcome, _, _ = run(root, target)
    assert outcome.state == "needs_terms" and target.posts == [] and len(outcome.terms) >= 1
    assert not target.page.locator("#Terms_and_Conditions_Terms_Acceptance-0").is_checked()
    # A bare "Yes" you once ticked somewhere is not an answer to a certification either.
    facts_module.save_answer(root, "Yes", True)
    outcome, _, _ = run(root, site("checks"))
    assert outcome.state == "needs_terms"


def test_a_tick_box_question_without_a_saved_preference_is_asked_once_with_its_options(tmp_path, site):
    root, target = make_root(tmp_path, answers={"voluntary_disclosures": "ask_me"}), site("checks")
    outcome, _, _ = run(root, target)
    assert outcome.state == "needs_answers" and target.posts == []
    asked = {question["label"]: question for question in outcome.questions}
    assert asked["Ethnicity"]["kind"] == "choice" and len(asked["Ethnicity"]["options"]) == 6
    assert not any("United States of America" in label for label in asked)        # the options are not questions
    for label, answer in (("Ethnicity", "Asian (United States of America)"), ("Sex", "Male"),
                          ("Please select your Protected Veteran Status. (A definition of each group is provided above.)",
                           "I am not a protected Veteran / I prefer not to answer")):
        facts_module.save_answer(root, label, answer)
    target = site("checks")
    outcome, _, _ = run(root, target)
    assert outcome.state == "submitted", outcome.detail
    assert target.posts[0]["ethnicity"] == ["Asian (United States of America)"]


def test_a_further_page_after_submit_is_completed_and_submitted_too(tmp_path, site):
    root, target = make_root(tmp_path), site("twostep")
    outcome, stages, notes = run(root, target)
    assert outcome.state == "submitted", outcome.detail
    assert len(target.posts) == 1 and target.posts[0]["page2Gender"] == "Prefer Not to Answer"
    assert stages.count("Submitting") == 2 and any("another page after Submit" in note for note in notes)


def test_a_further_page_with_a_question_rin_cannot_answer_stops_before_anything_is_sent(tmp_path, site):
    root, target = make_root(tmp_path, answers={"voluntary_disclosures": "ask_me"}), site("twostep")
    for label, answer in (("Sex", "Male"), ("Please select your Protected Veteran Status. (A definition of each group is provided above.)",
                                            "I am not a protected Veteran / I prefer not to answer")):
        facts_module.save_answer(root, label, answer)
    outcome, _, _ = run(root, target)
    assert outcome.state == "needs_answers" and target.posts == []
    assert [question["label"] for question in outcome.questions] == ["Gender"]


def test_a_confirmation_dialog_counts_as_confirmed_and_is_closed(tmp_path, site):
    root, target = make_root(tmp_path), site("modal")
    outcome, _, _ = run(root, target)
    assert outcome.state == "submitted" and "Thank you for your application" in outcome.confirmation
    assert target.page.evaluate("() => window.__continued") is True


# ---- a question that only appears after another, and carrying on in the open form -----------

ACCOMMODATION = "I request a reasonable accommodation during the hiring process for this application."
DETAILS = "Please list the details of your request. If no disability or religious accommodation is needed, please enter N/A."
DETAILS_BOX = "#Application_Questions_q_customAccommodationDetails"


def test_a_box_to_type_in_that_shares_a_word_with_a_dropdown_rule_is_asked_not_failed(tmp_path, site):
    # What happened on Lockheed Martin on 2026-12-11: the follow-up box mentions "disability", the
    # rule for the self-identification dropdown claimed it, and the run ended "a typed answer is needed".
    root, target = make_root(tmp_path), site("accommodation")
    outcome, _, _ = run(root, target)
    assert outcome.state == "needs_answers" and [item["label"] for item in outcome.questions] == [ACCOMMODATION]
    facts_module.save_answer(root, ACCOMMODATION, "No")

    target = site("accommodation")
    outcome, _, _ = run(root, target)                    # the box only exists once the first part is answered
    assert outcome.state == "needs_answers", outcome.detail
    assert [(item["label"], item["kind"], item["required"]) for item in outcome.questions] == [(DETAILS, "text", True)]
    assert target.posts == []
    assert target.page.locator("#Application_Questions_q_disclaimerAcknowledge").input_value() == ""     # not signed yet
    facts_module.save_answer(root, DETAILS, "N/A")

    target = site("accommodation")
    outcome, _, _ = run(root, target)                    # both parts are remembered from here on
    assert outcome.state == "submitted", outcome.detail
    assert target.posts[0]["customAccommodation"] == "No" and target.posts[0]["accommodationDetails"] == "N/A"
    assert target.posts[0]["custGender"] == "I do not wish to self-identify"      # the dropdown rule still works


def test_after_you_answer_rin_carries_on_in_the_form_that_is_open_without_loading_it_again(tmp_path, site):
    root, target = make_root(tmp_path), site("accommodation")
    outcome, _, _ = run(root, target)
    assert outcome.state == "needs_answers"
    target.page.evaluate("() => { window.__same_page = true; }")
    facts_module.save_answer(root, ACCOMMODATION, "No")
    outcome, stages, _ = run(root, target, resume=True)
    assert stages[0] == "Carrying on in the open form" and "Opening the application form" not in stages
    assert outcome.state == "needs_answers" and [item["label"] for item in outcome.questions] == [DETAILS]
    # This time you type the answer into the form yourself; Rin keeps it, signs and submits.
    target.page.fill(DETAILS_BOX, "N/A")
    outcome, stages, notes = run(root, target, resume=True)
    assert outcome.state == "submitted", outcome.detail
    assert target.page.evaluate("() => window.__same_page") is True and "Opening the application form" not in stages
    assert target.posts[0]["accommodationDetails"] == "N/A" and target.posts[0]["signature"] == "Ada B. Lovelace"
    assert any(note.startswith('Kept the value already on the form for "Please list the details') for note in notes)


def test_carrying_on_falls_back_to_opening_the_form_when_it_is_no_longer_on_screen(tmp_path, site):
    root, target = make_root(tmp_path), site()
    outcome, stages, _ = run(root, target, resume=True)          # nothing is open yet
    assert outcome.state == "submitted" and stages[0] == "Opening the application form"


def test_finishing_the_open_form_by_hand_is_recognised_from_the_sites_own_confirmation(tmp_path, site):
    import logging
    from autonomy.eightfold import worker
    from autonomy.eightfold.store import ApplyStore
    root, target = make_root(tmp_path), site("accommodation")
    store = ApplyStore(root)
    store.request([dict(JOB, title="Test Engineer")])
    job = store.next_queued()
    outcome, _, _ = run(root, target)
    assert outcome.state == "needs_answers" and worker.form_showing(target.page, job["tenant"], job["job_id"])
    store.finish(job["tenant"], job["job_id"], outcome.state, outcome.detail, questions=outcome.questions)
    # You fill in what is left and press Submit in Rin's window while she waits.
    target.page.evaluate("""() => setTimeout(() => {
        document.querySelectorAll('#apply-form [aria-required="true"]').forEach(el => { if (!el.value) el.value = 'by hand'; });
        document.querySelector('[data-test-id="submitApplicationButton"]').click(); }, 1200)""")
    ended = worker._hold_on_form(target.page, store, job, outcome, lambda: False, lambda message: None, logging.getLogger("test.hold"))
    assert ended == "sent" and len(target.posts) == 1
    row = store.get(job["tenant"], job["job_id"])
    assert row["state"] == "applied_by_you" and row["detail"] == worker.SENT_BY_YOU
    assert not worker.form_showing(target.page, job["tenant"], job["job_id"])


# ---- signing in inside the window Rin already has open -------------------------------------

LOGIN = """<!doctype html><html><body><h1>Sign in</h1><input type="password">
<script>setTimeout(() => { document.body.innerHTML =
  '<button role="button" aria-haspopup="menu" aria-label="Test Person account">TP</button><h1>Welcome</h1>'; }, DELAY);</script>
</body></html>"""


def test_a_signed_out_run_waits_in_the_same_window_and_then_applies(tmp_path, site):
    from autonomy.eightfold.browser import wait_for_sign_in
    from autonomy.eightfold.tenants import tenant
    root, target = make_root(tmp_path), site("signed_out")
    outcome, _, _ = run(root, target)
    assert outcome.state == "needs_sign_in"
    target.login = LOGIN.replace("DELAY", "900")              # the user finishes signing in a moment later
    started = time.monotonic()
    page = wait_for_sign_in(target.page, tenant("lockheed"), timeout=30)
    assert page is target.page and time.monotonic() - started < 15
    target.mode = ""                                           # the account is signed in from here on
    outcome, _, _ = run(root, target)
    assert outcome.state == "submitted", outcome.detail
    assert len(target.posts) == 1


def test_the_sign_in_wait_ends_on_a_stop_request_a_closed_window_or_the_time_limit(tmp_path, site):
    from autonomy.eightfold.browser import wait_for_sign_in
    from autonomy.eightfold.tenants import tenant
    target = site("signed_out")
    target.login = LOGIN.replace("DELAY", "600000")            # nobody signs in
    assert wait_for_sign_in(target.page, tenant("lockheed"), timeout=1.5) is None
    polls = []
    assert wait_for_sign_in(target.page, tenant("lockheed"), timeout=30, stop=lambda: polls.append(1) or len(polls) > 1) is None
    target.page.close()
    assert wait_for_sign_in(target.page, tenant("lockheed"), timeout=30) is None
