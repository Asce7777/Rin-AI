"""One application, start to finish, on any Eightfold employer.

    open the apply form -> confirm the account is signed in -> attach the resume
    -> answer every question from saved facts -> sign -> Submit -> read the
    site's own confirmation

The run stops early, with a specific reason, in exactly these cases:
  needs_sign_in   the employer account is signed out
  needs_answers   a required question has no saved answer
  needs_terms     the form shows certification text the user has not accepted
  needs_setup     resume / contact details / legal name are not saved yet
Nothing is sent in any of them. ``submit=False`` is a practice run that fills the
whole form and stops before the Submit button.
"""
from __future__ import annotations

from dataclasses import dataclass, field as dataclass_field
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
import re
import time

from autonomy.eightfold import form
from autonomy.eightfold.account import apply_action
from autonomy.eightfold.answers import Context, is_sensitive_label, pick_option, resolve
from autonomy.eightfold.browser import dismiss_overlays, wait_for_auth
from autonomy.eightfold.facts import apply_dir, load_facts, norm, question_key, unaccepted_terms
from autonomy.eightfold.tenants import job_ref

SUBMIT = '[data-test-id="submitApplicationButton"]'
SUCCESS = '#form-submission-success-message, [data-test-id="success-page-svg"]'
SUBMIT_API = "/api/application/v2/submit"
QUESTIONS_API = "/api/application/v2/questions"
_CHOICE = {"combobox", "select", "radio", "checkgroup"}
WINDOW_CLOSED = "Rin's browser window was closed before she finished this job. Nothing was sent."
MAX_PAGES = 4
NEXT_PAGE = "next_page"      # internal: Submit led to a further page of the same application
CONTINUE = '[data-test-id="modal-submit"]'      # "Continue" on the site's confirmation dialog
# What is on screen after Submit, for the log: button names and markers only, never page text.
_AFTER_SUBMIT = r"""() => ({
  path: location.pathname,
  buttons: [...document.querySelectorAll('button, [role="button"], a[role="button"]')].filter(el => el.getClientRects().length)
      .map(el => String(el.getAttribute('data-test-id') || el.textContent || el.getAttribute('aria-label') || '').replace(/\s+/g, ' ').trim().slice(0, 40))
      .filter(Boolean).slice(-14),
  frames: [...document.querySelectorAll('iframe')].map(el => el.id || el.title || 'iframe').slice(0, 5),
  form: !!document.querySelector('[data-test-id="submitApplicationButton"]'),
})"""
# The notice the site shows after sending the browser back to the job listing.
_REFUSAL_NOTICE = r"""() => [...document.querySelectorAll('[role="alert"], [role="status"], [aria-live]')]
    .filter(el => el.getClientRects().length)
    .map(el => String(el.textContent || '').replace(/\s+/g, ' ').trim())
    .find(text => /already applied|ineligible to apply|no longer accepting/i.test(text)) || ''"""


def window_closed(page) -> bool:
    try:
        return bool(page.is_closed())
    except Exception:
        return False


def form_showing(page, tenant_key, job_id) -> bool:
    """True while this job's application form (with its Submit button) is on screen."""
    try:
        tenant, job_id = job_ref(tenant_key, job_id)
        return (not page.is_closed() and tenant.host in page.url and job_id in page.url
                and bool(page.evaluate(f"() => !!document.querySelector('{SUBMIT}')")))
    except Exception:
        return False


@dataclass
class Outcome:
    state: str
    detail: str
    questions: list = dataclass_field(default_factory=list)
    terms: list = dataclass_field(default_factory=list)
    confirmation: str = ""
    screenshot: str = ""


def get_logger(root) -> logging.Logger:
    """Private local log: stages, reasons and errors - never answer values."""
    logger = logging.getLogger("rin.apply")
    directory = Path(root).resolve() / ".rin" / "logs"
    target = str(directory / "apply.log")
    if not any(getattr(handler, "baseFilename", None) == target for handler in logger.handlers):
        directory.mkdir(parents=True, exist_ok=True)
        handler = RotatingFileHandler(target, maxBytes=1_000_000, backupCount=3, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


def _question(field: dict, options: list[str], ctx: Context, *, reason: str = "") -> dict:
    kind = "checkbox" if field["kind"] == "checkbox" else "choice" if field["kind"] in _CHOICE else "text"
    return {"key": question_key(field["label"], us_job=ctx.us_job), "label": field["label"], "kind": kind,
            "options": options[:120], "required": bool(field["required"]), "reason": reason}


class Applier:
    def __init__(self, root, *, report=None, note=None):
        self.root = Path(root).resolve()
        self.report = report or (lambda stage: None)     # live stage for the UI
        self.note = note or (lambda message: None)       # per-job history line
        self.log = get_logger(self.root)

    # ---- the run ----------------------------------------------------------------------

    def run(self, page, job: dict, *, submit: bool = True, resume: bool = False) -> Outcome:
        """``resume`` carries on in the form that is already open (Rin stopped there to ask you
        something) instead of loading it again; whatever is on the form is kept."""
        tenant, job_id = job_ref(job["tenant"], job["job_id"])
        tag = f"{tenant.key}/{job_id}"
        clicked = False
        try:
            facts = load_facts(self.root)
            problems = facts.problems()
            if not facts.legal_name:
                problems.append("Add the legal name Rin should sign applications with.")
            if problems:
                return Outcome("needs_setup", " ".join(problems))
            ctx = Context(facts=facts, tenant=tenant, us_job=bool(job.get("us", True)))

            if resume and form_showing(page, tenant.key, job_id):
                self.report("Carrying on in the open form")
                refusal = None
            else:
                self.report("Opening the application form")
                refusal = self._open_form(page, tenant, job_id)
            if refusal is not None and refusal.state != "failed":
                return refusal
            dismiss_overlays(page, tenant)

            self.report("Checking sign-in")
            auth = wait_for_auth(page)
            if auth == "unknown" and self._account_email_on_form(page, facts):
                auth = "signed_in"
            if refusal is not None and auth != "signed_out":
                return refusal
            if auth != "signed_in":
                return Outcome("needs_sign_in",
                               f"Sign in to {tenant.employer}." if auth == "signed_out"
                               else f"Rin could not confirm you are signed in to {tenant.employer}. Sign in to continue.")
            snap = self._settled(page)
            if snap.get("update_only"):
                return Outcome("already_applied", f"{tenant.employer} shows an existing application for this job.")
            if not snap.get("form") or not snap.get("submit"):
                return Outcome("failed", "The application form was not found on the page.")
            ctx.legal_text = norm(" ".join(snap["legal"]))

            self.report("Attaching your resume")
            resume_problem = self._attach_resume(page, facts, snap)
            if resume_problem:
                return Outcome("failed", resume_problem)

            stopped = self._complete_page(page, ctx, facts, tenant)
            if stopped is not None:
                return stopped
            shot = self._screenshot(page, tenant.key, job_id, "filled")

            if not submit:
                return Outcome("ready", "Practice run: the form is completely filled. Nothing was sent.", screenshot=shot)

            # Most applications are one page. Some employers show a further page after the first
            # Submit; it is completed and submitted the same way, with the same stops.
            for number in range(1, MAX_PAGES + 1):
                self.report("Submitting")
                clicked = True
                result = self._submit(page, tenant, job_id)
                if result.state != NEXT_PAGE:
                    return result
                self.note(f"{tenant.employer} showed another page after Submit; Rin is completing page {number + 1}")
                self.log.info("%s: a further page appeared after Submit (page %d)", tag, number + 1)
                ctx.legal_text = norm(" ".join(self._settled(page)["legal"]))
                stopped = self._complete_page(page, ctx, facts, tenant)
                if stopped is not None:
                    return stopped
                self._screenshot(page, tenant.key, job_id, f"filled-page-{number + 1}")
            return Outcome("unconfirmed", f"{tenant.employer} kept showing more pages after Submit. "
                           "Check your applications on the site; Rin will not resend on her own.")
        except Exception as error:  # noqa: BLE001 - every failure must end in a visible state
            reason = f"{type(error).__name__}: {str(error).splitlines()[0][:200] if str(error) else ''}".rstrip(": ")
            if clicked:
                self.log.exception("%s run failed after Submit", tag)
                return Outcome("unconfirmed", "Rin clicked Submit but lost the page before seeing a confirmation. "
                               f"Check your {tenant.employer} applications before retrying. ({reason})")
            if window_closed(page):
                self.log.info("%s: the browser window was closed mid-run", tag)
                return Outcome("failed", WINDOW_CLOSED)
            self.log.exception("%s run failed", tag)
            return Outcome("failed", f"Something went wrong before anything was sent ({reason}).")

    # ---- one page of the form ---------------------------------------------------------

    def _complete_page(self, page, ctx, facts, tenant) -> Outcome | None:
        """Answer, sign and check the page that is showing. None means it is ready for
        Submit; otherwise the reason Rin has to stop here."""
        self.report("Answering questions")
        handled, missing, problems = {}, {}, []
        self._fill(page, ctx, handled, missing, problems, sensitive=False)
        kept = sum(1 for result in handled.values() if result == "kept")
        typed = sum(1 for result in handled.values() if result == "filled")
        self.note(f"{kept} field{'s' if kept != 1 else ''} were already filled in correctly by the site; "
                  f"Rin answered {typed} more")

        snap = form.snapshot(page)
        sensitive_fields = [item for item in snap["fields"] if item["visible"] and is_sensitive_label(item["label"])]
        new_terms = unaccepted_terms(facts, tenant.key, snap["legal"]) if sensitive_fields else []
        if missing or new_terms:
            questions = list(missing.values())
            if questions:
                detail = (f"{len(questions)} question{'s need' if len(questions) != 1 else ' needs'} your answer"
                          + (" and there is certification text to accept." if new_terms else "."))
                return Outcome("needs_answers", detail, questions=questions, terms=new_terms)
            return Outcome("needs_terms", f"Read and accept {tenant.employer}'s certification text so Rin can sign for you.",
                           terms=new_terms)
        if problems:
            return Outcome("failed", "; ".join(problems)[:900])

        if sensitive_fields:
            self.report("Signing")
            self._fill(page, ctx, handled, missing, problems, sensitive=True)
            if missing:
                return Outcome("needs_answers", "A certification question needs your answer.", questions=list(missing.values()))
            if problems:
                return Outcome("failed", "; ".join(problems)[:900])

        self.report("Checking the completed form")
        page.wait_for_timeout(400)
        snap = form.snapshot(page)
        gaps = [item["label"] for item in snap["fields"]
                if item["visible"] and item["required"] and not item["filled"] and not item["disabled"]
                and item["kind"] != "file"]
        invalid = [f'{item["label"]}: {item["error"] or "the site marked this answer invalid"}'
                   for item in snap["fields"] if item["visible"] and item["invalid"]]
        if gaps or invalid:
            return Outcome("failed", ("Still empty: " + "; ".join(label[:80] for label in gaps[:6]) + ". " if gaps else "")
                           + ("Rejected by the site: " + "; ".join(text[:120] for text in invalid[:6]) if invalid else ""))
        if not snap["submit"] or not snap["submit"]["enabled"]:
            return Outcome("failed", "The Submit button is disabled; the site is not accepting this form yet.")
        return None

    # ---- opening the form -------------------------------------------------------------

    def _open_form(self, page, tenant, job_id) -> Outcome | None:
        """Open the apply page and wait for its form (or the sign-in prompt).

        Returns None when it is there. When the site will not show a form the
        reason is returned instead - most often that this account has already
        applied, which the site answers by sending the browser back to the job
        listing with a notice.
        """
        refused = []
        on_response = lambda response: (refused.append(response)  # noqa: E731
                                        if QUESTIONS_API in response.url and response.status == 400 else None)
        page.on("response", on_response)
        notice = ""
        try:
            page.goto(tenant.apply_url(job_id), wait_until="domcontentloaded")
            action = apply_action(page, tenant, job_id)
            if action.get("status") == "applied":
                return self._already_applied(tenant, action)
            if action.get("status") == "log_in":       # an employer that only takes applications from an account
                return Outcome("needs_sign_in", f"Sign in to {tenant.employer}.")
            deadline = time.monotonic() + 45
            while True:
                if self._peek(page, form.FORM_READY):
                    return None
                notice = self._peek(page, _REFUSAL_NOTICE) or ""
                if notice or refused:
                    break
                if time.monotonic() >= deadline:
                    return Outcome("failed", f"The {tenant.employer} application page did not load. Rin will retry when you ask.")
                page.wait_for_timeout(300)
        finally:
            try:
                page.remove_listener("response", on_response)
            except Exception:
                pass
        message = notice
        if not message and refused:
            try:
                message = str((refused[-1].json().get("error") or {}).get("message") or "")
            except Exception:
                message = ""
        action = apply_action(page, tenant, job_id)
        if action.get("status") == "applied" or "already applied" in message.lower():
            return self._already_applied(tenant, action)
        message = " ".join(message.split())[:300]
        return Outcome("failed", f"{tenant.employer} would not open the application form for this job"
                       + (f": {message}" if message else ".") + " Nothing was sent.")

    @staticmethod
    def _already_applied(tenant, action: dict) -> Outcome:
        when = " ".join(str(action.get("ineligibilityText") or "").split())[:80]
        return Outcome("already_applied", f"{tenant.employer} has your application on file"
                       + (f" ({when[0].lower() + when[1:]})." if when else "."))

    @staticmethod
    def _peek(page, script):
        """Evaluate on a page that may be navigating: a lost context reads as 'not yet'."""
        try:
            return page.evaluate(script)
        except Exception:
            if window_closed(page):
                raise
            return None

    @staticmethod
    def _settled(page, *, checks: int = 12) -> dict:
        """The form once it has stopped changing by itself.

        A signed-in account's form fills in from the profile and resume on file a
        moment after it appears (and again after an upload is parsed). Reading it
        too early would make Rin redo work the site was about to do.
        """
        previous, stable, snap = None, 0, form.snapshot(page)
        for _ in range(checks):
            page.wait_for_timeout(400)
            snap = form.snapshot(page)
            current = [(item["key"], item["filled"], item["value"]) for item in snap["fields"]]
            stable = stable + 1 if current == previous else 0
            if stable >= 2:
                break
            previous = current
        return snap

    @staticmethod
    def _account_email_on_form(page, facts) -> bool:
        """When the page shows neither a sign-in control nor an account menu, the
        applicant's own email already sitting in the form means an account is signed in."""
        email = norm(facts.contact.get("email"))
        if not email:
            return False
        try:
            return bool(page.evaluate(
                """expected => [...document.querySelectorAll('input[id$="_email"], input[type="email"]')]
                    .some(el => String(el.value || '').trim().toLowerCase() === expected)""", email))
        except Exception:
            return False

    # ---- resume -----------------------------------------------------------------------

    def _attach_resume(self, page, facts, snap) -> str | None:
        name = facts.resume_path.name
        picker = next((item for item in snap["fields"] if item["kind"] in _CHOICE and "resume" in norm(item["key"] + item["label"])), None)
        if picker and picker["filled"]:
            # The account already has a resume selected. Uploading another copy would add
            # a duplicate to the profile and make the site re-fill the form from scratch.
            self.note("Used the resume already on file with the employer"
                      + ("" if norm(picker["value"]) == norm(name) else " (it has a different file name than your imported one)"))
            return None
        if picker and picker["kind"] == "combobox":
            # Reuse the copy already stored with the employer instead of uploading a duplicate.
            try:
                form.choose(page, picker, lambda labels: next((label for label in labels if norm(label) == norm(name)), None))
                self.note("Selected your resume already on file with the employer")
                return None
            except form.FieldError:
                pass
        uploads = [item for item in snap["fields"] if item["kind"] == "file"]
        if not uploads:
            if picker and picker["filled"]:
                self.note("Kept the resume already attached by the site")
                return None
            return None if not (picker and picker["required"]) else "The form has no resume upload control."
        form.control(page, uploads[0]).set_input_files(str(facts.resume_path), timeout=15000)
        try:
            confirm = page.locator('[data-test-id="confirm-upload-resume"]')
            confirm.wait_for(state="visible", timeout=4000)
            confirm.click(timeout=4000)
        except Exception:
            pass
        try:
            page.wait_for_load_state("networkidle", timeout=20000)
        except Exception:
            pass
        # The site parses the resume and may rewrite fields; wait until it settles.
        self._settled(page)
        attached = page.evaluate(
            """name => { const lower = name.toLowerCase();
                return [...document.querySelectorAll('input, [role="combobox"]')].some(el => String(el.value || '').toLowerCase().includes(lower))
                    || document.body.innerText.toLowerCase().includes(lower); }""", name)
        if not attached:
            after = form.snapshot(page)["fields"]
            chosen = next((item for item in after if item["kind"] in _CHOICE and "resume" in norm(item["key"] + item["label"])), None)
            required = uploads[0]["required"] or bool(chosen and chosen["required"])
            if not (chosen and chosen["filled"]) and required:
                return f"The site did not show {name} as attached after the upload."
        self.note(f"Attached {name}")
        return None

    # ---- questions --------------------------------------------------------------------

    def _fill(self, page, ctx: Context, handled: dict, missing: dict, problems: list, *, sensitive: bool) -> None:
        """Answer every visible field once; re-read the form after each answer so
        questions that only appear after an earlier answer are picked up too."""
        deferred: set[str] = set()
        for _ in range(200):
            snap = form.snapshot(page)
            target = next((item for item in snap["fields"]
                           if item["visible"] and item["kind"] != "file" and item["key"] not in handled
                           and item["key"] not in deferred), None)
            if target is None:
                return
            answer = resolve(target, ctx)
            is_sensitive = bool(answer and answer.get("sensitive")) or is_sensitive_label(target["label"])
            if is_sensitive and not sensitive:
                deferred.add(target["key"])
                continue
            if "resume" in norm(target["key"]) and target["kind"] in _CHOICE:
                handled[target["key"]] = "resume"
                continue
            try:
                handled[target["key"]] = self._answer(page, ctx, target, answer, missing)
            except form.FieldError as error:
                handled[target["key"]] = "error"
                self._unanswerable(page, ctx, target, missing, problems, str(error))
            except Exception as error:  # noqa: BLE001 - one bad control must not hide the rest
                handled[target["key"]] = "error"
                self.log.warning("field '%s' failed: %s", target["label"][:80], type(error).__name__)
                if target["required"] or not target["filled"]:
                    problems.append(f'Could not fill "{target["label"][:80]}" ({type(error).__name__})')

    def _unanswerable(self, page, ctx, target, missing, problems, reason) -> None:
        """Rin had an answer and the form would not take it. That is a question for you (your
        answer then replaces hers for this question), not a reason to give up on the form.
        Signature fields are the exception: they only ever follow your saved legal name."""
        if target["kind"] in _CHOICE:
            try:
                options = form.read_options(page, target)
            except Exception:
                options = []
            missing[target["key"]] = _question(target, options, ctx, reason=f"Rin's saved answer did not fit ({reason}).")
        elif target["kind"] != "checkbox" and not is_sensitive_label(target["label"]):
            missing[target["key"]] = _question(target, [], ctx, reason=f"Rin's saved answer did not fit ({reason}).")
        else:
            problems.append(f'"{target["label"][:80]}": {reason}')

    def _answer(self, page, ctx, target, answer, missing) -> str:
        kind, label = target["kind"], target["label"]
        if target["disabled"] and not target["readonly"]:
            return "skipped"
        if kind == "date":
            if target["required"] and not target["filled"]:
                missing[target["key"]] = _question(target, [], ctx, reason="Date pickers are not filled automatically.")
            return "skipped"
        if answer is not None and kind not in _CHOICE and kind != "checkbox" and "text" not in answer:
            # The rule that recognised this wording picks an option from a list ("Disability":
            # decline to say). This is a box to type in - another question that shares a word
            # with it - so Rin has no answer of her own and it is handled like any new question.
            answer = None
        if answer is None:
            if target["filled"]:
                self.note(f'Kept the value already on the form for "{label[:70]}"')
                return "kept"
            if not target["required"]:
                return "skipped"
            options = form.read_options(page, target) if kind in _CHOICE else []
            if len(options) == 1:
                # A required question with a single possible answer.
                form.choose(page, target, lambda labels: labels[0] if len(labels) == 1 else None)
                self.note(f'Selected the only option for "{label[:70]}"')
                return "filled"
            missing[target["key"]] = _question(target, options, ctx)
            return "missing"
        if "check" in answer:
            if kind != "checkbox":
                raise form.FieldError("the question is not a checkbox")
            form.set_checkbox(page, target, bool(answer["check"]))
            return "filled"
        patterns = answer.get("option")
        if patterns is None and kind in _CHOICE:
            patterns = ["^" + re.escape(norm(answer["text"])) + "$"]
        if kind in _CHOICE:
            if target["filled"] and pick_option([target["value"]], patterns):
                return "kept"
            form.choose(page, target, lambda labels: pick_option(labels, patterns), search=answer.get("search"))
            state = form.field_state(page, target) if kind == "combobox" else {"filled": True, "invalid": False}
            if state["invalid"]:
                raise form.FieldError("the site marked the choice invalid")
            return "filled"
        if kind == "checkbox":
            value = answer.get("text")
            form.set_checkbox(page, target, norm(value) in {"yes", "true", "checked"})
            return "filled"
        if not answer["text"]:
            missing[target["key"]] = _question(target, [], ctx)
            return "missing"
        result = form.fill_text(page, target, answer["text"])
        if result == "kept_locked":
            self.note(f'"{label[:70]}" is locked by your {ctx.tenant.employer} account; kept the value on the account')
            return "kept"
        if form.field_state(page, target)["invalid"]:
            raise form.FieldError("the site marked the answer invalid")
        return result

    # ---- submit -----------------------------------------------------------------------

    def _submit(self, page, tenant, job_id) -> Outcome:
        """Press Submit and decide what happened from the site's own signals.

        submitted    the success message appeared, or the submit request was accepted
        failed       the site visibly refused (validation errors, a rejected request,
                     or a button that did nothing); nothing was sent, so a retry is safe
        unconfirmed  anything else after the click - never retried automatically
        """
        posts, responses = [], []
        before = self._page_signature(form.snapshot(page))
        on_request = lambda request: posts.append(request.url) if request.method == "POST" else None  # noqa: E731
        on_response = lambda response: responses.append(response) if SUBMIT_API in response.url else None  # noqa: E731
        page.on("request", on_request)
        page.on("response", on_response)
        success = page.locator(SUCCESS).first
        try:
            page.locator(SUBMIT).click(timeout=10000)
            clicked_at = time.monotonic()
            while time.monotonic() - clicked_at < 90:
                page.wait_for_timeout(300)
                if success.is_visible():
                    break
                if responses:
                    # The request finished; give the confirmation a moment to render.
                    try:
                        success.wait_for(state="visible", timeout=20000)
                    except Exception:
                        pass
                    break
                waited = time.monotonic() - clicked_at
                if waited > 6 and not any(SUBMIT_API in url for url in posts):
                    # No submit request yet: either the site's validation stopped the click...
                    snap = form.snapshot(page)
                    if snap.get("errors") or any(item["visible"] and item["invalid"] for item in snap["fields"]):
                        break
                    if snap.get("submit") and self._page_signature(snap) != before:
                        break            # ...or it led to a further page of the application...
                    if waited > 20:      # ...or nothing is going to happen.
                        break
        finally:
            for event, handler in (("request", on_request), ("response", on_response)):
                try:
                    page.remove_listener(event, handler)
                except Exception:
                    pass

        confirmation = ""
        try:
            if success.is_visible():
                confirmation = ((page.locator("#form-submission-success-message").first.text_content(timeout=2000) or "").strip()
                                or "The site showed its confirmation page.")
        except Exception:
            pass
        shot = self._screenshot(page, tenant.key, job_id, "after-submit")
        try:
            self.log.info("%s/%s after Submit: %s | submit request sent: %s", tenant.key, job_id, page.evaluate(_AFTER_SUBMIT),
                          any(SUBMIT_API in url for url in posts))
        except Exception:
            pass
        accepted, message, status = None, "", None
        if responses:
            status = responses[-1].status
            try:
                body = responses[-1].json()
                data = body.get("data") if isinstance(body.get("data"), dict) else {}
                accepted = data.get("success") if isinstance(data.get("success"), bool) else body.get("success")
                message = str(body.get("error") or data.get("error") or data.get("message") or body.get("message") or "")[:300]
            except Exception:
                pass
        if confirmation or accepted is True:
            try:        # the confirmation can be a dialog; "Continue" only closes it
                dialog = page.locator(CONTINUE).first
                if dialog.is_visible():
                    dialog.click(timeout=3000)
            except Exception:
                pass
            return Outcome("submitted", f"{tenant.employer} confirmed the application.",
                           confirmation=confirmation or "The site accepted the application.", screenshot=shot)
        if responses and (accepted is False or (status is not None and status >= 400)):
            return Outcome("failed", f"{tenant.employer} rejected the application"
                           + (f": {message}" if message else f" (HTTP {status}).") + " Nothing was recorded as sent.", screenshot=shot)
        if not any(SUBMIT_API in url for url in posts):
            snap = form.snapshot(page)
            errors = snap.get("errors") or [item["label"] for item in snap["fields"] if item["visible"] and item["invalid"]]
            if errors:
                return Outcome("failed", "The site did not accept the form: " + "; ".join(text[:120] for text in errors[:5])
                               + ". Nothing was sent.", screenshot=shot)
            if snap.get("submit") and self._page_signature(snap) != before:
                return Outcome(NEXT_PAGE, "")
            if not any(tenant.host in url for url in posts):
                return Outcome("failed", "Pressing Submit did nothing on the site. Nothing was sent.", screenshot=shot)
        return Outcome("unconfirmed", "Submit was pressed but no confirmation appeared. "
                       f"Check your {tenant.employer} applications; Rin will not resend on her own.", screenshot=shot)

    @staticmethod
    def _page_signature(snap: dict) -> tuple:
        """Which questions are showing; a different set after Submit means a different page."""
        return tuple(sorted(item["key"] for item in snap["fields"] if item["visible"] and item["kind"] != "file"))

    def _screenshot(self, page, tenant_key, job_id, name) -> str:
        try:
            directory = apply_dir(self.root) / "shots"
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / f"{tenant_key}-{job_id}-{name}.png"
            page.screenshot(path=str(path), full_page=True, timeout=15000)
            return str(path)
        except Exception:
            return ""


def utc_day_start() -> float:
    now = time.time()
    return now - (now % 86400)
