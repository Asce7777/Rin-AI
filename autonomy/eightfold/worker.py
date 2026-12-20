"""Drain the application queue: one browser, one job at a time, until it is empty.

The worker needs nothing but the queue. It does not depend on Discord, the
voice assistant, or any other Rin service, and exits on its own when there is
nothing left to do.
"""
from __future__ import annotations

from pathlib import Path
import threading
import time

from autonomy.eightfold import api, form
from autonomy.eightfold.account import sync_applied
from autonomy.eightfold.apply import SUCCESS, Applier, Outcome, form_showing, get_logger, window_closed
from autonomy.eightfold.browser import BrowserBusy, BrowserUnavailable, open_browser, wait_for_sign_in
from autonomy.eightfold.facts import _read_json, _write_json, apply_dir, norm
from autonomy.eightfold.launch import record_pid, stop_requested, worker_lock
from autonomy.eightfold.store import ApplyStore
from autonomy.eightfold.tenants import tenant as get_tenant

# refresh_statuses: while the app is open, re-read application statuses from the employers every 6 hours.
DEFAULTS = {"show_browser": True, "daily_limit": 25, "pause_seconds": 8, "refresh_statuses": True}
# Blockers that apply to the whole employer account, not just one job.
_ACCOUNT_WIDE = {"needs_sign_in", "needs_terms"}
# The employers end a session after 20-30 idle minutes, so most runs begin signed out.
# With her window showing, Rin waits this long in it for you to sign in, then carries on.
SIGN_IN_WAIT_SECONDS = 300
SIGN_IN_STAGE = "Waiting for you to sign in"       # the Jobs page recognises this stage
# When a form stops Rin (a question only you can answer, or something she could not get past)
# and it is the last thing she has to do, her window stays on that form this long. Answer in
# the app and she carries on right there, or finish the form by hand in the window.
HOLD_SECONDS = 900
_HOLD_HINT = {
    "needs_answers": " Rin keeps her window on this form for {minutes} minutes: answer here and she carries on "
                     "from where she stopped, or finish it in the window yourself.",
    "needs_terms": " Rin keeps her window on this form for {minutes} minutes: accept the text and she carries on "
                   "from where she stopped.",
    "failed": " Rin keeps her window on this form for {minutes} minutes so you can finish it there yourself; "
              "everything she filled in is still on it.",
}
SENT_BY_YOU = "You finished and sent this one yourself in Rin's window."
_SUCCESS_PATH = "/careers/apply/success"


def load_settings(root) -> dict:
    saved = _read_json(apply_dir(root) / "settings.json") or {}
    settings = dict(DEFAULTS)
    for name in ("show_browser", "refresh_statuses"):
        if isinstance(saved.get(name), bool):
            settings[name] = saved[name]
    if type(saved.get("daily_limit")) is int and 1 <= saved["daily_limit"] <= 50:
        settings["daily_limit"] = saved["daily_limit"]
    if type(saved.get("pause_seconds")) in (int, float) and 0 <= saved["pause_seconds"] <= 600:
        settings["pause_seconds"] = saved["pause_seconds"]
    return settings


def save_settings(root, **changes) -> dict:
    settings = {**load_settings(root), **changes}
    _write_json(apply_dir(root) / "settings.json", {key: settings[key] for key in DEFAULTS})
    return load_settings(root)


def _describe(store: ApplyStore, job: dict, log) -> Outcome | None:
    """Look the posting up when it was queued from a bare link; detect closed postings."""
    if job["title"]:
        return None
    try:
        posting = api.position(get_tenant(job["tenant"]), job["job_id"])
    except LookupError:
        return Outcome("closed", "This posting is no longer listed.")
    except Exception as error:  # noqa: BLE001 - details are a convenience, not a requirement
        log.info("posting lookup failed for %s/%s: %s", job["tenant"], job["job_id"], type(error).__name__)
        return None
    store.describe(job["tenant"], job["job_id"], title=posting["title"], location=posting["location"], us=posting["us"])
    job.update(title=posting["title"], location=posting["location"], us=posting["us"])
    return None


def _skip_applied(page, store: ApplyStore, checked: set, say) -> int:
    """Once per employer per run: read the account's applications and take every
    queued job that is already on file out of the queue, without opening its form."""
    skipped = 0
    for key in sorted({row["tenant"] for row in store.list(("queued",))} - checked):
        checked.add(key)
        before = store.counts()["by_state"].get("queued", 0)
        if sync_applied(page, get_tenant(key), store) is None:
            continue        # signed out or unavailable: each form still checks for itself
        gone = before - store.counts()["by_state"].get("queued", 0)
        if gone > 0:
            skipped += gone
            say(f"  {gone} job{'s' if gone != 1 else ''} skipped: {get_tenant(key).employer} already has your application.")
    return skipped


def _sign_in_here(page, store: ApplyStore, job: dict, stopping, say, log) -> bool:
    """The account is signed out and Rin's window is on screen: ask for the sign-in right
    there instead of closing the window and sending you to a second one. True once the
    account is signed in. Rin never types or sees the password."""
    found = get_tenant(job["tenant"])
    store.stage(job["tenant"], job["job_id"], f"{SIGN_IN_STAGE} to {found.employer} in Rin's Chrome window")
    say(f"  Sign in to {found.employer} in Rin's Chrome window; she continues by herself.")
    try:
        signed_in = wait_for_sign_in(page, found, timeout=SIGN_IN_WAIT_SECONDS, stop=stopping)
    except Exception as error:  # noqa: BLE001 - a window that cannot show the page is the old "sign in" stop
        log.info("sign-in wait for %s ended early: %s", found.key, type(error).__name__)
        return False
    if signed_in is None:
        log.info("%s: not signed in within the wait (or the window was closed)", found.key)
        return False
    log.info("%s: signed in during the run", found.key)
    return True


def _others_waiting(store: ApplyStore, job: dict, outcome: Outcome) -> int:
    """Queued jobs Rin would still get to after this one stopped."""
    rows = store.list(("queued",))
    if outcome.state in _ACCOUNT_WIDE:      # the same employer's jobs are about to be held with it
        rows = [row for row in rows if row["tenant"] != job["tenant"]]
    return len(rows)


def _show_stop(page, outcome: Outcome) -> None:
    """Scroll the window to the question Rin stopped on (or the first gap in the form)."""
    try:
        fields = [item for item in form.snapshot(page)["fields"] if item["visible"] and item["kind"] != "file"]
        asked = {norm(question["label"]) for question in outcome.questions}
        target = next((item for item in fields if norm(item["label"]) in asked), None) or next(
            (item for item in fields if item["invalid"] or (item["required"] and not item["filled"] and not item["disabled"])), None)
        if target is not None:
            form.control(page, target).scroll_into_view_if_needed(timeout=2000)
    except Exception:  # noqa: BLE001 - a convenience; the form is on screen either way
        pass


def _sent_in_window(page, found, job_id: str, last_urls: dict) -> bool:
    """True once a tab of Rin's window shows the employer's own confirmation for this job,
    which means you pressed Submit yourself. Each tab's address is followed so that sending
    some other job in the same window is never taken for this one."""
    for tab in page.context.pages:
        if tab.is_closed() or found.host not in tab.url:
            continue
        if _SUCCESS_PATH not in tab.url and not tab.locator(SUCCESS).first.is_visible():
            last_urls[tab] = tab.url
        elif job_id in tab.url or job_id in last_urls.get(tab, ""):
            return True
    return False


def _hold_on_form(page, store: ApplyStore, job: dict, outcome: Outcome, stopping, say, log) -> str:
    """Rin stopped on this form and has nothing else to do: leave it on screen and wait for you.

        'resume'  the job is queued again (you answered, accepted, or pressed Try again):
                  carry on in this same form
        'sent'    you finished the form in the window and the employer confirmed it
        'over'    the wait ran out, you pressed Stop, the window was closed, the job was
                  removed, or other work arrived; the job keeps the state it stopped in
    """
    found, job_id = get_tenant(job["tenant"]), job["job_id"]
    _show_stop(page, outcome)
    say("  Rin's window stays on this form: answer in the app, or finish it there yourself.")
    log.info("%s/%s: keeping the window on the form (%s)", found.key, job_id, outcome.state)
    deadline, last_urls, ended = time.monotonic() + HOLD_SECONDS, {}, "the wait ran out"
    while time.monotonic() < deadline:
        if stopping():
            ended = "stop was pressed"
            break
        try:
            if _sent_in_window(page, found, job_id, last_urls):
                store.mark(found.key, job_id, "applied_by_you", SENT_BY_YOU)
                say(f"  {SENT_BY_YOU}")
                log.info("%s/%s: sent by the user in Rin's window", found.key, job_id)
                page.wait_for_timeout(4000)      # leave the employer's confirmation up for a moment
                return "sent"
            if page.is_closed():
                ended = "the window was closed"
                break
        except Exception:  # noqa: BLE001 - the window went away under us
            if (store.get(found.key, job_id) or {}).get("state") == "applied_by_you":
                return "sent"
            ended = "the window was closed"
            break
        state = (store.get(found.key, job_id) or {}).get("state")
        if state == "queued":
            store.note(found.key, job_id, "Rin carried on in the form she had open")
            return "resume"
        if state != outcome.state:
            ended = "the job was taken off her hands"
            break
        if store.counts()["by_state"].get("queued", 0):
            ended = "other applications were queued"
            break
        try:
            page.wait_for_timeout(700)
        except Exception:  # noqa: BLE001
            ended = "the window was closed"
            break
    if ended == "the wait ran out":
        store.note(found.key, job_id, f"Rin waited {HOLD_SECONDS // 60} minutes with the form open, then closed her window")
    log.info("%s/%s: stopped keeping the form open (%s)", found.key, job_id, ended)
    return "over"


def run_worker(root, *, stop: threading.Event | None = None, headless: bool | None = None,
               idle_exit_seconds: float = 0.0, say=print) -> dict:
    """Process queued applications. Returns a summary when the queue is empty.

    Only one worker runs at a time; a second call returns immediately.
    """
    root = Path(root).resolve()
    with worker_lock(root) as held:
        if not held:
            say("Rin is already working through the queue.")
            return {"processed": 0, "submitted": 0, "needs_you": 0, "failed": 0, "already_running": True}
        record_pid(root, "worker")
        return _drain(root, stop=stop or threading.Event(), headless=headless,
                      idle_exit_seconds=idle_exit_seconds, say=say)


def _drain(root, *, stop, headless, idle_exit_seconds, say) -> dict:
    store, log, settings = ApplyStore(root), get_logger(root), load_settings(root)
    headless = (not settings["show_browser"]) if headless is None else headless
    store.recover_interrupted()
    stop_requested(root, clear=True)          # a stale request must not stop a fresh run
    summary = {"processed": 0, "submitted": 0, "needs_you": 0, "failed": 0, "already_applied": 0}
    idle_since = None
    checked_accounts: set[str] = set()     # employers whose applications list was read this run
    asked_to_sign_in: set[str] = set()     # employers Rin already waited on this run
    window_closes = 0
    open_form = None                       # (tenant, job id) whose form Rin kept open for you

    def stopping() -> bool:
        if stop_requested(root, clear=True):
            stop.set()
            say("Stopping at your request.")
        return stop.is_set()

    while not stopping():
        if store.counts()["by_state"].get("queued", 0) == 0:
            idle_since = idle_since or time.monotonic()
            if time.monotonic() - idle_since >= idle_exit_seconds:
                break
            stop.wait(1.0)
            continue
        idle_since = None
        try:
            with open_browser(root, headless=headless) as page:
                while not stopping():
                    if store.sent_since(time.time() - 86400) >= settings["daily_limit"]:
                        held = store.hold_queued(None, "failed",
                                                 f"Daily limit of {settings['daily_limit']} applications reached. Ask again tomorrow or raise the limit.")
                        say(f"Daily limit reached; {held} job(s) left for later.")
                        return summary
                    if open_form is None:      # reading another employer's account would leave the open form
                        summary["already_applied"] += _skip_applied(page, store, checked_accounts, say)
                    job = store.next_queued(first=open_form)
                    if job is None:
                        break
                    tag = f"{job['employer']} {job['job_id']}"
                    # Back to the job whose form is still open: carry on in it instead of reloading.
                    carry_on = {"resume": True} if open_form == (job["tenant"], job["job_id"]) else {}
                    open_form = None
                    outcome = _describe(store, job, log)
                    if outcome is None:
                        say(f"Applying: {job['title'] or tag}")
                        applier = Applier(root, report=lambda stage, job=job: store.stage(job["tenant"], job["job_id"], stage),
                                          note=lambda message, job=job: store.note(job["tenant"], job["job_id"], message))
                        outcome = applier.run(page, job, submit=not job["practice"], **carry_on)
                    if outcome.state == "needs_sign_in" and not headless and job["tenant"] not in asked_to_sign_in:
                        asked_to_sign_in.add(job["tenant"])
                        if _sign_in_here(page, store, job, stopping, say, log):
                            # Signed in: read the account's applications, then start this job again.
                            checked_accounts.discard(job["tenant"])
                            store.finish(job["tenant"], job["job_id"], "queued", "Waiting for Rin")
                            store.note(job["tenant"], job["job_id"], "You signed in; Rin carried on with this job")
                            continue
                        if stop.is_set():
                            store.finish(job["tenant"], job["job_id"], "queued", "Waiting for Rin")
                            break
                    if outcome.state == "failed" and window_closed(page):
                        window_closes += 1
                        if window_closes == 1:
                            # Closed by accident, most likely: put the job back and carry on in a new window.
                            store.finish(job["tenant"], job["job_id"], "queued", "Waiting for Rin")
                            store.note(job["tenant"], job["job_id"], "Rin's browser window was closed; she reopened it and started this job again")
                            say("Rin's browser window was closed; reopening it once to continue.")
                            log.info("browser window closed during %s; reopening once", tag)
                            break
                        detail = ("Rin's browser window was closed again, so she stopped. Nothing was sent. "
                                  "Press Try again when you want her to continue.")
                        store.finish(job["tenant"], job["job_id"], "failed", detail)
                        held = store.hold_queued(None, "failed", detail)
                        say(f"Browser window closed twice; stopped with {held + 1} job(s) left.")
                        log.info("browser window closed twice; stopped")
                        summary["processed"] += 1
                        summary["failed"] += 1 + held
                        return summary
                    # Stopped on a form with nothing else left to do: the form stays on screen.
                    hold = (not headless and outcome.state in _HOLD_HINT and not stop.is_set()
                            and form_showing(page, job["tenant"], job["job_id"])
                            and not _others_waiting(store, job, outcome))
                    detail = outcome.detail + (_HOLD_HINT[outcome.state].format(minutes=HOLD_SECONDS // 60) if hold else "")
                    store.finish(job["tenant"], job["job_id"], outcome.state, detail, questions=outcome.questions,
                                 terms=outcome.terms, confirmation=outcome.confirmation, screenshot=outcome.screenshot)
                    log.info("%s -> %s: %s", tag, outcome.state, outcome.detail)
                    say(f"  {outcome.state}: {outcome.detail}")
                    summary["processed"] += 1
                    if outcome.state == "submitted":
                        summary["submitted"] += 1
                    elif outcome.state == "already_applied":
                        summary["already_applied"] += 1
                    elif outcome.state == "failed":
                        summary["failed"] += 1
                    elif outcome.state.startswith("needs_") or outcome.state == "unconfirmed":
                        summary["needs_you"] += 1
                    if outcome.state in _ACCOUNT_WIDE:
                        store.hold_queued(job["tenant"], outcome.state, outcome.detail, terms=outcome.terms)
                    elif outcome.state == "needs_setup":
                        store.hold_queued(None, outcome.state, outcome.detail)
                    elif outcome.state == "submitted" and store.counts()["by_state"].get("queued", 0):
                        stop.wait(settings["pause_seconds"])
                    if hold:
                        ended = _hold_on_form(page, store, job, outcome, stopping, say, log)
                        if ended != "over":      # the stop was not how this job ended after all
                            summary["failed" if outcome.state == "failed" else "needs_you"] -= 1
                        if ended == "resume":
                            summary["processed"] -= 1
                            open_form = (job["tenant"], job["job_id"])
        except (BrowserBusy, BrowserUnavailable) as error:
            held = store.hold_queued(None, "failed", str(error))
            say(f"{error} ({held} job(s) waiting)")
            log.warning("browser unavailable: %s", error)
            break
        except Exception as error:  # noqa: BLE001 - never leave a job stuck in 'working'
            log.exception("worker loop error")
            store.recover_interrupted()
            say(f"Worker error: {type(error).__name__}")
            stop.wait(3.0)
    return summary
