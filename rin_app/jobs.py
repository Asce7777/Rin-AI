"""Jobs: the Control Center's bridge to Rin's application queue.

Everything the Jobs page does goes through here: searching an employer, asking
Rin to apply, signing in, answering a new question, accepting certification
text. Reads and network calls run off the UI thread; the queue itself lives in
``autonomy.eightfold`` and is shared with Discord and voice.
"""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import threading
import time

from PySide6.QtCore import QObject, QTimer, Signal, Slot

from autonomy.eightfold import api, facts, match
from autonomy.eightfold.launch import ensure_worker, request_stop, stop_checks, stop_now, worker_running
from autonomy.eightfold.scout import last_pass, scout_running, start_scout
from autonomy.eightfold.store import ACTIVE, DONE, NEEDS_YOU, ApplyStore
from autonomy.eightfold.tenants import TENANTS, parse_job_url, tenant
from autonomy.eightfold.worker import SIGN_IN_STAGE, load_settings, save_settings

TABS = {"progress": ACTIVE, "needs": NEEDS_YOU + ("ready",), "sent": DONE}


class JobsController(QObject):
    changed = Signal(dict)         # queue snapshot for the page and the dashboard
    search_ready = Signal(dict)    # one page of search results
    notice = Signal(str, str)      # (tone: 'info' | 'good' | 'warn', message)
    stopped = Signal()             # everything Rin was doing for applications has ended
    _stop_done = Signal()
    _snapshot_read = Signal(dict)
    _search_done = Signal(dict)

    def __init__(self, root, parent=None):
        super().__init__(parent)
        self.root = Path(root).resolve()
        self._store = None
        self._busy = False
        self._search_id = 0
        self._signing_in = None        # (tenant key, process)
        self._asked_sign_in = None     # employer whose sign-in Rin's own window is waiting on
        self._syncing = None           # process reading application statuses from the employers
        self._score_id = 0             # bumps to cancel a scoring run that is no longer wanted
        self._scoring = (0, 0)         # (scored, to score) for the Find list
        self._last_scout_try = 0.0
        self._kicked_at = 0.0          # when the worker was last asked to start
        self._stopping = None          # None | 'after' (the current application) | 'now'
        self._closing = False
        self._stop_done.connect(self._on_stop_done)
        self._snapshot: dict = {}
        self._snapshot_read.connect(self._on_snapshot)
        self._search_done.connect(self._on_search)
        self.timer = QTimer(self)
        self.timer.setInterval(2000)
        self.timer.timeout.connect(self.refresh)

    # ---- lifecycle --------------------------------------------------------------------

    def start(self):
        self.refresh()
        self.timer.start()

    def shutdown(self):
        self._closing = True
        self.timer.stop()
        if self._signing_in and self._signing_in[1].poll() is None:
            self._signing_in[1].terminate()
        self._signing_in = None
        self._score_id += 1

    def set_visible(self, visible: bool):
        self.timer.setInterval(2000 if visible else 10000)

    @property
    def store(self) -> ApplyStore:
        if self._store is None:
            self._store = ApplyStore(self.root)
        return self._store

    # ---- reading ----------------------------------------------------------------------

    @Slot()
    def refresh(self):
        self._poll_sign_in()
        if self._busy or self._closing:
            return
        self._busy = True

        def work():
            try:
                rows = self.store.list(limit=2000)
                saved = facts.load_facts(self.root)
                criteria = match.load_criteria(self.root)
                synced = [float(self.store.meta(f"synced:{key}") or 0) for key in TENANTS]
                report = {
                    "rows": rows, "counts": self.store.counts(), "worker_running": worker_running(self.root),
                    "states": {f"{key[0]}/{key[1]}": state for key, state in self.store.states().items()},
                    "criteria": criteria, "criteria_problems": match.criteria_problems(criteria),
                    "fits": self.store.fit_scores(match.criteria_key(criteria)), "scoring": list(self._scoring),
                    "scout": {**last_pass(self.store), "running": scout_running(self.root)},
                    "synced_at": max(synced) if synced else 0,
                    "syncing": bool(self._syncing and self._syncing.poll() is None),
                    "starting": time.time() - self._kicked_at < 20,
                    "setup": {"problems": saved.problems(), "legal_name": saved.legal_name or "",
                              "resume": saved.resume_path.name if saved.resume_path else "",
                              "saved_answers": [{"key": key, **value} for key, value in sorted(saved.saved.items())],
                              "accepted_terms": {key: len(value) for key, value in saved.accepted_terms.items()}},
                    "settings": load_settings(self.root)}
            except Exception as error:  # noqa: BLE001 - a locked database must not kill the UI
                report = {"error": f"The job queue could not be read ({type(error).__name__}). Retrying."}
            self._snapshot_read.emit(report)
        threading.Thread(target=work, name="rin-jobs-read", daemon=True).start()

    @Slot(dict)
    def _on_snapshot(self, report):
        self._busy = False
        if self._closing:
            return
        if "error" not in report:
            report["signing_in"] = self._signing_in[0] if self._signing_in else None
            # Say so when jobs you asked for turn out to be on file with the employer already.
            before, now = self._snapshot.get("states") or {}, report.get("states") or {}
            skipped = sum(1 for key, state in now.items() if state == "already_applied" and before.get(key) in ACTIVE)
            if skipped:
                self.notice.emit("info", f"{skipped} job{'s' if skipped != 1 else ''} you picked "
                                 f"{'were' if skipped != 1 else 'was'} already applied to, so Rin skipped "
                                 f"{'them' if skipped != 1 else 'it'}. See Sent.")
            # Say so once when Rin's browser window starts waiting for a sign-in.
            asking = next((row for row in report.get("rows") or [] if row["state"] == "working"
                           and str(row["stage"] or "").startswith(SIGN_IN_STAGE)), None)
            if asking and asking["tenant"] != self._asked_sign_in:
                self.notice.emit("warn", f"Rin needs you to sign in to {asking['employer']} in her Chrome window. "
                                         "She continues by herself once you are in.")
            self._asked_sign_in = asking["tenant"] if asking else None
            self._snapshot = report
            self._housekeeping(report)
        self.changed.emit(report if "error" in report else self._snapshot)

    def _housekeeping(self, report):
        """Things Rin does on her own while the app is open."""
        if self._stopping:
            return
        now = time.time()
        scout = report["scout"]
        if (report["criteria"]["auto_apply"] and not report["criteria_problems"] and not scout["running"]
                and now - float(scout.get("at") or 0) >= report["criteria"]["check_hours"] * 3600
                and now - self._last_scout_try >= 900):
            self._last_scout_try = now
            start_scout(self.root)
        if report["settings"].get("refresh_statuses", True) and report["synced_at"] \
                and now - report["synced_at"] >= 6 * 3600 and not report["syncing"] \
                and not report["worker_running"] and not self._signing_in:
            self.refresh_statuses(quiet=True)

    def snapshot(self) -> dict:
        return self._snapshot

    # ---- finding jobs -----------------------------------------------------------------

    def search(self, tenant_key: str, query: str, location: str, start: int = 0, pages: int = 10):
        self._search_id += 1
        request_id = self._search_id

        def work():
            report = {"request_id": request_id, "tenant": tenant_key, "start": start}
            try:
                result = api.search(tenant(tenant_key), query, location, start=start, pages=pages)
                known = self.store.states()
                for job in result["jobs"]:
                    job["state"] = known.get((job["tenant"], job["job_id"]), "")
                report.update(result)
            except api.SiteBusy as error:
                report["error"] = (f"{TENANTS[tenant_key].employer}'s job search is limiting how fast it can be read "
                                   f"(HTTP {error.status}). Give it a few minutes and search again.")
            except Exception as error:  # noqa: BLE001
                report["error"] = (f"{TENANTS[tenant_key].employer}'s job search did not respond "
                                   f"({type(error).__name__}). Check your connection and try again.")
            self._search_done.emit(report)
        threading.Thread(target=work, name="rin-jobs-search", daemon=True).start()
        return request_id

    @Slot(dict)
    def _on_search(self, report):
        if not self._closing and report["request_id"] == self._search_id:
            self.search_ready.emit(report)

    # ---- how well a posting fits ------------------------------------------------------

    def score(self, jobs: list[dict], *, again: bool = False):
        """Score postings in the background; results reach the page with the next refresh."""
        self._score_id += 1
        token = self._score_id
        criteria = match.load_criteria(self.root)
        if match.criteria_problems(criteria) or not jobs:
            self._scoring = (0, 0)
            return
        key = match.criteria_key(criteria)

        def work():
            known = {} if again else self.store.fit_scores(key)
            todo = [job for job in jobs if f'{job["tenant"]}/{job["job_id"]}' not in known]
            for index, job in enumerate(todo):
                if token != self._score_id or self._closing:
                    return
                self._scoring = (index, len(todo))
                try:
                    full = api.position(tenant(job["tenant"]), job["job_id"])
                    fit = match.evaluate({**job, **full}, criteria, self.root)
                except match.ModelUnavailable as error:
                    self.notice.emit("warn", str(error))
                    break
                except api.SiteBusy:
                    # Asking for the rest would only keep the site's limit tripped.
                    self.notice.emit("warn", f"{TENANTS[job['tenant']].employer}'s site is limiting how fast it can be read, "
                                             f"so {len(todo) - index} posting{'s are' if len(todo) - index != 1 else ' is'} "
                                             "not scored yet. Give it a few minutes, then refresh the list.")
                    break
                except Exception:  # noqa: BLE001 - a posting that vanished or could not be read is skipped
                    continue
                self.store.save_fit(job, key, fit)
            if token == self._score_id:
                self._scoring = (0, 0)
        threading.Thread(target=work, name="rin-jobs-score", daemon=True).start()

    def fit(self, job: dict) -> dict | None:
        try:
            return self.store.fit(job["tenant"], job["job_id"], match.criteria_key(match.load_criteria(self.root)))
        except Exception:  # noqa: BLE001
            return None

    def matches(self) -> list[dict]:
        """Postings Rin scored as a match that you have not applied to or queued, newest first."""
        try:
            known = self.store.states()
            fits = self.store.fits(match.criteria_key(match.load_criteria(self.root))).values()
        except Exception:  # noqa: BLE001
            return []
        jobs = [{"tenant": fit["tenant"], "employer": TENANTS[fit["tenant"]].employer, "job_id": fit["job_id"],
                 "title": fit["title"], "location": fit["location"], "level": api.title_level(fit["title"]),
                 "posted_ts": fit.get("posted_ts"), "us": fit["us"], "state": "",
                 "job_url": TENANTS[fit["tenant"]].job_url(fit["job_id"])}
                for fit in fits if fit.get("eligible") and fit["tenant"] in TENANTS and (fit["tenant"], fit["job_id"]) not in known]
        return sorted(jobs, key=lambda job: -(job["posted_ts"] or 0))

    def save_criteria(self, **changes) -> dict:
        saved = match.save_criteria(self.root, **changes)
        self.refresh()
        return saved

    def check_now(self):
        """One auto-apply check right away."""
        if start_scout(self.root):
            self._last_scout_try = time.time()
            self.notice.emit("info", "Rin is looking for new postings that fit you.")
        else:
            self.notice.emit("info", "Rin is already checking.")
        self.refresh()

    def refresh_statuses(self, *, quiet: bool = False) -> bool:
        """Read every application and its current status from the employer accounts."""
        if self._syncing and self._syncing.poll() is None:
            if not quiet:
                self.notice.emit("info", "Rin is already reading your applications.")
            return False
        python = Path(sys.executable).with_name("python.exe")
        try:
            self._syncing = subprocess.Popen(
                [str(python if python.is_file() else sys.executable), "-m", "autonomy.eightfold", "sync"],
                cwd=str(self.root), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        except OSError as error:
            if not quiet:
                self.notice.emit("warn", f"Rin could not read your applications ({type(error).__name__}).")
            return False
        if not quiet:
            self.notice.emit("info", "Rin is reading your applications and their status from the employer sites.")
        return True

    # ---- asking Rin to apply ----------------------------------------------------------

    def apply(self, jobs: list[dict], *, practice: bool = False) -> bool:
        """Queue jobs and make sure the worker is running."""
        try:
            results = self.store.request(jobs, practice=practice)
        except ValueError as error:
            self.notice.emit("warn", str(error))
            return False
        queued = sum(1 for item in results if item["queued"])
        skipped = len(results) - queued
        self._kick()
        message = (f"Rin is {'doing a practice run on' if practice else 'applying to'} {queued} job{'s' if queued != 1 else ''}."
                   if queued else "Nothing new to apply to.")
        if skipped:
            message += f" {skipped} already sent or in progress."
        self.notice.emit("good" if queued else "info", message)
        return bool(queued)

    def apply_link(self, url: str, *, practice: bool = False) -> bool:
        try:
            parse_job_url(url)
        except ValueError as error:
            self.notice.emit("warn", str(error))
            return False
        return self.apply([{"job_url": url.strip()}], practice=practice)

    def _kick(self):
        self._kicked_at = time.time()
        try:
            ensure_worker(self.root)
        except OSError as error:
            self.notice.emit("warn", f"Rin's application worker could not start ({type(error).__name__}).")
        self.refresh()

    def stop(self):
        request_stop(self.root)
        self.notice.emit("info", "Rin will stop after the application she is working on. The rest wait until you press Continue.")

    def resume(self):
        """Carry on with applications left waiting by Stop or a shutdown."""
        self._kick()

    def clear_waiting(self):
        for row in self.store.list(("queued",)):
            self.store.cancel(row["tenant"], row["job_id"])
        self.refresh()

    # ---- shutting down ----------------------------------------------------------------

    def activity(self) -> dict:
        """What would be interrupted by shutting down right now; empty when nothing is running."""
        try:
            working = self.store.list(("working",))
            waiting = self.store.counts()["by_state"].get("queued", 0)
            applying, checking = worker_running(self.root), scout_running(self.root)
        except Exception:  # noqa: BLE001
            return {}
        if not applying and not checking:
            return {}
        return {"applying": applying, "checking": checking, "waiting": waiting,
                "title": (working[0]["title"] or "an application") if working else "",
                "stage": working[0]["stage"] if working else ""}

    def shut_down(self, *, now: bool):
        """Stop everything Rin is doing for applications, then emit ``stopped``.

        now=False lets the application in progress finish (the rest wait in the queue);
        now=True ends it at once - except on the Submit step, which is always allowed
        to finish so an application is never left half-sent.
        """
        first = self._stopping is None
        self._stopping = "now" if now else (self._stopping or "after")
        self._score_id += 1
        for process in (self._signing_in[1] if self._signing_in else None, self._syncing):
            if process is not None and process.poll() is None:
                process.terminate()
        self._signing_in = None
        if not first:
            return

        def work():
            try:
                stop_checks(self.root)
                request_stop(self.root)
                deadline = time.monotonic() + 600
                while worker_running(self.root) and time.monotonic() < deadline:
                    if self._stopping == "now" and not any(
                            row["stage"] == "Submitting" for row in self.store.list(("working",))):
                        break
                    time.sleep(0.5)
                stop_now(self.root)             # ends whatever is left and tidies the queue
                match.unload_model(self.root)
            except Exception:  # noqa: BLE001 - shutting down must always finish
                pass
            self._stop_done.emit()
        threading.Thread(target=work, name="rin-jobs-stop", daemon=True).start()

    @Slot()
    def _on_stop_done(self):
        self.stopped.emit()

    # ---- things only you can do -------------------------------------------------------

    def sign_in(self, tenant_key: str) -> bool:
        """Open Rin's browser on the employer's sign-in page (a separate, visible window)."""
        if self._signing_in and self._signing_in[1].poll() is None:
            self.notice.emit("info", "The sign-in window is already open. Finish signing in there.")
            return False
        if worker_running(self.root):
            waiting = any(str(row["stage"] or "").startswith(SIGN_IN_STAGE) for row in self.store.list(("working",)))
            self.notice.emit("warn", "Rin already has her Chrome window open for this. Sign in there and she continues."
                             if waiting else "Rin is using her browser right now. Sign in when she finishes this "
                                             "application, or press Stop first.")
            return False
        python = Path(sys.executable).with_name("python.exe")
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        try:
            process = subprocess.Popen(
                [str(python if python.is_file() else sys.executable), "-m", "autonomy.eightfold", "signin", tenant_key],
                cwd=str(self.root), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                creationflags=flags, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        except OSError as error:
            self.notice.emit("warn", f"The sign-in window could not open ({type(error).__name__}).")
            return False
        self._signing_in = (tenant_key, process)
        self.notice.emit("info", f"Sign in to {TENANTS[tenant_key].employer} in the Chrome window that opened. "
                                 "It closes by itself once you are signed in.")
        self.refresh()
        return True

    def _poll_sign_in(self):
        if not self._signing_in:
            return
        tenant_key, process = self._signing_in
        code = process.poll()
        if code is None:
            return
        self._signing_in = None
        employer = TENANTS[tenant_key].employer
        if code == 0:
            self.notice.emit("good", f"Signed in to {employer}. Rin is continuing: her browser window reopens "
                                     "while she works, so leave it open.")
            self._kick()
        else:
            self.notice.emit("warn", f"Sign-in to {employer} was not completed.")

    def answer(self, row: dict, answers: dict[str, object]) -> bool:
        """Save answers to questions a form asked, then retry everything that was waiting on them."""
        try:
            for label, value in answers.items():
                facts.save_answer(self.root, label, value, us_job=bool(row.get("us", True)))
        except ValueError as error:
            self.notice.emit("warn", str(error))
            return False
        self.store.requeue(states=("needs_answers",))
        self._kick()
        self.notice.emit("good", "Saved. Rin will reuse these answers on every application that asks the same thing.")
        return True

    def accept_terms(self, tenant_key: str, paragraphs: list[str]) -> bool:
        try:
            facts.accept_terms(self.root, tenant_key, paragraphs)
        except ValueError as error:
            self.notice.emit("warn", str(error))
            return False
        self.store.requeue(tenant_key=tenant_key, states=("needs_terms",))
        # A job can wait on answers and on terms at once; retry those too.
        self.store.requeue(tenant_key=tenant_key, states=("needs_answers",))
        self._kick()
        self.notice.emit("good", f"Accepted. Rin can now sign {TENANTS[tenant_key].employer} applications for you.")
        return True

    def set_legal_name(self, name: str) -> bool:
        try:
            facts.set_legal_name(self.root, name)
        except ValueError as error:
            self.notice.emit("warn", str(error))
            return False
        self.store.requeue(states=("needs_setup",))
        self._kick()
        return True

    def forget_answer(self, key: str):
        facts.forget_answer(self.root, key)
        self.refresh()

    def save_settings(self, **changes):
        save_settings(self.root, **changes)
        self.refresh()

    def retry(self, row: dict, *, practice: bool | None = None):
        self.apply([{"tenant": row["tenant"], "job_id": row["job_id"], "title": row["title"],
                     "location": row["location"], "us": row["us"]}],
                   practice=row.get("practice", False) if practice is None else practice)

    def cancel(self, row: dict):
        if not self.store.cancel(row["tenant"], row["job_id"]):
            self.notice.emit("info", "That job can no longer be removed.")
        self.refresh()

    def mark(self, row: dict, state: str):
        detail = {"applied_by_you": "You reported applying yourself.",
                  "submitted": "You confirmed this application on the employer's site.",
                  "closed": "Dismissed."}[state]
        self.store.mark(row["tenant"], row["job_id"], state, detail)
        self.refresh()

    def events(self, row: dict) -> list[dict]:
        try:
            return self.store.events(row["tenant"], row["job_id"])
        except Exception:  # noqa: BLE001
            return []
