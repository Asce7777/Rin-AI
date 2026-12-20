"""The application queue: one row per job, with its live stage and full history.

States
    queued          waiting for the worker
    working         Rin is on it right now (``stage`` says what she is doing)
    needs_sign_in   the employer account is signed out
    needs_answers   a required question has no saved answer (``questions`` lists them)
    needs_terms     the form shows certification text you have not accepted (``terms``)
    needs_setup     no resume / contact details / legal name saved yet
    ready           practice run finished: form filled, stopped before Submit
    submitted       the site confirmed the application
    unconfirmed     Submit was clicked but the site's confirmation was not seen;
                    never retried automatically - check the employer portal
    already_applied the site says an application already exists
    applied_by_you  you reported applying yourself
    closed          the posting is gone
    failed          something broke before anything was sent; safe to retry
    cancelled       you removed it from the queue
"""
from __future__ import annotations

from contextlib import closing, contextmanager
import json
from pathlib import Path
import sqlite3
import time

from autonomy.eightfold.facts import apply_dir
from autonomy.eightfold.tenants import TENANTS, parse_job_url, tenant as get_tenant

ACTIVE = ("queued", "working")
NEEDS_YOU = ("needs_sign_in", "needs_answers", "needs_terms", "needs_setup", "unconfirmed", "failed")
DONE = ("submitted", "already_applied", "applied_by_you")
FINAL = DONE + ("closed", "cancelled")
STATES = ACTIVE + NEEDS_YOU + DONE + ("ready", "closed", "cancelled")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS applications (
    tenant TEXT NOT NULL, job_id TEXT NOT NULL, job_url TEXT NOT NULL,
    title TEXT NOT NULL DEFAULT '', location TEXT NOT NULL DEFAULT '', us INTEGER NOT NULL DEFAULT 1,
    state TEXT NOT NULL, stage TEXT NOT NULL DEFAULT '', detail TEXT NOT NULL DEFAULT '',
    questions TEXT NOT NULL DEFAULT '[]', terms TEXT NOT NULL DEFAULT '[]',
    practice INTEGER NOT NULL DEFAULT 0, attempts INTEGER NOT NULL DEFAULT 0,
    requested_at REAL NOT NULL, updated_at REAL NOT NULL, submitted_at REAL,
    confirmation TEXT NOT NULL DEFAULT '', screenshot TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (tenant, job_id));
CREATE INDEX IF NOT EXISTS applications_state ON applications(state, requested_at);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT, tenant TEXT NOT NULL, job_id TEXT NOT NULL,
    at REAL NOT NULL, kind TEXT NOT NULL, message TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS events_job ON events(tenant, job_id, id);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS fits (
    tenant TEXT NOT NULL, job_id TEXT NOT NULL, criteria TEXT NOT NULL, evaluated_at REAL NOT NULL,
    title TEXT NOT NULL DEFAULT '', location TEXT NOT NULL DEFAULT '', us INTEGER NOT NULL DEFAULT 1, posted_ts REAL,
    eligible INTEGER NOT NULL, qualification_score INTEGER, interest INTEGER, detail TEXT NOT NULL,
    PRIMARY KEY (tenant, job_id));
"""
# Columns added after the first release: (name, definition).
_ADDED = (("status", "TEXT NOT NULL DEFAULT ''"), ("status_at", "REAL"))


def status_kind(status: str) -> str:
    """The employer's own status wording, sorted into what it means for you:
    'action' (they need something), 'review', 'rejected', 'closed', 'received' or ''."""
    text = (status or "").lower()
    if not text:
        return ""
    if any(word in text for word in ("next step", "additional information", "action", "assessment", "interview", "schedule", "offer")):
        return "action"
    if any(word in text for word in ("reject", "not selected", "no longer under consideration", "declined", "unsuccessful")):
        return "rejected"
    if any(word in text for word in ("closed", "filled", "cancel", "withdrawn")):
        return "closed"
    if any(word in text for word in ("review", "consider", "progress", "screen")):
        return "review"
    return "received"


def _row(row: sqlite3.Row) -> dict:
    item = dict(row)
    for key in ("questions", "terms"):
        try:
            item[key] = json.loads(item[key])
        except (TypeError, ValueError):
            item[key] = []
    item["employer"] = TENANTS[item["tenant"]].employer if item["tenant"] in TENANTS else item["tenant"]
    item["us"], item["practice"] = bool(item["us"]), bool(item["practice"])
    item["status_kind"] = status_kind(item.get("status") or "")
    return item


class ApplyStore:
    def __init__(self, root, *, clock=time.time):
        self.root = Path(root).resolve()
        self.path = apply_dir(self.root) / "apply.sqlite3"
        self.clock = clock
        with self._connect() as database:
            database.executescript(_SCHEMA)
            have = {row["name"] for row in database.execute("PRAGMA table_info(applications)")}
            for name, definition in _ADDED:
                if name not in have:
                    database.execute(f"ALTER TABLE applications ADD COLUMN {name} {definition}")
            if database.execute("SELECT 1 FROM meta WHERE key='imported_manual'").fetchone() is None:
                self._import_manual(database)

    @contextmanager
    def _connect(self):
        with closing(sqlite3.connect(self.path, timeout=15)) as database:
            database.row_factory = sqlite3.Row
            database.execute("PRAGMA journal_mode=WAL")
            database.execute("PRAGMA busy_timeout=15000")
            with database:
                yield database

    def _import_manual(self, database) -> None:
        """Carry over applications the user already reported sending themselves."""
        legacy = self.root / ".rin" / "manual-submissions.sqlite3"
        if legacy.is_file():
            try:
                with closing(sqlite3.connect(legacy.as_uri() + "?mode=ro", uri=True, timeout=2)) as old:
                    rows = old.execute("SELECT job_url, title, reported_at FROM manual_submissions").fetchall()
            except sqlite3.Error:
                rows = []
            for url, title, reported in rows:
                try:
                    found, job_id = parse_job_url(url)
                except ValueError:
                    continue
                now = float(reported or self.clock())
                database.execute(
                    "INSERT OR IGNORE INTO applications(tenant,job_id,job_url,title,state,detail,requested_at,updated_at,submitted_at)"
                    " VALUES(?,?,?,?,?,?,?,?,?)",
                    (found.key, job_id, found.job_url(job_id), title or "", "applied_by_you",
                     "You reported applying yourself.", now, now, now))
        database.execute("INSERT OR REPLACE INTO meta(key,value) VALUES('imported_manual','1')")

    # ---- queueing ---------------------------------------------------------------------

    def request(self, jobs: list[dict], *, practice: bool = False) -> list[dict]:
        """Queue jobs for application. Each job: {job_url | (tenant, job_id), title?, location?, us?}.

        Asking again is always meaningful: a job that needed you, failed, or was a
        practice run goes back in the queue. Sent applications are never repeated.
        """
        results, started = [], self.clock()
        with self._connect() as database:
            for index, job in enumerate(jobs):
                now = started + index * 1e-4      # keep the order the jobs were picked in
                if job.get("job_url") and not job.get("job_id"):
                    found, job_id = parse_job_url(job["job_url"])
                else:
                    found, job_id = get_tenant(job["tenant"]), str(job["job_id"])
                current = database.execute("SELECT * FROM applications WHERE tenant=? AND job_id=?",
                                           (found.key, job_id)).fetchone()
                if current is not None and current["state"] in DONE + ("unconfirmed",):
                    results.append({**_row(current), "queued": False})
                    continue
                if current is not None and current["state"] == "working":
                    results.append({**_row(current), "queued": True})
                    continue
                title = (job.get("title") or (current["title"] if current else "") or "")[:300]
                location = (job.get("location") or (current["location"] if current else "") or "")[:300]
                us = int(bool(job.get("us", current["us"] if current else True)))
                database.execute(
                    """INSERT INTO applications(tenant,job_id,job_url,title,location,us,state,stage,detail,practice,requested_at,updated_at)
                       VALUES(?,?,?,?,?,?,'queued','','Waiting for Rin',?,?,?)
                       ON CONFLICT(tenant,job_id) DO UPDATE SET state='queued',stage='',detail='Waiting for Rin',
                         questions='[]',terms='[]',practice=excluded.practice,title=excluded.title,
                         location=excluded.location,us=excluded.us,updated_at=excluded.updated_at""",
                    (found.key, job_id, found.job_url(job_id), title, location, us, int(practice), now, now))
                self._event(database, found.key, job_id, "queued",
                            "Practice run requested" if practice else "You asked Rin to apply")
                row = database.execute("SELECT * FROM applications WHERE tenant=? AND job_id=?", (found.key, job_id)).fetchone()
                results.append({**_row(row), "queued": True})
        return results

    def next_queued(self, *, skip_tenants=(), first=None) -> dict | None:
        """Take the oldest queued job; ``first`` = (tenant, job id) is taken ahead of the rest
        when it is queued (the job whose form Rin still has open)."""
        with self._connect() as database:
            database.execute("BEGIN IMMEDIATE")
            rows = database.execute("SELECT * FROM applications WHERE state='queued' ORDER BY requested_at, job_id").fetchall()
            row = next((item for item in rows if (item["tenant"], item["job_id"]) == first), None) \
                or next((item for item in rows if item["tenant"] not in skip_tenants), None)
            if row is None:
                return None
            database.execute("UPDATE applications SET state='working',stage='Starting',attempts=attempts+1,updated_at=? "
                             "WHERE tenant=? AND job_id=?", (self.clock(), row["tenant"], row["job_id"]))
            return _row(database.execute("SELECT * FROM applications WHERE tenant=? AND job_id=?",
                                         (row["tenant"], row["job_id"])).fetchone())

    def describe(self, tenant_key, job_id, *, title: str, location: str, us: bool) -> None:
        """Fill in posting details for a job that was queued from a bare link."""
        with self._connect() as database:
            database.execute("UPDATE applications SET title=?,location=?,us=? WHERE tenant=? AND job_id=?",
                             (title[:300], location[:300], int(us), tenant_key, job_id))

    def hold_queued(self, tenant_key: str | None, state: str, detail: str, *, terms=None) -> int:
        """An account-wide blocker applies to every queued job of that employer:
        mark them all at once instead of opening each form to rediscover it."""
        with self._connect() as database:
            query, values = "SELECT tenant, job_id FROM applications WHERE state='queued'", []
            if tenant_key:
                query += " AND tenant=?"
                values.append(tenant_key)
            rows = database.execute(query, values).fetchall()
            for row in rows:
                database.execute("UPDATE applications SET state=?,stage='',detail=?,terms=?,updated_at=? WHERE tenant=? AND job_id=?",
                                 (state, detail[:1000], json.dumps(terms or [], ensure_ascii=False), self.clock(),
                                  row["tenant"], row["job_id"]))
                self._event(database, row["tenant"], row["job_id"], state, detail)
            return len(rows)

    def recover_interrupted(self) -> int:
        """A worker that died mid-run leaves 'working' rows. Nothing was submitted
        unless the run had reached the Submit click, which is recorded separately."""
        with self._connect() as database:
            rows = database.execute("SELECT tenant, job_id, stage FROM applications WHERE state='working'").fetchall()
            for row in rows:
                clicked = row["stage"] == "Submitting"
                database.execute("UPDATE applications SET state=?,stage='',detail=?,updated_at=? WHERE tenant=? AND job_id=?",
                                 ("unconfirmed" if clicked else "queued",
                                  "Rin stopped while submitting. Check the employer portal before retrying."
                                  if clicked else "Waiting for Rin", self.clock(), row["tenant"], row["job_id"]))
                self._event(database, row["tenant"], row["job_id"], "recovered",
                            "Interrupted while submitting" if clicked else "Interrupted run re-queued")
            return len(rows)

    # ---- progress ---------------------------------------------------------------------

    def _event(self, database, tenant_key, job_id, kind, message) -> None:
        database.execute("INSERT INTO events(tenant,job_id,at,kind,message) VALUES(?,?,?,?,?)",
                         (tenant_key, job_id, self.clock(), kind, str(message)[:1000]))

    def stage(self, tenant_key, job_id, stage: str) -> None:
        with self._connect() as database:
            database.execute("UPDATE applications SET stage=?,updated_at=? WHERE tenant=? AND job_id=? AND state='working'",
                             (stage[:200], self.clock(), tenant_key, job_id))
            self._event(database, tenant_key, job_id, "stage", stage)

    def note(self, tenant_key, job_id, message: str) -> None:
        with self._connect() as database:
            self._event(database, tenant_key, job_id, "note", message)
    def finish(self, tenant_key, job_id, state: str, detail: str, *, questions=None, terms=None,
               confirmation: str = "", screenshot: str = "", title: str | None = None) -> None:
        if state not in STATES:
            raise ValueError(f"Unknown application state {state}")
        now = self.clock()
        with self._connect() as database:
            database.execute(
                """UPDATE applications SET state=?,stage='',detail=?,questions=?,terms=?,confirmation=?,
                   screenshot=CASE WHEN ?<>'' THEN ? ELSE screenshot END,
                   title=CASE WHEN ?<>'' THEN ? ELSE title END,
                   submitted_at=CASE WHEN ?='submitted' THEN ? ELSE submitted_at END,updated_at=?
                   WHERE tenant=? AND job_id=?""",
                (state, detail[:1000], json.dumps(questions or [], ensure_ascii=False),
                 json.dumps(terms or [], ensure_ascii=False), confirmation[:500], screenshot, screenshot,
                 title or "", title or "", state, now, now, tenant_key, job_id))
            self._event(database, tenant_key, job_id, state, detail)

    def record_applied(self, tenant_key: str, items: list[dict]) -> int:
        """Applications the employer account already has on file (see account.py).

        Each item: {job_id, title?, location?, applied_on?, applied_at?, status?}. A job
        Rin has never seen is added as already applied; a job that was waiting, failed
        or queued becomes already applied; an unconfirmed submission is confirmed.
        The employer's current status ("Rejected", "Additional information needed",
        ...) is kept for every one of them, and a change is written to the job's history.
        Returns the number of records whose state changed.
        """
        found, changed = get_tenant(tenant_key), 0
        with self._connect() as database:
            for item in items:
                job_id = str(item.get("job_id") or "")
                if not job_id.isdigit():
                    continue
                when = float(item.get("applied_at") or 0) or self.clock()
                on = str(item.get("applied_on") or "").strip()
                detail = f"{found.employer} has your application on file" + (f" (applied on {on})." if on else ".")
                current = database.execute("SELECT state, status FROM applications WHERE tenant=? AND job_id=?",
                                           (found.key, job_id)).fetchone()
                status = " ".join(str(item.get("status") or "").split())[:200]
                if current is not None and status and status != current["status"]:
                    database.execute("UPDATE applications SET status=?,status_at=? WHERE tenant=? AND job_id=?",
                                     (status, self.clock(), found.key, job_id))
                    if current["status"]:
                        self._event(database, found.key, job_id, "status", f"{found.employer} changed the status to: {status}")
                if current is None:
                    database.execute(
                        "INSERT INTO applications(tenant,job_id,job_url,title,location,state,detail,requested_at,updated_at,"
                        "submitted_at,status,status_at) VALUES(?,?,?,?,?,'already_applied',?,?,?,?,?,?)",
                        (found.key, job_id, found.job_url(job_id), str(item.get("title") or "")[:300],
                         str(item.get("location") or "")[:300], detail, when, when, when, status, self.clock()))
                elif current["state"] == "unconfirmed":
                    detail = f"Confirmed: {detail}"
                    database.execute("UPDATE applications SET state='submitted',stage='',detail=?,updated_at=?,"
                                     "submitted_at=COALESCE(submitted_at,?) WHERE tenant=? AND job_id=?",
                                     (detail, self.clock(), when, found.key, job_id))
                    self._event(database, found.key, job_id, "submitted", detail)
                elif current["state"] not in DONE + ("working",):
                    database.execute("UPDATE applications SET state='already_applied',stage='',detail=?,questions='[]',terms='[]',"
                                     "updated_at=?,submitted_at=COALESCE(submitted_at,?) WHERE tenant=? AND job_id=?",
                                     (detail, self.clock(), when, found.key, job_id))
                    self._event(database, found.key, job_id, "already_applied", detail)
                else:
                    continue
                changed += 1
        return changed

    # ---- user actions -----------------------------------------------------------------

    def requeue(self, *, tenant_key: str | None = None, states=("needs_sign_in",)) -> int:
        """Put jobs that were waiting on you back in the queue once you have acted."""
        marks = ",".join("?" for _ in states)
        with self._connect() as database:
            query = f"SELECT tenant, job_id FROM applications WHERE state IN ({marks})"
            values = list(states)
            if tenant_key:
                query += " AND tenant=?"
                values.append(tenant_key)
            rows = database.execute(query, values).fetchall()
            for row in rows:
                database.execute("UPDATE applications SET state='queued',stage='',detail='Waiting for Rin',updated_at=? "
                                 "WHERE tenant=? AND job_id=?", (self.clock(), row["tenant"], row["job_id"]))
                self._event(database, row["tenant"], row["job_id"], "queued", "Back in the queue")
            return len(rows)

    def cancel(self, tenant_key, job_id) -> bool:
        with self._connect() as database:
            changed = database.execute(
                "UPDATE applications SET state='cancelled',stage='',detail='Removed from the queue',updated_at=? "
                "WHERE tenant=? AND job_id=? AND state NOT IN ('working','submitted','unconfirmed','already_applied','applied_by_you')",
                (self.clock(), tenant_key, job_id)).rowcount
            if changed:
                self._event(database, tenant_key, job_id, "cancelled", "You removed this job from the queue")
            return bool(changed)

    def mark(self, tenant_key, job_id, state: str, detail: str) -> None:
        """User-reported outcome: 'applied_by_you', or resolving an 'unconfirmed' run."""
        if state not in {"applied_by_you", "submitted", "queued", "closed"}:
            raise ValueError("Unsupported outcome")
        now = self.clock()
        with self._connect() as database:
            database.execute(
                "UPDATE applications SET state=?,stage='',detail=?,questions='[]',terms='[]',updated_at=?,"
                "submitted_at=CASE WHEN ? IN ('submitted','applied_by_you') THEN COALESCE(submitted_at,?) ELSE submitted_at END "
                "WHERE tenant=? AND job_id=?", (state, detail[:500], now, state, now, tenant_key, job_id))
            self._event(database, tenant_key, job_id, state, detail)

    # ---- reading ----------------------------------------------------------------------

    def get(self, tenant_key, job_id) -> dict | None:
        with self._connect() as database:
            row = database.execute("SELECT * FROM applications WHERE tenant=? AND job_id=?", (tenant_key, job_id)).fetchone()
            return _row(row) if row else None

    def list(self, states=None, *, limit: int = 500) -> list[dict]:
        with self._connect() as database:
            if states:
                marks = ",".join("?" for _ in states)
                rows = database.execute(f"SELECT * FROM applications WHERE state IN ({marks}) ORDER BY updated_at DESC LIMIT ?",
                                        (*states, limit)).fetchall()
            else:
                rows = database.execute("SELECT * FROM applications ORDER BY updated_at DESC LIMIT ?", (limit,)).fetchall()
            return [_row(row) for row in rows]

    def states(self) -> dict[tuple[str, str], str]:
        """(tenant, job id) -> state for every known job; used to badge search results."""
        with self._connect() as database:
            return {(row["tenant"], row["job_id"]): row["state"]
                    for row in database.execute("SELECT tenant, job_id, state FROM applications")}

    def counts(self) -> dict:
        with self._connect() as database:
            by_state = {row["state"]: row["n"] for row in
                        database.execute("SELECT state, COUNT(*) AS n FROM applications GROUP BY state")}
        return {"by_state": by_state,
                "active": sum(by_state.get(state, 0) for state in ACTIVE),
                "needs_you": sum(by_state.get(state, 0) for state in NEEDS_YOU),
                "sent": sum(by_state.get(state, 0) for state in DONE),
                "ready": by_state.get("ready", 0)}

    def events(self, tenant_key, job_id, *, limit: int = 60) -> list[dict]:
        with self._connect() as database:
            rows = database.execute("SELECT at, kind, message FROM events WHERE tenant=? AND job_id=? ORDER BY id DESC LIMIT ?",
                                    (tenant_key, job_id, limit)).fetchall()
            return [dict(row) for row in reversed(rows)]

    def sent_since(self, since: float) -> int:
        with self._connect() as database:
            return database.execute("SELECT COUNT(*) FROM applications WHERE state='submitted' AND submitted_at>=?",
                                    (since,)).fetchone()[0]

    def news_since(self, since: float, *, until: float | None = None, limit: int = 20) -> dict:
        """What changed after ``since`` (and up to ``until``), for telling the user: applications
        Rin sent, ones that now need the user, and applications whose employer status changed
        (oldest first)."""
        until = float("inf") if until is None else until
        with self._connect() as database:
            sent = database.execute(
                "SELECT * FROM applications WHERE state='submitted' AND practice=0 AND submitted_at>? "
                "AND submitted_at<=? ORDER BY submitted_at LIMIT ?", (since, until, limit)).fetchall()
            marks = ",".join("?" for _ in NEEDS_YOU)
            needs = database.execute(
                f"SELECT * FROM applications WHERE state IN ({marks}) AND practice=0 AND updated_at>? "
                "AND updated_at<=? ORDER BY updated_at LIMIT ?", (*NEEDS_YOU, since, until, limit)).fetchall()
            changed = database.execute(
                "SELECT a.* FROM applications a JOIN (SELECT tenant, job_id, MAX(at) AS at FROM events "
                "WHERE kind='status' AND at>? AND at<=? GROUP BY tenant, job_id) e "
                "ON e.tenant=a.tenant AND e.job_id=a.job_id ORDER BY e.at LIMIT ?", (since, until, limit)).fetchall()
        return {"sent": [_row(row) for row in sent], "needs_you": [_row(row) for row in needs],
                "status_changed": [_row(row) for row in changed]}

    # ---- fit scores -------------------------------------------------------------------

    def save_fit(self, job: dict, criteria_key: str, fit: dict) -> None:
        with self._connect() as database:
            database.execute(
                "INSERT OR REPLACE INTO fits(tenant,job_id,criteria,evaluated_at,title,location,us,posted_ts,eligible,"
                "qualification_score,interest,detail) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                (job["tenant"], str(job["job_id"]), criteria_key, self.clock(), str(job.get("title") or "")[:300],
                 str(job.get("location") or "")[:300], int(bool(job.get("us", True))), job.get("posted_ts"),
                 int(bool(fit.get("eligible"))), fit.get("qualification_score"), fit.get("interest"),
                 json.dumps(fit, ensure_ascii=False)))

    def fit_scores(self, criteria_key: str) -> dict[str, list]:
        """'tenant/job id' -> [is a match, qualifications %, interest %] for the list view."""
        with self._connect() as database:
            return {f'{row["tenant"]}/{row["job_id"]}': [bool(row["eligible"]), row["qualification_score"], row["interest"]]
                    for row in database.execute(
                        "SELECT tenant, job_id, eligible, qualification_score, interest FROM fits WHERE criteria=?", (criteria_key,))}

    def fit(self, tenant_key: str, job_id: str, criteria_key: str) -> dict | None:
        with self._connect() as database:
            row = database.execute("SELECT detail, evaluated_at FROM fits WHERE tenant=? AND job_id=? AND criteria=?",
                                   (tenant_key, str(job_id), criteria_key)).fetchone()
        if row is None:
            return None
        try:
            return {**json.loads(row["detail"]), "evaluated_at": row["evaluated_at"]}
        except ValueError:
            return None

    def fits(self, criteria_key: str) -> dict[str, dict]:
        """'tenant/job id' -> fit, for scores made with the current criteria."""
        found = {}
        with self._connect() as database:
            for row in database.execute("SELECT * FROM fits WHERE criteria=?", (criteria_key,)):
                try:
                    fit = json.loads(row["detail"])
                except ValueError:
                    continue
                fit.update(tenant=row["tenant"], job_id=row["job_id"], title=row["title"], location=row["location"],
                           us=bool(row["us"]), posted_ts=row["posted_ts"], evaluated_at=row["evaluated_at"])
                found[f'{row["tenant"]}/{row["job_id"]}'] = fit
        return found

    def meta(self, key: str, default: str | None = None) -> str | None:
        with self._connect() as database:
            row = database.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
            return row["value"] if row else default

    def set_meta(self, key: str, value: str) -> None:
        with self._connect() as database:
            database.execute("INSERT OR REPLACE INTO meta(key,value) VALUES(?,?)", (key, value))
