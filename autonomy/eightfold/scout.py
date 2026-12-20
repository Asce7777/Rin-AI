"""Auto-apply: look for new postings that fit you and queue them for Rin.

One pass:
    search each employer for each of your saved searches, newest first
    -> skip anything already applied to, queued, or scored before
    -> score the rest (match.py)
    -> queue the matches, up to what is left of today's limit
The worker then applies exactly as if you had ticked those jobs yourself.

Nothing is queued unless auto-apply is switched on; with it off, a pass still
scores new postings so the Find list can show how each one fits.
"""
from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from autonomy.eightfold import api, match
from autonomy.eightfold.apply import get_logger
from autonomy.eightfold.facts import apply_dir, load_facts
from autonomy.eightfold.store import ApplyStore
from autonomy.eightfold.tenants import TENANTS
from autonomy.eightfold.worker import load_settings

MAX_SCORED_PER_PASS = 60
PAGES_PER_SEARCH = 3
THOROUGH_EVERY_SECONDS = 24 * 3600      # how often every result page is read again, not just the newest


def _why(error: Exception) -> str:
    """An error for the log: its kind, plus the HTTP status when there is one."""
    status = getattr(error, "code", None) or getattr(error, "status", None)
    return f"{type(error).__name__}" + (f" (HTTP {status})" if status else "")


@contextmanager
def _single(root):
    """Only one pass at a time."""
    path = apply_dir(root) / "scout.lock"
    stream = path.open("a+b")
    held = False
    try:
        try:
            stream.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            held = True
        except OSError:
            pass
        yield held
    finally:
        if held:
            try:
                stream.seek(0)
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
        stream.close()


def scout_running(root) -> bool:
    with _single(root) as held:
        return not held


def start_scout(root) -> bool:
    """Run one pass in the background (detached, like the worker)."""
    root = Path(root).resolve()
    if scout_running(root):
        return False
    logs = root / ".rin" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    python = Path(sys.executable)
    quiet = python.with_name("pythonw.exe")
    with (logs / "apply-scout.out").open("ab") as output:
        subprocess.Popen([str(quiet if quiet.is_file() else python), "-u", "-m", "autonomy.eightfold", "scout"],
                         cwd=str(root), stdout=output, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return True


def last_pass(store: ApplyStore) -> dict:
    try:
        return json.loads(store.meta("scout") or "{}")
    except ValueError:
        return {}


def run_scout(root, *, say=print, judge=None, search=api.search, position=api.position, start_worker=None) -> dict:
    """One pass. Returns {checked, matched, queued, waiting, message, at}."""
    root = Path(root).resolve()
    with _single(root) as held:
        if not held:
            return {"message": "A check is already running."}
        from autonomy.eightfold.launch import record_pid
        record_pid(root, "scout")
        store, log = ApplyStore(root), get_logger(root)
        summary = _pass(root, store, log, say, judge, search, position, start_worker)
        summary["at"] = time.time()
        store.set_meta("scout", json.dumps(summary))
        say(summary["message"])
        log.info("auto-apply check: %s", summary["message"])
        return summary


def _pass(root, store, log, say, judge, search, position, start_worker) -> dict:
    criteria = match.load_criteria(root)
    summary = {"checked": 0, "matched": 0, "queued": 0, "waiting": 0, "auto_apply": criteria["auto_apply"]}
    problems = match.criteria_problems(criteria) + load_facts(root).problems()
    if problems:
        return {**summary, "message": "Auto-apply needs setup: " + " ".join(problems)}
    if not criteria["searches"]:
        return {**summary, "message": "Add at least one search (for example: systems engineer) so Rin knows where to look."}
    key = match.criteria_key(criteria)
    known, fits = store.states(), store.fits(key)
    started = time.time()
    cutoff = started - criteria["max_age_days"] * 86400 if criteria["max_age_days"] else 0

    # How far the last passes got. After a pass that read everything, a search only needs
    # its newest page(s): it stops at the first page with nothing new that reaches postings
    # the earlier pass already saw. Once a day every page is read regardless, in case an
    # employer published something with an older date.
    scope = key + "|" + json.dumps(
        [criteria["searches"], criteria["location"], criteria["employers"], criteria["max_age_days"]])
    try:
        coverage = json.loads(store.meta("scout:coverage") or "{}")
    except ValueError:
        coverage = {}
    if coverage.get("scope") != scope:
        coverage = {"scope": scope}
    seen_until = float(coverage.get("complete_at") or 0)
    thorough = not seen_until or started - float(coverage.get("thorough_at") or 0) >= THOROUGH_EVERY_SECONDS

    # 1. What is new since the last pass?
    found: dict[str, dict] = {}
    busy: dict[str, int] = {}          # employer -> the HTTP status its site started refusing with
    unread = failed_searches = 0       # postings / searches that could not be read this time
    for tenant_key in criteria["employers"]:
        if tenant_key not in TENANTS:
            continue
        for query in criteria["searches"]:
            if tenant_key in busy:
                break                                       # asking again only keeps the limit tripped
            for page_number in range(PAGES_PER_SEARCH):
                try:
                    result = search(TENANTS[tenant_key], query, criteria["location"],
                                    start=page_number * api.PAGE_SIZE, pages=1)
                except api.SiteBusy as error:
                    busy[tenant_key] = error.status
                    log.info("search stopped (%s, %s): the site is refusing requests (HTTP %s)", tenant_key, query, error.status)
                    break
                except Exception as error:  # noqa: BLE001 - one failed search must not end the pass
                    failed_searches += 1
                    log.info("search failed (%s, %s): %s", tenant_key, query, _why(error))
                    break
                new, reached_seen, aged_out = 0, False, False
                for job in result["jobs"]:
                    name = f'{job["tenant"]}/{job["job_id"]}'
                    if job.get("posted_ts") and job["posted_ts"] < cutoff:
                        aged_out = True
                        break                               # newest first: the rest are older still
                    if job.get("posted_ts") and job["posted_ts"] <= seen_until:
                        reached_seen = True
                    if name in found or name in fits or (job["tenant"], job["job_id"]) in known \
                            or not job["us"] or job["level"] == "senior":
                        continue
                    found[name] = job
                    new += 1
                if aged_out or result.get("next_start") is None or (not thorough and reached_seen and not new):
                    break
    ordered = sorted(found.values(), key=lambda job: job.get("posted_ts") or 0, reverse=True)
    fresh, held_over = ordered[:MAX_SCORED_PER_PASS], len(ordered) - min(len(ordered), MAX_SCORED_PER_PASS)

    def leftovers() -> str:
        """Say plainly when part of the list was not read, and that it is not lost."""
        parts = []
        if busy:
            names = " and ".join(sorted(TENANTS[name].employer for name in busy))
            parts.append(f"{names} stopped answering (the site limits how fast it can be read)")
        if held_over + unread:
            count = held_over + unread
            parts.append(f"{count} posting{'s were' if count != 1 else ' was'} left unread this time")
        if failed_searches:
            parts.append(f"{failed_searches} search{'es' if failed_searches != 1 else ''} did not go through")
        if not parts:
            return ""
        text = "; ".join(parts)
        return f" {text[0].upper()}{text[1:]}. Rin picks up where she left off on the next check."

    # 2. Score them.
    for job in fresh:
        if job["tenant"] in busy:
            held_over += 1
            continue
        try:
            full = position(TENANTS[job["tenant"]], job["job_id"])
            fit = match.evaluate({**job, **full}, criteria, root, judge=judge)
        except LookupError:
            continue
        except match.ModelUnavailable as error:
            store.set_meta("scout:coverage", json.dumps({**coverage, "complete_at": 0}))
            return {**summary, "message": f"{error} {summary['checked']} posting(s) were scored before that."}
        except api.SiteBusy as error:
            busy[job["tenant"]] = error.status
            held_over += 1
            log.info("stopped reading %s postings: the site is refusing requests (HTTP %s)", job["tenant"], error.status)
            continue
        except Exception as error:  # noqa: BLE001
            unread += 1
            log.info("could not score %s/%s: %s", job["tenant"], job["job_id"], _why(error))
            continue
        store.save_fit(job, key, fit)
        fits[f'{job["tenant"]}/{job["job_id"]}'] = {**fit, **{name: job.get(name) for name in ("tenant", "job_id", "title", "location", "us", "posted_ts")}}
        summary["checked"] += 1
        if fit["eligible"]:
            summary["matched"] += 1
            say(f"  match: {job['title']} ({job['location']}) - {fit['qualification_score']}% qualifications, {fit['interest']}% interest")

    complete = not busy and not unread and not held_over and not failed_searches
    store.set_meta("scout:coverage", json.dumps({
        "scope": scope, "complete_at": started if complete else 0,
        "thorough_at": started if complete and thorough else float(coverage.get("thorough_at") or 0)}))
    summary["unread"] = held_over + unread

    # 3. Queue matches that are not in the queue yet, newest first, within today's limit.
    known = store.states()
    waiting = sorted((fit for name, fit in fits.items() if fit.get("eligible") and (fit["tenant"], fit["job_id"]) not in known
                      and (not cutoff or not fit.get("posted_ts") or fit["posted_ts"] >= cutoff)),
                     key=lambda fit: fit.get("posted_ts") or 0, reverse=True)
    if not criteria["auto_apply"]:
        summary["waiting"] = len(waiting)
        return {**summary, "message": f"Checked {summary['checked']} new posting{'s' if summary['checked'] != 1 else ''}: "
                f"{len(waiting)} match you. Auto-apply is off, so nothing was queued." + leftovers()}
    counts = store.counts()
    room = max(0, load_settings(root)["daily_limit"] - store.sent_since(time.time() - 86400) - counts["active"])
    # An employer may cap how many applications an account has open (Northrop Grumman: 50).
    open_now: dict[str, int] = {}
    for row in store.list(limit=100000):
        if row["state"] in ("queued", "working") or (row["state"] in ("submitted", "already_applied", "applied_by_you")
                                                     and row.get("status_kind") not in ("rejected", "closed")):
            open_now[row["tenant"]] = open_now.get(row["tenant"], 0) + 1
    chosen, capped = [], set()
    for fit in waiting:
        if len(chosen) >= room:
            break
        limit = TENANTS[fit["tenant"]].active_limit if fit["tenant"] in TENANTS else 0
        if limit and open_now.get(fit["tenant"], 0) >= limit:
            capped.add(TENANTS[fit["tenant"]].employer)
            continue
        open_now[fit["tenant"]] = open_now.get(fit["tenant"], 0) + 1
        chosen.append(fit)
    if chosen:
        store.request([{"tenant": fit["tenant"], "job_id": fit["job_id"], "title": fit["title"], "location": fit["location"],
                        "us": fit["us"]} for fit in chosen])
        for fit in chosen:
            store.note(fit["tenant"], fit["job_id"], "Queued by auto-apply. " + fit.get("summary", ""))
        if start_worker is None:
            from autonomy.eightfold.launch import ensure_worker as start_worker
        start_worker(root)
    summary.update(queued=len(chosen), waiting=len(waiting) - len(chosen))
    return {**summary, "message": f"Checked {summary['checked']} new posting{'s' if summary['checked'] != 1 else ''}: "
            f"{len(chosen)} match{'es' if len(chosen) != 1 else ''} queued for Rin to apply"
            + (f", {summary['waiting']} more waiting." if summary["waiting"] else ".")
            + (f" {' and '.join(sorted(capped))} already has its maximum number of open applications from you." if capped else "")
            + leftovers()}
