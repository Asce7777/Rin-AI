"""Public job search and posting details.

Eightfold career sites load their listings from an anonymous JSON API. Reading
it directly replaces rendering one browser page per ten jobs: a search is one
small request, with exact posting timestamps.
"""
from __future__ import annotations

import html
import json
import re
import threading
import time
from urllib.error import HTTPError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen

from autonomy.eightfold.tenants import Tenant

PAGE_SIZE = 10
_HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) RinJobSearch/1.0",
            "Accept": "application/json"}

# Titles Rin should not offer to an early-career engineer by default. The list
# view marks these instead of hiding them, and never blocks an explicit choice.
# Never an early-career role, whatever else the title says: management, late career
# levels ("E4", "L4", "Level 3", Northrop's trailing "- 3"), and student programmes.
_NOT_EARLY = re.compile(
    r"\b(?:principal|chief|manager|mgr|director|fellow|supervisor|vp|vice president|head of|"
    r"intern(?:ship)?|co-?op|student|skillbridge|apprentice)\b|\b(?:level|lvl)\s*[3-9]\b|\b[EL][3-9]\b|\b(?:III|IV|V)\b|"
    r"\s-\s*[3-9]\s*$", re.I)
_ENTRY = re.compile(r"\b(?:early career|entry|associate|asc|new grad|graduate|level\s*1|E1|junior|jr)\b", re.I)
# Senior unless the title also says entry level ("Asc Member Engineering Stf" is an entry role).
_SENIOR = re.compile(r"\b(?:sr|senior|staff|stf|lead|architect)\b", re.I)


def title_level(title: str) -> str:
    """'entry', 'senior' (senior, management or student - not for a graduate
    starting out) or 'open', from the title alone; advisory only."""
    title = title or ""
    if _NOT_EARLY.search(title):
        return "senior"
    if _ENTRY.search(title):
        return "entry"
    return "senior" if _SENIOR.search(title) else "open"


class SiteBusy(RuntimeError):
    """The careers site refused the request: too many in a short time, or it is having trouble.

    Both employers sit behind a request-rate limit. Once it trips, every further
    request fails at once and keeps the limit tripped, so callers stop and try
    again later instead of working through the rest of their list.
    """

    def __init__(self, status: int, retry_after: float | None = None):
        super().__init__(f"The careers site is limiting requests right now (HTTP {status}).")
        self.status, self.retry_after = status, retry_after


_MIN_GAP = 0.25                 # seconds between two requests to the same site
_last_request: dict[str, float] = {}
_pace = threading.Lock()


def _wait_turn(host: str) -> None:
    with _pace:
        wait = _last_request.get(host, 0.0) + _MIN_GAP - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _last_request[host] = time.monotonic()


def _get(url: str, fetch=None, timeout: float = 30.0) -> dict:
    if fetch is not None:
        return fetch(url)
    _wait_turn(urlsplit(url).netloc)
    try:
        with urlopen(Request(url, headers=_HEADERS), timeout=timeout) as response:  # noqa: S310 - fixed https hosts
            payload = json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        if error.code in (404, 410):
            raise LookupError("That posting is no longer listed") from None
        if error.code in (403, 405, 429) or error.code >= 500:
            try:
                retry_after = float(error.headers.get("Retry-After") or 0) or None
            except (TypeError, ValueError):
                retry_after = None
            raise SiteBusy(error.code, retry_after) from None
        raise
    if not isinstance(payload, dict):
        raise ValueError("Unexpected response from the careers site")
    return payload


def _position(tenant: Tenant, raw: dict) -> dict:
    job_id = str(raw.get("id") or "")
    locations = [value for value in (raw.get("locations") or []) if isinstance(value, str)]
    standardized = [value for value in (raw.get("standardizedLocations") or []) if isinstance(value, str)]
    title = str(raw.get("name") or "").strip()
    return {
        "tenant": tenant.key, "employer": tenant.employer, "job_id": job_id, "title": title,
        "location": "; ".join(locations)[:300], "locations": locations, "standardized_locations": standardized,
        "department": raw.get("department") or "", "display_id": raw.get("displayJobId") or "",
        "posted_ts": raw.get("postedTs") or raw.get("creationTs"),
        "work_option": raw.get("workLocationOption") or "",
        "experience": raw.get("efcustomTextLevelofexperience") or "",
        "level": title_level(title), "job_url": tenant.job_url(job_id), "us": is_us_job(locations + standardized),
    }


def search(tenant: Tenant, query: str = "", location: str = "", *, start: int = 0, pages: int = 1,
           fetch=None) -> dict:
    """Newest-first search. Returns {'total', 'jobs', 'next_start'}."""
    if not 1 <= pages <= 20 or start < 0:
        raise ValueError("Read between 1 and 20 result pages")
    jobs, total, seen = [], 0, set()
    for index in range(pages):
        offset = start + index * PAGE_SIZE
        params = urlencode({"domain": tenant.domain, "query": query.strip(), "location": location.strip(),
                            "start": offset, "sort_by": "timestamp"})
        try:
            payload = _get(f"{tenant.origin}/api/pcsx/search?{params}", fetch)
        except SiteBusy:
            if not jobs:
                raise
            # Keep the pages already read; the caller can ask for the rest later.
            return {"total": total, "jobs": jobs, "next_start": offset, "partial": True}
        data = payload.get("data") or {}
        total = int(data.get("count") or 0)
        batch = [item for item in (data.get("positions") or []) if isinstance(item, dict) and item.get("id")]
        for raw in batch:
            job = _position(tenant, raw)
            if job["job_id"] not in seen:
                seen.add(job["job_id"])
                jobs.append(job)
        if len(batch) < PAGE_SIZE or offset + PAGE_SIZE >= total:
            return {"total": total, "jobs": jobs, "next_start": None}
    return {"total": total, "jobs": jobs, "next_start": start + pages * PAGE_SIZE}


def position(tenant: Tenant, job_id: str, *, fetch=None) -> dict:
    """One posting with its plain-text description."""
    params = urlencode({"position_id": job_id, "domain": tenant.domain, "hl": "en"})
    payload = _get(f"{tenant.origin}/api/pcsx/position_details?{params}", fetch)
    data = payload.get("data")
    if not isinstance(data, dict) or not data.get("id"):
        raise LookupError("That posting is no longer listed")
    job = _position(tenant, data)
    description = re.sub(r"<(?:br|/p|/li|/h[1-6]|/div)\s*/?>", "\n", str(data.get("jobDescription") or ""), flags=re.I)
    description = html.unescape(re.sub(r"<[^>]+>", " ", description))
    job["description"] = re.sub(r"[ \t]+", " ", re.sub(r"\n\s*\n+", "\n\n", description)).strip()[:20000]
    job["apply_status"] = (((data.get("positionUserActions") or {}).get("applyAction") or {}).get("status"))
    return job


_US_STATES = ("AL AK AZ AR CA CO CT DE DC FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM "
              "NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY PR GU").split()
_US_TAIL = re.compile(r",\s*(?:" + "|".join(_US_STATES) + r")(?:,\s*(?:US|USA|United States))?\s*$")
_US_NAME = re.compile(r"(?:^|[,\-\s])(?:United States(?: of America)?|USA|US)(?:$|[,\-])", re.I)


def is_us_job(locations) -> bool:
    """True only when every listed location is recognisably in the United States."""
    values = [value for value in (locations or []) if isinstance(value, str) and value.strip()]
    return bool(values) and all(_US_TAIL.search(value) or _US_NAME.search(value) for value in values)
