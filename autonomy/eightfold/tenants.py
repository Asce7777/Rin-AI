"""Eightfold employers ("tenants") and their job URLs.

Every Eightfold career site uses the same routes; only the host, the ``domain``
query value and a few employer-specific words differ. Adding an employer is one
record here.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
from urllib.parse import parse_qs, urlsplit


@dataclass(frozen=True)
class Tenant:
    key: str
    employer: str
    host: str
    domain: str
    # Saved-fact key answering "have you ever worked for <employer>?".
    prior_work_fact: str | None = None
    # Accessible names of harmless overlays to close before reading the form.
    overlays: tuple[str, ...] = ()
    # The most applications the employer lets one account have open at once (0: no limit).
    active_limit: int = 0

    @property
    def origin(self) -> str:
        return f"https://{self.host}"

    @property
    def careers_url(self) -> str:
        return f"{self.origin}/careers"

    @property
    def login_url(self) -> str:
        return f"{self.origin}/careers/login"

    def job_url(self, job_id: str) -> str:
        return f"{self.origin}/careers/job/{job_id}"

    def apply_url(self, job_id: str) -> str:
        return f"{self.origin}/careers/apply?pid={job_id}&domain={self.domain}"


TENANTS: dict[str, Tenant] = {
    "lockheed": Tenant(
        key="lockheed", employer="Lockheed Martin", host="lockheedmartin.eightfold.ai",
        domain="lockheedmartin.com", prior_work_fact="prior_lockheed_work",
        overlays=("Close welcome message",)),
    "northrop": Tenant(
        key="northrop", employer="Northrop Grumman", host="jobs.northropgrumman.com",
        domain="ngc.com", prior_work_fact="prior_northrop_work", active_limit=50,
        overlays=("Accept Cookies",)),
}

_JOB_ID = re.compile(r"[0-9]{6,20}")


def tenant(key: str) -> Tenant:
    try:
        return TENANTS[key]
    except KeyError:
        raise ValueError(f"Unknown employer '{key}'. Supported: {', '.join(TENANTS)}") from None


def parse_job_url(url: str) -> tuple[Tenant, str]:
    """Return (tenant, job id) for any job, apply or listing link of a supported employer."""
    if not isinstance(url, str) or len(url) > 2000:
        raise ValueError("Provide a job link")
    parts = urlsplit(url.strip())
    host = (parts.hostname or "").lower()
    found = next((item for item in TENANTS.values() if item.host == host), None)
    if parts.scheme != "https" or found is None:
        raise ValueError("That link is not a Lockheed Martin or Northrop Grumman careers job")
    path = parts.path.rstrip("/")
    match = re.fullmatch(r"/careers/job/([0-9]+)(?:-[^/]*)?", path)
    job_id = match.group(1) if match else None
    if job_id is None and path in {"/careers/apply", "/careers/apply/private", "/careers"}:
        job_id = next(iter(parse_qs(parts.query).get("pid", [])), None)
    if not job_id or not _JOB_ID.fullmatch(job_id):
        raise ValueError("That link does not point at a specific job")
    return found, job_id


def job_ref(tenant_key: str, job_id: str) -> tuple[Tenant, str]:
    if not isinstance(job_id, str) or not _JOB_ID.fullmatch(job_id):
        raise ValueError("Invalid job id")
    return tenant(tenant_key), job_id
