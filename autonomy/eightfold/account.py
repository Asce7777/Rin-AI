"""What the signed-in employer account already knows about your applications.

Two read-only calls to the careers site, made from inside Rin's signed-in browser:

    apply_action   whether this account may apply to one job ("allowed", "applied", ...)
    applications   every application the account has on file

Rin uses them to skip jobs you have already applied to - by hand or through her -
instead of opening a form the site refuses to show. Both are the calls the
site's own pages make; nothing is changed on the account.
"""
from __future__ import annotations

import time
from urllib.parse import urlparse

from autonomy.eightfold.tenants import Tenant

_APPLY_ACTION = """async a => {
  try {
    const response = await fetch(`/api/pcsx/position_details?position_id=${a.id}&domain=${a.domain}&hl=en`, {credentials: 'same-origin'});
    if (!response.ok) return null;
    const body = await response.json();
    return (((body || {}).data || {}).positionUserActions || {}).applyAction || null;
  } catch (_) { return null; }
}"""

_APPLICATIONS = """async a => {
  try {
    const response = await fetch('/api/pcsx/dashboard/applications?domain=' + a.domain, {credentials: 'same-origin'});
    if (!response.ok) return null;
    const data = ((await response.json()) || {}).data || {};
    if (!Array.isArray(data.applications)) return null;
    return [...data.applications, ...(Array.isArray(data.inactiveApplications) ? data.inactiveApplications : [])]
      .map(item => ({job_id: String(item.pid || ''), title: String(item.positionTitle || ''),
                     location: String(item.positionLocation || ''), applied_on: String(item.appliedOn || ''),
                     applied_at: Number(item.appliedOnRaw || 0), can_reapply: !!item.allowReApply || !!item.isWithdrawn,
                     status: String(item.currentStatus || '')}))
      .filter(item => /^\\d+$/.test(item.job_id));
  } catch (_) { return null; }
}"""


def _on_site(page, tenant: Tenant) -> bool:
    return urlparse(page.url).hostname == tenant.host


def apply_action(page, tenant: Tenant, job_id: str) -> dict:
    """{'status': 'allowed' | 'applied' | ..., 'ineligibilityText': ...}; {} when unknown.

    The page must already be on the employer's site (the call uses its session).
    """
    for _ in range(2):
        try:
            action = page.evaluate(_APPLY_ACTION, {"id": str(job_id), "domain": tenant.domain})
            return action if isinstance(action, dict) else {}
        except Exception:
            if page.is_closed():
                raise
            page.wait_for_timeout(500)      # the page navigated under the call; ask once more
    return {}


def applications(page, tenant: Tenant) -> list[dict] | None:
    """Every application on the account, or None when the list is unavailable
    (signed out, offline, or the site changed)."""
    try:
        if not _on_site(page, tenant):
            page.goto(tenant.careers_url, wait_until="domcontentloaded")
        items = page.evaluate(_APPLICATIONS, {"domain": tenant.domain})
    except Exception:
        return None
    return items if isinstance(items, list) else None


def sync_applied(page, tenant: Tenant, store) -> int | None:
    """Record the account's applications in Rin's queue so those jobs are never
    opened again. Returns how many records changed, or None when unavailable."""
    items = applications(page, tenant)
    if items is None:
        return None
    changed = store.record_applied(tenant.key, [item for item in items if not item["can_reapply"]])
    store.set_meta(f"synced:{tenant.key}", str(time.time()))
    return changed
