"""Rin's own Google Chrome profile: one signed-in browser shared by every employer.

The profile lives at ``.rin/lm-browser/chrome-profile`` and is separate from your
everyday Chrome (cookies are per site, so each employer signs in alongside the
others). Only one browser may use the profile at a time, so callers wait their
turn instead of failing.

Sign-in is always done by the user in a visible window. Rin never sees, types
or stores a password or MFA code.
"""
from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import time

from autonomy.eightfold.tenants import Tenant

NAVIGATION_TIMEOUT_MS = 45000
BROWSER_CHANNEL, BROWSER_NAME, PROFILE_FOLDER = "chrome", "Google Chrome", "chrome-profile"

# Platform-wide signals, valid on every Eightfold tenant.
AUTH_STATE = r"""() => {
  const compact = v => String(v || '').replace(/\s+/g, ' ').trim();
  const visible = el => {
    if (!el || !el.getClientRects().length) return false;
    const style = getComputedStyle(el);
    return style.display !== 'none' && style.visibility !== 'hidden';
  };
  const controls = [...document.querySelectorAll('a, button, [role="button"], [role="link"], [role="menuitem"]')].filter(visible);
  const name = el => compact(el.getAttribute('aria-label') || el.textContent);
  const signIn = controls.some(el => /^(sign ?in|log ?in)$/i.test(name(el)));
  const prompt = !!document.querySelector('#auth-entry-email-input') ||
      [...document.querySelectorAll('input[type="password"]')].some(visible) ||
      [...document.querySelectorAll('h1, h2')].some(h => visible(h) && /^(sign in|log in|verify your)/i.test(compact(h.textContent)));
  const account = controls.some(el => el.getAttribute('aria-haspopup') && /\baccount$/i.test(compact(el.getAttribute('aria-label'))));
  const logout = controls.some(el => /^(log ?out|sign ?out)$/i.test(name(el)));
  let gated = false;
  try {
    const data = JSON.parse((document.getElementById('pcsx-data') || {}).textContent || '{}');
    gated = !!(((data.configs || {}).pcsxConfig || {}).applyFormConfig || {}).disableLoggedOutApply;
  } catch (_) {}
  const form = !!document.querySelector('[data-test-id="submitApplicationButton"], [data-test-id="updateApplicationButton"]');
  // A signed-in applicant's account email is filled in and locked on the form.
  const emailLocked = [...document.querySelectorAll('input[id$="_email"], input[type="email"]')]
      .some(el => visible(el) && el.readOnly && String(el.value || '').includes('@'));
  return {signed_in: account || logout || emailLocked || (form && gated), signed_out: signIn || prompt};
}"""


def profile_dir(root) -> Path:
    directory = Path(root).resolve() / ".rin" / "lm-browser"
    directory.mkdir(parents=True, exist_ok=True)
    return directory


@contextmanager
def _profile_lock(root, wait_seconds: float):
    """Exclusive use of the browser profile; waits for another run to finish."""
    path = profile_dir(root) / "session.lock"
    stream = path.open("a+b")
    locked = False
    deadline = time.monotonic() + wait_seconds
    try:
        while True:
            try:
                stream.seek(0)
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                locked = True
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise BrowserBusy("Rin's browser is in use by another task. Try again in a moment.") from None
                time.sleep(0.5)
        yield
    finally:
        if locked:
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


class BrowserBusy(RuntimeError):
    pass


class BrowserUnavailable(RuntimeError):
    pass


@contextmanager
def open_browser(root, *, headless: bool, wait_seconds: float = 120.0):
    """Yield a Playwright page on Rin's persistent Chrome profile."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        raise BrowserUnavailable("Playwright is not installed. Run: .venv\\Scripts\\pip install -r requirements-browser.txt") from None
    with _profile_lock(root, wait_seconds):
        with sync_playwright() as playwright:
            try:
                context = playwright.chromium.launch_persistent_context(
                    user_data_dir=str(profile_dir(root) / PROFILE_FOLDER), channel=BROWSER_CHANNEL, headless=headless,
                    viewport={"width": 1280, "height": 900}, timeout=NAVIGATION_TIMEOUT_MS)
            except Exception as error:
                raise BrowserUnavailable(f"{BROWSER_NAME} could not be started ({type(error).__name__}).") from error
            try:
                context.set_default_timeout(15000)
                context.set_default_navigation_timeout(NAVIGATION_TIMEOUT_MS)
                page = context.pages[0] if context.pages else context.new_page()
                yield page
            finally:
                try:
                    context.close()
                except Exception:
                    pass


def auth_state(page) -> str:
    """'signed_in', 'signed_out' or 'unknown' for the page as rendered right now."""
    try:
        state = page.evaluate(AUTH_STATE)
    except Exception:
        return "unknown"
    if state.get("signed_in"):
        return "signed_in"
    return "signed_out" if state.get("signed_out") else "unknown"


def wait_for_auth(page, *, timeout: float = 14.0, settle: float = 5.0) -> str:
    """Decide the sign-in state, tolerating the portal's session-restore flicker.

    While a saved session is being restored the page briefly shows "Sign in";
    so "signed out" only counts once it has been stable for ``settle`` seconds.
    """
    start = time.monotonic()
    signed_out_since = None
    while True:
        state = auth_state(page)
        now = time.monotonic()
        if state == "signed_in":
            return state
        if state == "signed_out":
            signed_out_since = signed_out_since or now
            if now - signed_out_since >= settle:
                return state
        else:
            signed_out_since = None
        if now - start >= timeout:
            return state
        page.wait_for_timeout(400)


def dismiss_overlays(page, tenant: Tenant) -> None:
    """Close the employer's welcome / cookie banners; they are not part of the form."""
    for name in tenant.overlays:
        try:
            button = page.get_by_role("button", name=name, exact=True)
            if button.count() and button.first.is_visible():
                button.first.click(timeout=2000)
                page.wait_for_timeout(200)
        except Exception:
            continue


def check_signed_in(root, tenant: Tenant, *, headless: bool = True) -> str:
    """Open the employer's careers page with the saved session and report its state."""
    with open_browser(root, headless=headless) as page:
        page.goto(tenant.careers_url, wait_until="domcontentloaded")
        dismiss_overlays(page, tenant)
        return wait_for_auth(page)


def sign_in(root, tenant: Tenant, *, timeout: float = 900.0, stop=None, on_status=None, on_signed_in=None) -> bool:
    """Open a visible window for the user to sign in; closes itself once signed in.

    Returns True when the employer account is signed in. The window also closes
    when the user closes it or the time limit passes. ``on_signed_in(page)`` runs
    just before the window closes, while the session is live.
    """
    say = on_status or (lambda message: None)
    with open_browser(root, headless=False, wait_seconds=30.0) as page:
        say(f"Sign in to {tenant.employer} in the Chrome window that just opened.")
        signed_in = wait_for_sign_in(page, tenant, timeout=timeout, stop=stop)
        if signed_in is None:
            return False
        say(f"Signed in to {tenant.employer}.")
        if on_signed_in is not None:
            try:
                on_signed_in(signed_in)
            except Exception:
                pass
        return True


def wait_for_sign_in(page, tenant: Tenant, *, timeout: float, stop=None):
    """Show the employer's sign-in page in this (visible) window and wait for the user.

    Returns the signed-in page, or None when the window was closed, ``stop``
    fired (an Event, or a function returning True) or the time limit passed.
    The user does the signing in; Rin only watches for the account to appear.
    """
    stopped = (lambda: False) if stop is None else stop if callable(stop) else stop.is_set
    try:
        page.goto(tenant.login_url, wait_until="domcontentloaded")
    except Exception:
        try:
            page.goto(tenant.careers_url, wait_until="domcontentloaded")
        except Exception:
            return None
    deadline = time.monotonic() + timeout
    confirmed = 0
    while time.monotonic() < deadline:
        if stopped():
            return None
        try:
            pages = [item for item in page.context.pages if not item.is_closed()]
        except Exception:
            return None
        if not pages:
            return None
        on_site = [item for item in pages if tenant.host in item.url]
        signed_in = next((item for item in on_site if auth_state(item) == "signed_in"), None)
        if signed_in is not None:
            confirmed += 1
            if confirmed >= 3:       # stable for a moment: cookies are written
                return signed_in
        else:
            confirmed = 0
        try:
            pages[0].wait_for_timeout(700)
        except Exception:
            return None
    return None
