"""Rin's YouTube channel: sign in once, upload, read the numbers and the comments.

Sign-in is Google's desktop flow: a browser tab opens, you choose the channel Rin
should post to, and Google sends a one-time code back to this computer. The token
that results is kept in ``.rin/studio/youtube.json`` and lets Rin act for that one
channel only. Uploads are resumable, and the upload session is saved before any byte
is sent, so an interrupted upload is continued rather than posted twice.

Scopes asked for:
    youtube.force-ssl       upload videos and read their comments
    yt-analytics.readonly   how much of each video people watched
"""
from __future__ import annotations

import base64
import hashlib
from html import escape
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import secrets as random_tokens
import time
from urllib.parse import parse_qs, urlencode, urlparse

from studio.store import studio_dir

AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
TOKEN_URL = "https://oauth2.googleapis.com/token"
API = "https://www.googleapis.com/youtube/v3"
UPLOAD_URL = "https://www.googleapis.com/upload/youtube/v3/videos"
ANALYTICS_URL = "https://youtubeanalytics.googleapis.com/v2/reports"
SCOPES = ("https://www.googleapis.com/auth/youtube.force-ssl", "https://www.googleapis.com/auth/yt-analytics.readonly")
CATEGORY_ENTERTAINMENT = "24"


class NotConnected(RuntimeError):
    """Rin has no usable sign-in for the channel; the user has to connect (again)."""


class YouTubeError(RuntimeError):
    """YouTube refused or failed a request; the message is safe to show."""


class UploadLost(YouTubeError):
    """A saved upload session no longer exists on YouTube's side."""


def token_path(root) -> Path:
    return studio_dir(root) / "youtube.json"


def saved(root) -> dict:
    try:
        data = json.loads(token_path(root).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) and data.get("refresh_token") and not data.get("expired") else {}


def _expire(root) -> None:
    """Google no longer accepts the saved sign-in: stop using it until the user connects again."""
    try:
        data = json.loads(token_path(root).read_text(encoding="utf-8"))
        _store(root, {**data, "expired": True, "access_token": ""})
    except (OSError, ValueError):
        pass


def connected(root) -> dict | None:
    """The channel Rin is signed in to ({"id", "title"}), or None."""
    data = saved(root)
    return dict(data.get("channel") or {"id": "", "title": "a YouTube channel"}) if data else None


def disconnect(root) -> None:
    token_path(root).unlink(missing_ok=True)


def _store(root, data: dict) -> None:
    path = token_path(root)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
    temporary.replace(path)


def _problem(response) -> str:
    try:
        error = response.json().get("error")
    except ValueError:
        return f"HTTP {response.status_code}"
    if isinstance(error, dict):
        reasons = [item.get("reason", "") for item in error.get("errors") or [] if isinstance(item, dict)]
        return (str(error.get("message") or "")[:200] + (f" ({reasons[0]})" if reasons and reasons[0] else "")).strip() \
            or f"HTTP {response.status_code}"
    return str(error or f"HTTP {response.status_code}")[:200]


# ---- signing in ---------------------------------------------------------------------------

def connect(root, client_id: str, client_secret: str, *, open_browser=None, http=None, wait_seconds: float = 300.0) -> dict:
    """Run the browser sign-in and save the result. Returns the channel that was chosen.

    The browser tab is answered only after Google's code has been exchanged and the
    channel looked up, so what it says ("connected to ..." or why not) is the real outcome.
    Nothing is kept on disk unless a channel was found.
    """
    if http is None:
        import requests as http
    if open_browser is None:
        import webbrowser
        open_browser = webbrowser.open
    verifier = random_tokens.token_urlsafe(64)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode("ascii")).digest()).rstrip(b"=").decode("ascii")
    state = random_tokens.token_urlsafe(24)
    outcome: dict = {}

    def finish(code: str) -> dict:
        response = http.post(TOKEN_URL, timeout=30, data={
            "client_id": client_id, "client_secret": client_secret, "code": code, "code_verifier": verifier,
            "grant_type": "authorization_code", "redirect_uri": redirect})
        token = response.json() if response.status_code == 200 else {}
        if not token.get("refresh_token"):
            raise NotConnected(f"Google did not grant access ({_problem(response)}).")
        _store(root, {"refresh_token": token["refresh_token"], "access_token": token.get("access_token", ""),
                      "expires_at": time.time() + float(token.get("expires_in") or 0) - 60, "channel": {}})
        try:
            channel = YouTube(root, client_id, client_secret, http=http).channel()
        except Exception:
            disconnect(root)                 # a sign-in without a usable channel is not kept
            raise
        _store(root, {**saved(root), "channel": channel})
        return channel

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802 - http.server's name
            query = parse_qs(urlparse(self.path).query)
            if query.get("state", [""])[0] != state or outcome:
                self.send_response(404)          # the browser asking for an icon, or a stray request
                self.end_headers()
                return
            code = query.get("code", [""])[0]
            try:
                if not code:
                    raise NotConnected("Sign-in was cancelled.")
                outcome["channel"] = finish(code)
                page = (f"<h2>Rin is connected to {escape(outcome['channel'].get('title') or 'the channel')}.</h2>"
                        "<p>You can close this tab and go back to the Studio page.</p>")
            except (NotConnected, YouTubeError) as problem:
                outcome["error"] = problem
                page = f"<h2>Rin was not connected.</h2><p>{escape(str(problem))}</p>"
            except Exception as problem:  # noqa: BLE001 - offline, or an answer Google has never given before
                outcome["error"] = YouTubeError(f"The sign-in could not be completed ({type(problem).__name__}). Try again.")
                page = f"<h2>Rin was not connected.</h2><p>{escape(str(outcome['error']))}</p>"
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(f"<html><body style='font-family:Segoe UI;margin:3em;max-width:40em'>{page}</body></html>"
                             .encode("utf-8"))

        def log_message(self, *_args):
            return

    server = HTTPServer(("127.0.0.1", 0), Handler)
    redirect = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        open_browser(AUTH_URL + "?" + urlencode({
            "client_id": client_id, "redirect_uri": redirect, "response_type": "code", "scope": " ".join(SCOPES),
            "access_type": "offline", "prompt": "consent", "state": state,
            "code_challenge": challenge, "code_challenge_method": "S256"}))
        deadline = time.monotonic() + wait_seconds
        while not outcome and time.monotonic() < deadline:
            server.timeout = 1.0
            server.handle_request()
    finally:
        server.server_close()
    if "error" in outcome:
        raise outcome["error"]
    if "channel" not in outcome:
        raise NotConnected("Sign-in was not finished in time.")
    return outcome["channel"]


# ---- the channel --------------------------------------------------------------------------

class YouTube:
    def __init__(self, root, client_id: str, client_secret: str, *, http=None, clock=time.time, sleep=time.sleep):
        if http is None:
            import requests as http
        self.root, self.client_id, self.client_secret = root, client_id, client_secret
        self.http, self.clock, self.sleep = http, clock, sleep

    def _access(self) -> str:
        data = saved(self.root)
        if not data:
            raise NotConnected("Rin is not connected to a YouTube channel.")
        if data.get("access_token") and self.clock() < float(data.get("expires_at") or 0):
            return data["access_token"]
        response = self.http.post(TOKEN_URL, timeout=30, data={
            "client_id": self.client_id, "client_secret": self.client_secret,
            "refresh_token": data["refresh_token"], "grant_type": "refresh_token"})
        if response.status_code in (400, 401):
            # Revoked, or expired: a Google project left in "Testing" issues tokens that last 7 days.
            _expire(self.root)
            raise NotConnected("YouTube sign-in has expired. Press Connect YouTube to sign in again.")
        if response.status_code != 200:
            raise YouTubeError(f"Google could not refresh the sign-in ({_problem(response)}).")
        token = response.json()
        data.update(access_token=token["access_token"], expires_at=self.clock() + float(token.get("expires_in") or 0) - 60)
        _store(self.root, data)
        return data["access_token"]

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self._access()}"}

    def _get(self, url: str, params: dict) -> dict:
        response = self.http.get(url, params=params, headers=self._headers(), timeout=30)
        if response.status_code == 401:
            _expire(self.root)
            raise NotConnected("YouTube sign-in has expired. Press Connect YouTube to sign in again.")
        if response.status_code != 200:
            raise YouTubeError(f"YouTube said: {_problem(response)}")
        return response.json()

    def channel(self) -> dict:
        items = self._get(f"{API}/channels", {"part": "snippet,contentDetails", "mine": "true"}).get("items") or []
        if not items:
            raise YouTubeError(
                "Google signed you in, but the account you chose has no YouTube channel. If Rin's channel does not exist "
                "yet, open youtube.com signed in as Rin, click the profile picture and choose Create a channel. If it "
                "does exist, press Connect YouTube again and pick the channel itself when Google asks which account "
                "to use.")
        uploads = ((items[0].get("contentDetails") or {}).get("relatedPlaylists") or {}).get("uploads", "")
        return {"id": items[0]["id"], "title": (items[0].get("snippet") or {}).get("title", ""), "uploads": uploads}

    # ---- uploading ----------------------------------------------------------------------

    def start_upload(self, path: Path, *, title: str, description: str, tags: list[str], privacy: str) -> str:
        """Open a resumable upload and return its session address. Nothing is public yet."""
        body = {"snippet": {"title": title[:100], "description": description[:4900], "tags": tags[:15],
                            "categoryId": CATEGORY_ENTERTAINMENT},
                "status": {"privacyStatus": privacy, "selfDeclaredMadeForKids": False, "containsSyntheticMedia": True}}
        response = self.http.post(
            UPLOAD_URL, params={"uploadType": "resumable", "part": "snippet,status"}, data=json.dumps(body).encode("utf-8"),
            headers={**self._headers(), "Content-Type": "application/json; charset=UTF-8",
                     "X-Upload-Content-Length": str(Path(path).stat().st_size), "X-Upload-Content-Type": "video/mp4"},
            timeout=60)
        session = response.headers.get("Location", "") if response.status_code == 200 else ""
        if not session:
            raise YouTubeError(f"YouTube would not accept the upload: {_problem(response)}")
        return session

    def finish_upload(self, session: str, path: Path, *, resumed: bool = False) -> str:
        """Send the file to an open session (continuing where it stopped) and return the video id."""
        size, sent, ask_first = Path(path).stat().st_size, 0, resumed
        for attempt in range(5):
            if ask_first:
                state = self.http.put(session, headers={"Content-Length": "0", "Content-Range": f"bytes */{size}"}, timeout=60)
                if state.status_code in (200, 201):
                    return state.json()["id"]
                if state.status_code == 404:
                    raise UploadLost("YouTube no longer has this upload session.")
                if state.status_code != 308:
                    if state.status_code >= 500 and attempt < 4:
                        self.sleep(2 ** attempt)
                        continue
                    raise YouTubeError(f"YouTube would not continue the upload: {_problem(state)}")
                done = state.headers.get("Range", "")
                sent = int(done.rsplit("-", 1)[1]) + 1 if "-" in done else 0
            headers = {"Content-Type": "video/mp4", "Content-Length": str(size - sent)}
            if sent:
                headers["Content-Range"] = f"bytes {sent}-{size - 1}/{size}"
            try:
                with Path(path).open("rb") as stream:
                    stream.seek(sent)
                    response = self.http.put(session, data=stream, headers=headers, timeout=1800)
            except OSError:
                raise
            except Exception:  # noqa: BLE001 - a dropped connection: ask how far it got, then continue
                ask_first = True
                self.sleep(2 ** attempt)
                continue
            if response.status_code in (200, 201):
                return response.json()["id"]
            if response.status_code == 404:
                raise UploadLost("YouTube no longer has this upload session.")
            if response.status_code in (500, 502, 503, 504):
                ask_first = True
                self.sleep(2 ** attempt)
                continue
            raise YouTubeError(f"YouTube rejected the upload: {_problem(response)}")
        raise YouTubeError("The upload kept failing. Rin will try again from where it stopped.")

    def find_upload(self, title: str, *, limit: int = 15) -> str:
        """The id of a recent upload on the channel with exactly this title, or ''."""
        uploads = (saved(self.root).get("channel") or {}).get("uploads") or self.channel().get("uploads")
        if not uploads:
            return ""
        items = self._get(f"{API}/playlistItems", {"part": "snippet", "playlistId": uploads, "maxResults": limit}).get("items") or []
        for item in items:
            snippet = item.get("snippet") or {}
            if snippet.get("title") == title[:100]:
                return (snippet.get("resourceId") or {}).get("videoId", "")
        return ""

    # ---- numbers ------------------------------------------------------------------------

    def numbers(self, video_id: str) -> dict | None:
        """Views, likes and comments now, and how YouTube's own processing went. None when the video is gone."""
        items = self._get(f"{API}/videos", {"part": "statistics,status", "id": video_id}).get("items") or []
        if not items:
            return None
        counts, status = items[0].get("statistics") or {}, items[0].get("status") or {}
        return {"views": int(counts.get("viewCount") or 0), "likes": int(counts.get("likeCount") or 0),
                "comments": int(counts.get("commentCount") or 0), "upload": status.get("uploadStatus", ""),
                "privacy": status.get("privacyStatus", ""),
                "reason": status.get("rejectionReason") or status.get("failureReason") or ""}

    def watched(self, video_id: str, since: float) -> dict:
        """Average share and seconds watched since the day it was posted; {} until YouTube has them."""
        day = lambda moment: time.strftime("%Y-%m-%d", time.gmtime(moment))  # noqa: E731
        report = self._get(ANALYTICS_URL, {
            "ids": "channel==MINE", "startDate": day(since - 86400), "endDate": day(self.clock() + 86400),
            "metrics": "views,averageViewPercentage,averageViewDuration", "filters": f"video=={video_id}"})
        rows = report.get("rows") or []
        if not rows or not rows[0] or not float(rows[0][0] or 0):
            return {}
        return {"watched_pct": float(rows[0][1]), "watched_seconds": float(rows[0][2])}

    def comments(self, video_id: str, *, limit: int = 20) -> list[str]:
        """The most relevant top-level comments as plain text."""
        threads = self._get(f"{API}/commentThreads", {
            "part": "snippet", "videoId": video_id, "order": "relevance", "maxResults": limit, "textFormat": "plainText"})
        texts = []
        for thread in threads.get("items") or []:
            snippet = (((thread.get("snippet") or {}).get("topLevelComment") or {}).get("snippet") or {})
            if snippet.get("textDisplay"):
                texts.append(str(snippet["textDisplay"]))
        return texts
