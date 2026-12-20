"""The cloud video service (fal.ai queue API): send a shot, wait, download the clip.

A request is submitted once and its ticket is saved, so a clip that was paid for is
picked up again after a restart instead of being bought twice. The status and result
addresses come from the service's own reply; they are never built here.
"""
from __future__ import annotations

import base64
from pathlib import Path
import time

from studio.settings import MODELS

SUBMIT_URL = "https://queue.fal.run/"
ACCOUNT_URL = "https://api.fal.ai/v1/account/billing"
PRICING_URL = "https://api.fal.ai/v1/models/pricing"
NEGATIVE = "text, captions, subtitles, watermark, logo, distorted faces, extra limbs"


class VideoError(RuntimeError):
    """The service refused or failed a clip; the message is safe to show."""


def payload(model: str, prompt: str, settings: dict, *, image_url: str = "") -> dict:
    """The request body for one vertical clip, in the shape the chosen model documents.

    With ``image_url`` the body is for the model's image-to-video endpoint: the clip starts on that picture.
    """
    known = MODELS.get(model)
    seconds = int(settings["shot_seconds"])
    if not known:
        body = {"prompt": prompt, "aspect_ratio": "9:16", "duration": seconds, "resolution": settings["resolution"]}
    else:
        body = {"prompt": prompt, "aspect_ratio": "9:16", "resolution": settings["resolution"],
                "duration": seconds if known["duration"] == "int" else known["duration"].format(seconds=seconds)}
        if known.get("audio_field"):
            body[known["audio_field"]] = True
        if known.get("negative_prompt"):
            body["negative_prompt"] = NEGATIVE
    if image_url:
        body["image_url"] = image_url
    return body


def picture_body(prompt: str, references: list[str] | None = None) -> dict:
    """The request body for one vertical picture; with ``references`` it is drawn from those pictures."""
    body = {"prompt": prompt, "aspect_ratio": "9:16", "num_images": 1}
    if references:
        body["image_urls"] = list(references)
    return body


def as_data_uri(path: Path) -> str:
    """A saved picture in the form the service accepts in place of an address."""
    kind = {".jpg": "jpeg", ".jpeg": "jpeg", ".webp": "webp"}.get(Path(path).suffix.lower(), "png")
    return f"data:image/{kind};base64," + base64.b64encode(Path(path).read_bytes()).decode("ascii")


def _reason(response) -> str:
    """The service's own explanation, shortened; never the request or the key."""
    try:
        body = response.json()
    except ValueError:
        return f"HTTP {response.status_code}"
    detail = body.get("detail") if isinstance(body, dict) else None
    if isinstance(detail, list) and detail:
        first = detail[0] if isinstance(detail[0], dict) else {}
        detail = first.get("msg") or first.get("type")
    message = detail or (body.get("error") if isinstance(body, dict) else None) or f"HTTP {response.status_code}"
    return str(message)[:240]


class FalClient:
    def __init__(self, key: str, *, http=None, timeout: float = 60.0):
        if http is None:
            import requests
            http = requests.Session()
        self.http, self.timeout = http, timeout
        self._headers = {"Authorization": f"Key {key}"}

    def balance(self) -> float | None:
        """Dollars of credit left on the fal.ai account, or None when it cannot be read.

        Reading it needs a key that is allowed to see the balance; a key that only runs models is
        refused (403), and that is not an error for anything else Rin does.
        """
        try:
            response = self.http.get(ACCOUNT_URL, params={"expand": "credits"}, headers=self._headers, timeout=20)
            if response.status_code != 200:
                return None
            return float(response.json()["credits"]["current_balance"])
        except Exception:  # noqa: BLE001 - offline, or an answer in a shape fal has not documented
            return None

    def price(self, model: str) -> tuple[float, str] | None:
        """fal.ai's own base price for a model as (dollars, unit), e.g. (0.05, "seconds"); None when unknown."""
        try:
            response = self.http.get(PRICING_URL, params={"endpoint_id": model}, headers=self._headers, timeout=20)
            if response.status_code != 200:
                return None
            for row in response.json().get("prices") or []:
                if row.get("endpoint_id") == model and row.get("currency", "USD") == "USD":
                    return float(row["unit_price"]), str(row.get("unit") or "")
        except Exception:  # noqa: BLE001
            pass
        return None

    def submit(self, model: str, body: dict) -> dict:
        """Queue one clip. Returns the ticket to save: request_id, status_url, response_url."""
        response = self.http.post(SUBMIT_URL + model.strip("/"), json=body, headers=self._headers, timeout=self.timeout)
        if response.status_code in (401, 403):
            raise VideoError("fal.ai did not accept the key in .env (FAL_KEY), or the account has no credit.")
        if response.status_code >= 400:
            raise VideoError(f"fal.ai refused the clip: {_reason(response)}")
        ticket = response.json()
        if not (ticket.get("status_url") and ticket.get("response_url")):
            raise VideoError("fal.ai accepted the clip but did not say where to collect it.")
        return {key: ticket.get(key, "") for key in ("request_id", "status_url", "response_url")}

    def picture(self, model: str, body: dict, *, wait_seconds: float = 180.0, sleep=time.sleep,
                clock=time.monotonic) -> str:
        """Draw one picture and return its address. Pictures take seconds, so this waits for it."""
        ticket = self.submit(model, body)
        deadline = clock() + wait_seconds
        while True:
            url = self.collect(ticket, kind="images")
            if url:
                return url
            if clock() >= deadline:
                raise VideoError("fal.ai took too long to draw a picture.")
            sleep(2.0)

    def reachable(self, url: str) -> bool:
        """True while a picture drawn earlier can still be fetched from the service's storage."""
        try:
            with self.http.get(url, stream=True, timeout=20) as response:
                return response.status_code == 200
        except Exception:  # noqa: BLE001
            return False

    def collect(self, ticket: dict, *, kind: str = "video") -> str | None:
        """The clip's (or picture's) download address once it is ready; None while it is still being made."""
        status = self.http.get(ticket["status_url"], headers=self._headers, timeout=self.timeout)
        if status.status_code == 202:
            return None
        if status.status_code >= 400:
            raise VideoError(f"fal.ai lost track of the clip: {_reason(status)}")
        state = status.json()
        if state.get("status") != "COMPLETED":
            return None
        if state.get("error"):
            raise VideoError(f"fal.ai could not make the clip: {str(state['error'])[:240]}")
        result = self.http.get(ticket["response_url"], headers=self._headers, timeout=self.timeout)
        if result.status_code >= 400:
            raise VideoError(f"fal.ai could not make the clip: {_reason(result)}")
        made = result.json().get(kind)
        if isinstance(made, list):
            made = made[0] if made else {}
        url = ((made or {}).get("url") or "").strip()
        if not url.startswith("https://"):
            raise VideoError("fal.ai finished but returned nothing to download.")
        return url

    def download(self, url: str, target: Path) -> None:
        """Save the clip. The address is the service's CDN, so the key is not sent with it."""
        target = Path(target)
        partial = target.with_suffix(target.suffix + ".part")
        with self.http.get(url, stream=True, timeout=self.timeout) as response:
            if response.status_code >= 400:
                raise VideoError(f"The finished clip could not be downloaded (HTTP {response.status_code}).")
            with partial.open("wb") as stream:
                for chunk in response.iter_content(1 << 16):
                    stream.write(chunk)
        if partial.stat().st_size < 1024:
            partial.unlink(missing_ok=True)
            raise VideoError("The finished clip downloaded empty.")
        partial.replace(target)
