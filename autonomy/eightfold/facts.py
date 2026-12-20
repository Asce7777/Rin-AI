"""What Rin is allowed to say on an application: your saved facts and nothing else.

Sources, all local and private under ``.rin``:
  job-profile.json            the imported resume (path + hash)
  application-settings.json   answers you provided (work authorization, clearance, ...)
                              and your contact details
  apply/answers.json          answers you gave when a form asked something new
  apply/authorization.json    your legal name for signing, and the employer
                              certification text you have accepted
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import time

MAX_BYTES = 2 * 1024 * 1024


def norm(value) -> str:
    """Case- and spacing-insensitive form of a label, option or paragraph."""
    text = re.sub(r"\s+", " ", str(value or "")).strip().casefold()
    return text.rstrip(" *:").strip()


def apply_dir(root) -> Path:
    directory = Path(root).resolve() / ".rin" / "apply"
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _read_json(path: Path):
    try:
        with path.open("rb") as stream:
            raw = stream.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            return None
        value = json.loads(raw)
        return value if isinstance(value, dict) else None
    except (OSError, ValueError):
        return None


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=path.stem + "-", suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


@dataclass
class Facts:
    contact: dict = field(default_factory=dict)
    answers: dict = field(default_factory=dict)        # user-provided settings answers
    saved: dict = field(default_factory=dict)          # question key -> {"label", "answer"}
    legal_name: str | None = None
    accepted_terms: dict = field(default_factory=dict)  # tenant key -> [accepted paragraphs]
    resume_path: Path | None = None
    resume_sha256: str | None = None

    def answer(self, key: str):
        return self.answers.get(key)

    @property
    def us_citizen(self):
        values = self.answers.get("citizenships")
        if not isinstance(values, list):
            return None
        return any(norm(value) in {"us", "usa", "u.s.", "united states", "united states of america"} for value in values)

    def problems(self) -> list[str]:
        """Plain-language reasons Rin cannot apply at all yet."""
        issues = []
        if self.resume_path is None:
            issues.append("Import your resume PDF first (python -m autonomy import-resume).")
        elif not self.resume_path.is_file():
            issues.append(f"The imported resume file is missing: {self.resume_path}")
        if not self.contact.get("first_name") or not self.contact.get("last_name") or not self.contact.get("email"):
            issues.append("Your saved contact details (name, email) are incomplete.")
        return issues


def load_facts(root) -> Facts:
    root = Path(root).resolve()
    facts = Facts()
    profile = _read_json(root / ".rin" / "job-profile.json") or {}
    source = profile.get("source")
    if isinstance(source, str) and source:
        facts.resume_path = Path(source)
        facts.resume_sha256 = profile.get("sha256") if isinstance(profile.get("sha256"), str) else None
    settings = _read_json(root / ".rin" / "application-settings.json") or {}
    provenance = settings.get("answer_provenance") if isinstance(settings.get("answer_provenance"), dict) else {}
    answers = settings.get("answers") if isinstance(settings.get("answers"), dict) else {}
    # Only answers the user explicitly provided count as facts.
    facts.answers = {key: value for key, value in answers.items()
                     if value is not None and provenance.get(key) == "user_provided"}
    preferences = settings.get("preferences") if isinstance(settings.get("preferences"), dict) else {}
    contact = preferences.get("application_contact")
    if isinstance(contact, dict):
        facts.contact = {key: value for key, value in contact.items() if isinstance(value, str) and value.strip()}
    saved = _read_json(apply_dir(root) / "answers.json") or {}
    if isinstance(saved.get("answers"), dict):
        facts.saved = {key: value for key, value in saved["answers"].items()
                       if isinstance(value, dict) and isinstance(value.get("answer"), (str, bool))}
    authorization = load_authorization(root)
    facts.legal_name = authorization.get("legal_name")
    facts.accepted_terms = authorization.get("terms", {})
    return facts


# ---- answers you gave to new questions -------------------------------------------------

def question_key(label: str, *, us_job: bool = True) -> str:
    """Stable key for a saved answer. Country-specific questions are kept per scope."""
    key = norm(label)
    if not us_job and re.search(r"\b(authori[sz]ed to work|sponsorship|visa|country of the job)\b", key):
        key += " @non-us"
    return key[:600]


def save_answer(root, label: str, answer, *, us_job: bool = True) -> None:
    if not isinstance(answer, (str, bool)) or (isinstance(answer, str) and not answer.strip()):
        raise ValueError("Give an answer")
    if isinstance(answer, str) and len(answer) > 2000:
        raise ValueError("That answer is too long")
    path = apply_dir(root) / "answers.json"
    payload = _read_json(path) or {"version": 1, "answers": {}}
    payload.setdefault("answers", {})[question_key(label, us_job=us_job)] = {
        "label": " ".join(str(label).split())[:600],
        "answer": answer.strip() if isinstance(answer, str) else answer, "saved_at": time.time()}
    _write_json(path, payload)


def forget_answer(root, key: str) -> None:
    path = apply_dir(root) / "answers.json"
    payload = _read_json(path) or {"version": 1, "answers": {}}
    if payload.get("answers", {}).pop(key, None) is not None:
        _write_json(path, payload)


# ---- signing authorization -------------------------------------------------------------

def _authorization_path(root) -> Path:
    return apply_dir(root) / "authorization.json"


def _migrate_standing_grant(root) -> dict | None:
    """Carry over a certification the user already granted in the previous system.

    That grant named the legal name to sign with and the exact Lockheed Martin
    certification text. Re-asking for what was already explicitly granted would
    only add friction, so it becomes the starting authorization.
    """
    base = Path(root).resolve() / ".rin" / "standing-consent"
    try:
        candidates = sorted(base.glob("*/grant.json"), key=lambda item: item.stat().st_mtime, reverse=True)
    except OSError:
        return None
    for candidate in candidates:
        value = (_read_json(candidate) or {}).get("value")
        if not isinstance(value, dict) or value.get("state") != "granted":
            continue
        name = value.get("legal_name")
        template = value.get("template") if isinstance(value.get("template"), dict) else {}
        texts = [text for key in ("agreements", "instructions") for text in (template.get(key) or [])
                 if isinstance(text, str) and text.strip()]
        if isinstance(name, str) and name.strip() and texts:
            return {"version": 1, "legal_name": name.strip(), "granted_at": value.get("granted_at") or time.time(),
                    "terms": {"lockheed": texts}, "source": "carried over from your earlier Lockheed Martin certification"}
    return None


def load_authorization(root) -> dict:
    path = _authorization_path(root)
    data = _read_json(path)
    if data is None:
        data = _migrate_standing_grant(root)
        if data is not None:
            _write_json(path, data)
    if not isinstance(data, dict):
        return {"legal_name": None, "terms": {}}
    name = data.get("legal_name")
    terms = data.get("terms") if isinstance(data.get("terms"), dict) else {}
    return {"legal_name": name.strip() if isinstance(name, str) and name.strip() else None,
            "terms": {key: [text for text in value if isinstance(text, str)]
                      for key, value in terms.items() if isinstance(value, list)},
            "granted_at": data.get("granted_at"), "source": data.get("source")}


def set_legal_name(root, legal_name: str) -> None:
    name = " ".join(str(legal_name or "").split())
    if not 2 <= len(name) <= 200:
        raise ValueError("Type your full legal name")
    path = _authorization_path(root)
    data = _read_json(path) or {"version": 1, "terms": {}}
    data.update({"legal_name": name, "granted_at": time.time()})
    data.pop("source", None)
    _write_json(path, data)


def accept_terms(root, tenant_key: str, paragraphs: list[str]) -> None:
    """Record employer certification text the user has read and accepted."""
    texts = [" ".join(text.split()) for text in paragraphs if isinstance(text, str) and text.strip()]
    if not texts:
        raise ValueError("There is no certification text to accept")
    path = _authorization_path(root)
    data = _read_json(path) or {"version": 1, "terms": {}}
    current = data.setdefault("terms", {}).setdefault(tenant_key, [])
    known = {norm(text) for text in current}
    current.extend(text for text in texts if norm(text) not in known)
    data["terms_accepted_at"] = time.time()
    _write_json(path, data)


def revoke_authorization(root) -> None:
    _authorization_path(root).unlink(missing_ok=True)
    # A revoked authorization must not silently come back from the old grant.
    _write_json(_authorization_path(root), {"version": 1, "legal_name": None, "terms": {}, "revoked_at": time.time()})


_CERTIFYING = re.compile(
    r"\bi (hereby )?(certify|acknowledge|agree|attest|authori[sz]e|consent|understand|declare|affirm)\b"
    r"|\bby (signing|typing|submitting|clicking|checking)\b|\bfalsif|\bmisrepresent|\bunder penalty\b", re.I)


_BINDING = re.compile(
    r"export control|u\.s\. persons?\b|non-?disclosure|confidential(ity)? (agreement|information)|terms (and|&) conditions"
    r"|privacy (policy|notice|statement)|background (check|investigation)|at-will|arbitration|drug (test|screen)", re.I)


def _letters(text: str) -> str:
    """Letters and digits only, so wording matches however the page splits its lines."""
    return re.sub(r"[^0-9a-z]+", "", norm(text))


def certification_text(paragraphs: list[str]) -> list[str]:
    """The paragraphs a signature actually commits to.

    A form is full of field hints and definitions ("select your branch below",
    what counts as a protected veteran). What the user must have read before Rin
    signs is the text that certifies, acknowledges or binds them, and the legal
    passages a signature refers to (export control, confidentiality, arbitration).
    """
    return [text for text in paragraphs
            if re.search(r"[.,;:]\s", text + " ")           # a sentence, not a run of headings
            and (_CERTIFYING.search(text) or (len(text) >= 160 and _BINDING.search(text)))]


def unaccepted_terms(facts: Facts, tenant_key: str, paragraphs: list[str]) -> list[str]:
    """Certification paragraphs on the live form that the user has not accepted yet."""
    corpus = "".join(_letters(text) for text in facts.accepted_terms.get(tenant_key, []))
    return [text for text in certification_text(paragraphs) if _letters(text) and _letters(text) not in corpus]


def terms_digest(paragraphs: list[str]) -> str:
    return hashlib.sha256("\n".join(norm(text) for text in paragraphs).encode("utf-8")).hexdigest()
