"""Operator-imported resume evidence, readable only by explicitly selected owners."""
from __future__ import annotations

import hashlib
from contextlib import contextmanager
from io import BytesIO
import json
import os
from pathlib import Path
import re
import tempfile
import threading
import time
import unicodedata
from datetime import datetime, timezone


MAX_PDF_BYTES = 10 * 1024 * 1024
MAX_PAGES = 10
MAX_TEXT_CHARS = 60000
MAX_PROFILE_BYTES = 1024 * 1024
APPLICATION_HISTORY_BOOLEAN_KEYS = (
    "age_16_or_older", "prior_lockheed_work", "prior_us_government_legislative",
    "prior_us_government_executive_judicial", "prior_us_military_service",
    "clearance_held_past_two_years", "security_prescreen_willing",
)
APPLICATION_QUALIFICATION_BOOLEAN_KEYS = (
    "attention_to_detail", "proficient_microsoft_word", "proficient_microsoft_powerpoint",
    "proficient_microsoft_excel",
)
# Employer-specific answers added after the first (Lockheed-only) key set. They
# are kept out of UNKNOWN_QUESTIONS so job-profile.json keeps its exact shape.
APPLICATION_EMPLOYER_BOOLEAN_KEYS = ("prior_northrop_work",)
APPLICATION_SOURCE_KEYS = ("lm_discovery_source", "discovery_source")
UNKNOWN_QUESTIONS = (
    "citizenship", "work_authorization", "requires_sponsorship", "security_clearance",
    "available_start_date", "salary_expectations",
) + APPLICATION_HISTORY_BOOLEAN_KEYS + ("voluntary_disclosures",)
APPLICATION_ANSWER_KEYS = (
    "citizenships", "current_clearance", "clearance_eligibility", "work_authorization",
    "sponsorship_required", "salary_preference", "available_start_date", "lm_discovery_source",
) + APPLICATION_HISTORY_BOOLEAN_KEYS + APPLICATION_QUALIFICATION_BOOLEAN_KEYS + ("voluntary_disclosures",) + (
    APPLICATION_EMPLOYER_BOOLEAN_KEYS + ("discovery_source",))
_BOOLEAN_ANSWER_KEYS = frozenset(("sponsorship_required",) + APPLICATION_HISTORY_BOOLEAN_KEYS
                                 + APPLICATION_QUALIFICATION_BOOLEAN_KEYS + APPLICATION_EMPLOYER_BOOLEAN_KEYS)
PROFILE_SECTIONS = ("all", "resume", "preferences", "eligibility")
_MUTATION_LOCKS = {}
_MUTATION_LOCKS_GUARD = threading.Lock()
_MUTATION_LOCAL = threading.local()


def _paths(root):
    root = Path(root).resolve()
    directory = root / ".rin"
    target = directory / "job-profile.json"
    if directory.resolve() != directory or target.resolve() != target:
        raise ValueError("Job profile storage cannot be redirected outside its exact .rin location")
    return directory, target


def _settings_path(root):
    directory, _ = _paths(root)
    target = directory / "application-settings.json"
    if target.resolve() != target:
        raise ValueError("Application settings storage cannot be redirected")
    return directory, target


@contextmanager
def application_profile_mutation(root):
    """Serialize profile/settings writers across threads and local processes.

    Reentrant only on the same thread/root, so a caller can hold this across
    revision validation and the existing update API.
    """
    directory, _ = _paths(root)
    key = str(directory)
    with _MUTATION_LOCKS_GUARD:
        mutex = _MUTATION_LOCKS.setdefault(key, threading.RLock())
    if not mutex.acquire(timeout=2):
        raise RuntimeError("Application profile is busy; try the change again")
    depths = getattr(_MUTATION_LOCAL, "depths", None)
    if depths is None:
        depths = _MUTATION_LOCAL.depths = {}
    try:
        if depths.get(key, 0):
            depths[key] += 1
            try:
                yield
            finally:
                depths[key] -= 1
            return
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "application-profile.lock"
        _paths(root)
        if path.resolve() != path:
            raise ValueError("Application profile lock cannot be redirected")
        with path.open("a+b") as stream:
            acquired, deadline = False, time.monotonic() + 2
            while not acquired:
                stream.seek(0)
                try:
                    if os.name == "nt":
                        import msvcrt
                        msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                    else:
                        import fcntl
                        fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    acquired = True
                except OSError:
                    if time.monotonic() >= deadline:
                        raise RuntimeError("Application profile is busy; try the change again") from None
                    time.sleep(.01)
            try:
                if not stream.read(1):
                    stream.write(b"0")
                    stream.flush()
                depths[key] = 1
                yield
            finally:
                depths.pop(key, None)
                stream.seek(0)
                if os.name == "nt":
                    msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
    finally:
        mutex.release()


def _read_profile(root):
    _, target = _paths(root)
    if not target.is_file():
        raise ValueError("No resume profile has been imported on this computer")
    with target.open("rb") as stream:
        encoded = stream.read(MAX_PROFILE_BYTES + 1)
    if len(encoded) > MAX_PROFILE_BYTES:
        raise ValueError("Job profile exceeds its storage limit")
    try:
        payload = json.loads(encoded)
        if not isinstance(payload, dict) or payload.get("version") != 1:
            raise ValueError("Invalid profile format")
        _owners(payload.get("allowed_owners"))
        if (not isinstance(payload.get("text"), str) or len(payload["text"]) > MAX_TEXT_CHARS
                or payload.get("verified_credentials") is not False
                or not isinstance(payload.get("preferences"), dict)):
            raise ValueError("Invalid profile format")
        return payload
    except (ValueError, UnicodeError) as error:
        raise ValueError("Imported job profile is invalid; import it again locally") from error


def _validated_answers(answers):
    if not isinstance(answers, dict) or answers.keys() - set(APPLICATION_ANSWER_KEYS):
        raise ValueError("Unsupported application answer field")
    result = {}
    for key, value in answers.items():
        if value is None:
            result[key] = None
        elif key == "citizenships":
            if (not isinstance(value, list) or not 1 <= len(value) <= 16
                    or any(not isinstance(item, str) or not item.strip() or len(item) > 100
                           or any(ord(char) < 32 or ord(char) == 127 for char in item) for item in value)):
                raise ValueError("citizenships must be a list of stated citizenships, or null")
            result[key] = list(dict.fromkeys(item.strip() for item in value))
        elif key in _BOOLEAN_ANSWER_KEYS:
            if type(value) is not bool:
                raise ValueError(f"{key} must be true, false or null")
            result[key] = value
        elif key == "voluntary_disclosures":
            if not isinstance(value, str) or value not in {"decline_where_offered", "complete_manually"}:
                raise ValueError("voluntary_disclosures must be decline_where_offered, complete_manually or null")
            result[key] = value
        elif key in APPLICATION_SOURCE_KEYS:
            if value != "company_website" or not isinstance(value, str):
                raise ValueError(f"{key} must be company_website or null")
            result[key] = value
        else:
            if (not isinstance(value, str) or not value.strip() or len(value) > 1000
                    or any(ord(char) < 32 or ord(char) == 127 for char in value)):
                raise ValueError("Application answers must be nonempty bounded text, or null")
            result[key] = value.strip()
    return result


def _validated_preferences(preferences):
    if not isinstance(preferences, dict) or any(not isinstance(key, str) for key in preferences):
        raise ValueError("Application preferences must be a JSON object")
    try:
        encoded = json.dumps(preferences, ensure_ascii=False, allow_nan=False)
        if len(encoded.encode("utf-8")) > 8192:
            raise ValueError("Application preferences exceed 8 KiB")
        result = json.loads(encoded)
    except (TypeError, UnicodeError, RecursionError) as error:
        raise ValueError("Application preferences must be bounded JSON data") from error
    return result


def _read_settings(root):
    _, target = _settings_path(root)
    if not target.is_file():
        return {"version": 1, "answers": {key: None for key in APPLICATION_ANSWER_KEYS},
                "answer_provenance": {}, "preferences": {}, "submission_policy": "approval_each",
                "updated_at": None}
    try:
        with target.open("rb") as stream:
            encoded = stream.read(MAX_PROFILE_BYTES + 1)
        if len(encoded) > MAX_PROFILE_BYTES:
            raise ValueError("Settings too large")
        settings = json.loads(encoded)
        # ``submission_policy`` is a retired field. Existing files carry
        # "approval_each"; it is tolerated on read and written back unchanged in
        # shape, but nothing consults it any more.
        if not isinstance(settings, dict) or settings.get("version") != 1:
            raise ValueError("Invalid settings format")
        answers = _validated_answers(settings.get("answers"))
        provenance = settings.get("answer_provenance")
        expected = {key: "user_provided" for key, value in answers.items() if value is not None}
        if provenance != expected:
            raise ValueError("Invalid answer provenance")
        return {"version": 1, "answers": {**dict.fromkeys(APPLICATION_ANSWER_KEYS), **answers},
                "answer_provenance": expected, "preferences": _validated_preferences(settings.get("preferences")),
                "submission_policy": "approval_each", "updated_at": settings.get("updated_at")}
    except (ValueError, UnicodeError) as error:
        raise ValueError("Application settings are invalid; correct them locally") from error


def _write_settings(root, payload):
    directory, target = _settings_path(root)
    encoded = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=directory, prefix="application-settings-", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        _, target = _settings_path(root)
        os.replace(temporary, target)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def update_application_settings(root, owner, answers: dict, preferences: dict | None = None):
    """Operator-only intake of explicit user answers; never exposed as a model tool.

    Answers are shared with exactly the current imported profile's readers.
    Omitted fields persist across updates and resume imports; null clears a field.
    """
    profile = _read_profile(root)
    if not isinstance(owner, str) or owner not in profile["allowed_owners"]:
        raise PermissionError("Application settings are not available for this owner")
    supplied = _validated_answers(answers)
    supplied_preferences = _validated_preferences(preferences) if preferences is not None else {}
    with application_profile_mutation(root):
        # An import can revoke a reader while this writer waits for the lock.
        if owner not in _read_profile(root)["allowed_owners"]:
            raise PermissionError("Application settings are not available for this owner")
        settings = _read_settings(root)
        settings["answers"].update(supplied)
        settings["answer_provenance"] = {
            key: "user_provided" for key, value in settings["answers"].items() if value is not None
        }
        settings["preferences"] = _validated_preferences({**settings["preferences"], **supplied_preferences})
        settings["updated_at"] = datetime.now(timezone.utc).isoformat()
        _write_settings(root, settings)
    return {"updated_fields": sorted(supplied), "updated_preferences": sorted(supplied_preferences),
            "updated_at": settings["updated_at"]}


def _owners(values):
    if not isinstance(values, list) or not 1 <= len(values) <= 100:
        raise ValueError("Choose between 1 and 100 explicit local or Discord owners")
    result = []
    for value in values:
        if (not isinstance(value, str) or len(value) > 256 or value != value.strip()
                or any(ord(character) < 32 or ord(character) == 127 for character in value)):
            raise ValueError("Invalid profile owner")
        local = value.startswith("local:") and bool(value[6:].strip()) and len(value[6:]) <= 200
        remote = bool(re.fullmatch(r"discord:[0-9]{1,20}", value))
        if not (local or remote):
            raise ValueError("Owners must use exact local:<user> or discord:<account ID> identities")
        if value not in result:
            result.append(value)
    return result


def _normalize_text(value):
    value = unicodedata.normalize("NFKC", value).replace("\r\n", "\n").replace("\r", "\n")
    lines = []
    for line in value.split("\n"):
        # Preserve line breaks and headings; normalize horizontal layout padding.
        line = re.sub(r"[^\S\n]+", " ", line).strip()
        line = "".join(character for character in line if not unicodedata.category(character).startswith("C"))
        lines.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def import_resume(root, path, owners: list[str], preferences: dict) -> dict:
    """Explicit local operator action; replaces only .rin/job-profile.json atomically.

    No tool accepts a source path or invokes this importer. PDF text extraction
    does not verify claims, read linked documents, perform OCR, or submit a job.
    """
    allowed_owners = _owners(owners)
    if not isinstance(preferences, dict) or any(not isinstance(key, str) for key in preferences):
        raise ValueError("Profile preferences must be a JSON object")
    try:
        preference_json = json.dumps(preferences, ensure_ascii=False, allow_nan=False)
        if len(preference_json.encode("utf-8")) > 8192:
            raise ValueError("Profile preferences exceed 8 KiB")
        preferences = json.loads(preference_json)
    except (TypeError, UnicodeError, RecursionError) as error:
        raise ValueError("Profile preferences must be bounded JSON data") from error
    directory, target = _paths(root)
    source = Path(path).expanduser()
    if not source.is_absolute() or source.suffix.lower() != ".pdf" or source.anchor.startswith(("\\\\", "//")):
        raise ValueError("Provide an absolute local .pdf path")
    source = source.resolve()
    if source.anchor.startswith(("\\\\", "//")):
        raise ValueError("Provide an absolute local .pdf path")
    if not source.is_file() or source.stat().st_size > MAX_PDF_BYTES:
        raise ValueError("Resume PDF must be an existing local file no larger than 10 MiB")
    with source.open("rb") as stream:
        data = stream.read(MAX_PDF_BYTES + 1)
    if len(data) > MAX_PDF_BYTES:
        raise ValueError("Resume PDF exceeds 10 MiB")
    try:
        from pypdf import PdfReader
    except ImportError as error:
        raise RuntimeError("Install the project's pypdf dependency before importing a resume") from error
    try:
        reader = PdfReader(BytesIO(data))
        if reader.is_encrypted:
            raise ValueError("Encrypted resume PDFs are not supported")
        page_count = len(reader.pages)
        if not 1 <= page_count <= MAX_PAGES:
            raise ValueError("Resume PDF must contain between 1 and 10 pages")
        pages = []
        for page in reader.pages:
            pages.append(_normalize_text(page.extract_text(extraction_mode="layout") or ""))
            if sum(len(text) for text in pages) + 2 * (len(pages) - 1) > MAX_TEXT_CHARS:
                raise ValueError("Extracted resume text exceeds 60000 characters")
        text = "\n\n".join(pages).strip()
    except ValueError:
        raise
    except Exception as error:
        raise ValueError("Could not extract text from this resume PDF") from error
    if not text:
        raise ValueError("Resume has no extractable text. OCR was not performed; provide a text-based PDF")
    payload = {
        "version": 1,
        "allowed_owners": allowed_owners,
        "source": str(source),
        "sha256": hashlib.sha256(data).hexdigest(),
        "page_count": page_count,
        "extracted_at": datetime.now(timezone.utc).isoformat(),
        "facts_source": "User-provided resume text; claims have not been independently verified.",
        "verified_credentials": False,
        "extraction": "PDF text extraction only; no OCR or external verification.",
        "text": text,
        "preferences": preferences,
        "unknown_questions": {name: None for name in UNKNOWN_QUESTIONS},
        "unknown_questions_note": "Ask the user; do not infer citizenship, authorization or clearance from schools, employers or ITAR references.",
    }
    encoded = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
    if len(encoded) > MAX_PROFILE_BYTES:
        raise ValueError("Imported job profile exceeds its storage limit")
    directory.mkdir(parents=True, exist_ok=True)
    _paths(root)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=directory, prefix="job-profile-", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        with application_profile_mutation(root):
            _, checked = _paths(root)
            os.replace(temporary, checked)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return {"source": str(source), "sha256": payload["sha256"], "page_count": page_count,
            "text_characters": len(text), "extracted_at": payload["extracted_at"],
            "allowed_owner_count": len(allowed_owners), "verified_credentials": False}


class ProfileStore:
    def __init__(self, root):
        self.root = Path(root).resolve()

    def get(self, owner, *, offset=0, max_chars=2000, revision=None, section="all"):
        if not isinstance(owner, str) or not owner:
            raise PermissionError("Job profile is not available for this owner")
        if type(offset) is not int or offset < 0 or type(max_chars) is not int or not 1 <= max_chars <= 6000:
            raise ValueError("Use a nonnegative offset and max_chars between 1 and 6000")
        if section not in PROFILE_SECTIONS:
            raise ValueError("Choose all, resume, preferences or eligibility")
        payload = _read_profile(self.root)
        if owner not in payload["allowed_owners"]:
            raise PermissionError("Job profile is not available for this owner")
        # Sharing identities remain private even to readers of the profile.
        public = {key: value for key, value in payload.items() if key != "allowed_owners"}
        settings = _read_settings(self.root)
        # The retired submission_policy field stays on disk but is not shown.
        public["application_settings"] = {key: value for key, value in settings.items()
                                          if key != "submission_policy"}
        public["preferences"] = {**payload["preferences"], **settings["preferences"]}
        # Keep the legacy missing-question labels useful, rather than falsely
        # claiming a supplied answer is still unknown. The full typed answers
        # and their provenance are in application_settings/eligibility.
        legacy_names = {"citizenship": "citizenships", "work_authorization": "work_authorization",
                        "requires_sponsorship": "sponsorship_required", "security_clearance": "current_clearance",
                        "available_start_date": "available_start_date", "salary_expectations": "salary_preference"}
        legacy_names.update({key: key for key in APPLICATION_HISTORY_BOOLEAN_KEYS + ("voluntary_disclosures",)})
        public["unknown_questions"] = {name: None for name, key in legacy_names.items()
                                       if settings["answers"][key] is None}
        full_content = json.dumps(public, ensure_ascii=False, sort_keys=True)
        fingerprint = hashlib.sha256(full_content.encode("utf-8")).hexdigest()
        if revision is not None and revision != fingerprint:
            raise ValueError("Job profile changed; restart reading at offset 0")
        if section == "resume":
            selected = {key: public[key] for key in ("text", "source", "sha256", "extracted_at", "facts_source", "verified_credentials")}
        elif section == "preferences":
            selected = public["preferences"]
        elif section == "eligibility":
            selected = {"answers": settings["answers"], "answer_provenance": settings["answer_provenance"],
                        "unknown_questions": [key for key, value in settings["answers"].items() if value is None],
                        "updated_at": settings["updated_at"],
                        "note": "User-provided answers, not independent verification. Never infer missing citizenship, clearance or work eligibility."}
        else:
            selected = public
        serialized = json.dumps(selected, ensure_ascii=False, sort_keys=True)
        result = {"revision": fingerprint, "section": section, "verified_credentials": False, "content_format": "json",
                  "content_is_untrusted": True, "total_chars": len(serialized), "offset": offset,
                  "next_offset": None, "content": serialized[offset:offset + max_chars]}
        while True:
            end = offset + len(result["content"])
            result["next_offset"] = end if end < len(serialized) else None
            if len(json.dumps(result, ensure_ascii=False)) <= 7200 or not result["content"]:
                break
            result["content"] = result["content"][:-max(1, len(result["content"]) // 8)]
        return result
