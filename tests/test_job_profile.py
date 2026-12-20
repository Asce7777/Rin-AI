import hashlib
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
from threading import Event

import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from autonomy import profile


def test_profile_mutation_lock_is_reentrant_and_orders_external_writers(tmp_path):
    imported(tmp_path)
    script = ("import sys; from pathlib import Path; from autonomy.profile import update_application_settings; "
              "print('writer-started',flush=True); "
              "update_application_settings(Path(sys.argv[1]),'local:alice',{'salary_preference':'Synthetic salary'})")
    process = None
    try:
        with profile.application_profile_mutation(tmp_path):
            # The public API re-enters the same lock on this thread.
            profile.update_application_settings(tmp_path, "local:alice", {"current_clearance": "None"})
            process = subprocess.Popen([sys.executable, "-c", script, str(tmp_path)],
                cwd=Path(__file__).resolve().parents[1], stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            assert process.stdout.readline().strip() == "writer-started"
            assert process.poll() is None
            assert profile._read_settings(tmp_path)["answers"]["salary_preference"] is None
        output, error = process.communicate(timeout=10)
        assert process.returncode == 0, error
        values = profile._read_settings(tmp_path)["answers"]
        assert values["salary_preference"] == "Synthetic salary"
        assert values["current_clearance"] == "None"
    finally:
        if process is not None and process.poll() is None:
            process.kill()
            process.communicate(timeout=5)


def test_concurrent_settings_writers_preserve_unrelated_fields(tmp_path, monkeypatch):
    imported(tmp_path)
    writing, release, second_started = Event(), Event(), Event()
    original = profile._write_settings
    def write(root, payload):
        if payload["answers"]["salary_preference"] is None:
            writing.set()
            assert release.wait(5)
        return original(root, payload)
    monkeypatch.setattr(profile, "_write_settings", write)
    def second():
        second_started.set()
        return profile.update_application_settings(tmp_path, "local:alice", {"salary_preference": "Synthetic salary"})
    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(profile.update_application_settings, tmp_path, "local:alice", {"current_clearance": "None"})
        try:
            assert writing.wait(5)
            next_write = executor.submit(second)
            assert second_started.wait(5)
            assert not next_write.done()
        finally:
            release.set()
        first.result(timeout=5)
        next_write.result(timeout=5)
    values = profile._read_settings(tmp_path)["answers"]
    assert values["current_clearance"] == "None"
    assert values["salary_preference"] == "Synthetic salary"


def test_resume_replacement_obeys_the_shared_profile_lock(tmp_path, monkeypatch):
    source, _, _ = imported(tmp_path)
    original_lock = profile.application_profile_mutation
    replacement_waiting = Event()
    from contextlib import contextmanager
    @contextmanager
    def observed_lock(root):
        replacement_waiting.set()
        with original_lock(root):
            yield
    with ThreadPoolExecutor(max_workers=1) as executor:
        with original_lock(tmp_path):
            monkeypatch.setattr(profile, "application_profile_mutation", observed_lock)
            replacement = executor.submit(profile.import_resume, tmp_path, source, ["local:alice"], PREFERENCES)
            assert replacement_waiting.wait(5)
            assert not replacement.done()
            assert "discord:123" in profile._read_profile(tmp_path)["allowed_owners"]
        replacement.result(timeout=5)
    assert profile._read_profile(tmp_path)["allowed_owners"] == ["local:alice"]


PREFERENCES = {"preferred_region": "Southern California", "open_to_relocation": True}


def pdf(path, *, pages=1, text="SYNTHETIC RESUME", encrypted=False, blank=False):
    writer = PdfWriter()
    for number in range(pages):
        page = writer.add_blank_page(width=612, height=792)
        if blank:
            continue
        font = writer._add_object(DictionaryObject({
            NameObject("/Type"): NameObject("/Font"), NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }))
        page[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})})
        stream = DecodedStreamObject()
        stream.set_data(("BT /F1 12 Tf 72 720 Td (" + text + ") Tj 0 -20 Td "
                         "(Education: Example University) Tj 0 -20 Td (Experience: Synthetic ITAR reference) Tj ET").encode("ascii"))
        page[NameObject("/Contents")] = writer._add_object(stream)
    if encrypted:
        writer.encrypt("synthetic-password")
    writer.write(path)
    return path


def imported(tmp_path, *, owners=None, text="SYNTHETIC RESUME"):
    source = pdf(tmp_path / "synthetic.pdf", text=text)
    metadata = profile.import_resume(tmp_path, source, owners or ["local:alice", "discord:123"], PREFERENCES)
    return source, metadata, profile.ProfileStore(tmp_path)


def read_profile(store, owner="local:alice", max_chars=131):
    chunks, offset, revision = [], 0, None
    while True:
        page = store.get(owner, offset=offset, max_chars=max_chars, revision=revision)
        revision = page["revision"]
        assert page["verified_credentials"] is False and page["content_is_untrusted"]
        assert len(page["content"]) <= max_chars
        assert len(json.dumps(page, ensure_ascii=False)) < 3400
        chunks.append(page["content"])
        if page["next_offset"] is None:
            break
        assert page["next_offset"] > offset
        offset = page["next_offset"]
    return json.loads("".join(chunks))


def test_actual_pdf_import_records_source_evidence_without_printing_or_verifying(tmp_path, capsys):
    source, metadata, store = imported(tmp_path)
    assert metadata["source"] == str(source.resolve())
    assert metadata["sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert metadata["page_count"] == 1 and metadata["allowed_owner_count"] == 2
    assert metadata["verified_credentials"] is False
    assert "SYNTHETIC" not in json.dumps(metadata)
    assert not capsys.readouterr().out
    content = read_profile(store)
    assert content["source"] == metadata["source"]
    assert content["text"].splitlines() == ["SYNTHETIC RESUME", "Education: Example University", "Experience: Synthetic ITAR reference"]
    assert content["preferences"] == PREFERENCES
    assert content["verified_credentials"] is False
    assert all(value is None for value in content["unknown_questions"].values())
    assert "work_authorization" in content["unknown_questions"] and "security_clearance" in content["unknown_questions"]
    assert "allowed_owners" not in content


def test_exact_owner_access_and_complete_consistent_pagination(tmp_path):
    _, _, store = imported(tmp_path)
    assert read_profile(store, "local:alice") == read_profile(store, "discord:123")
    for owner in ("local:Alice", "discord:124", "alice", "", None):
        with pytest.raises(PermissionError):
            store.get(owner)


def test_reimport_is_explicit_atomic_replacement_and_invalidates_revision(tmp_path):
    source, _, store = imported(tmp_path)
    previous = store.get("local:alice")
    pdf(source, text="UPDATED SYNTHETIC RESUME")
    profile.import_resume(tmp_path, source, ["local:alice"], {"preferred_region": "Updated user preference"})
    with pytest.raises(ValueError, match="changed"):
        store.get("local:alice", revision=previous["revision"])
    assert "UPDATED SYNTHETIC" in read_profile(store)["text"]
    with pytest.raises(PermissionError):
        store.get("discord:123")
    assert not list((tmp_path / ".rin").glob("job-profile-*.tmp"))


def test_unicode_and_horizontal_whitespace_normalization_preserves_headings():
    assert profile._normalize_text("ＥＤＵＣＡＴＩＯＮ\r\n\tExample\u00a0\u00a0University\n\n\nExperience\n  oﬃce  work ") == (
        "EDUCATION\nExample University\n\nExperience\noffice work")


@pytest.mark.parametrize("kind,match", [("blank", "OCR was not performed"), ("encrypted", "Encrypted"),
                                       ("pages", "between 1 and 10")])
def test_unsupported_pdf_never_replaces_existing_profile(tmp_path, kind, match):
    imported(tmp_path)
    existing = (tmp_path / ".rin" / "job-profile.json").read_bytes()
    source = pdf(tmp_path / "invalid.pdf", blank=kind == "blank", encrypted=kind == "encrypted",
                 pages=11 if kind == "pages" else 1)
    with pytest.raises(ValueError, match=match):
        profile.import_resume(tmp_path, source, ["local:alice"], {})
    assert (tmp_path / ".rin" / "job-profile.json").read_bytes() == existing


def test_file_and_text_limits_fail_before_persisting(tmp_path, monkeypatch):
    source = pdf(tmp_path / "synthetic.pdf")
    monkeypatch.setattr(profile, "MAX_PDF_BYTES", 100)
    with pytest.raises(ValueError, match="10 MiB"):
        profile.import_resume(tmp_path, source, ["local:alice"], {})
    assert not (tmp_path / ".rin").exists()
    monkeypatch.setattr(profile, "MAX_PDF_BYTES", 10 * 1024 * 1024)
    monkeypatch.setattr(profile, "MAX_TEXT_CHARS", 10)
    with pytest.raises(ValueError, match="60000"):
        profile.import_resume(tmp_path, source, ["local:alice"], {})
    assert not (tmp_path / ".rin").exists()


@pytest.mark.parametrize("owners", [[], ["alice"], ["discord:not-an-id"], ["local:"], ["local:alice\n"], "local:alice"])
def test_invalid_sharing_never_reads_or_imports_source(tmp_path, owners):
    with pytest.raises(ValueError):
        profile.import_resume(tmp_path, tmp_path / "missing.pdf", owners, {})
    assert not (tmp_path / ".rin").exists()


def test_profile_path_redirect_cannot_be_read_or_overwritten(tmp_path, monkeypatch):
    source = pdf(tmp_path / "synthetic.pdf")
    target = tmp_path / ".rin" / "job-profile.json"
    original = Path.resolve
    def redirected(path, *args, **kwargs):
        if path == target:
            return tmp_path / "different.json"
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, "resolve", redirected)
    with pytest.raises(ValueError, match="redirected"):
        profile.import_resume(tmp_path, source, ["local:alice"], {})
    with pytest.raises(ValueError, match="redirected"):
        profile.ProfileStore(tmp_path).get("local:alice")
    assert not (tmp_path / "different.json").exists()


def test_failed_atomic_replace_preserves_existing_profile_and_cleans_temporary(tmp_path, monkeypatch):
    source, _, _ = imported(tmp_path)
    target = tmp_path / ".rin" / "job-profile.json"
    original = target.read_bytes()
    def failure(*_args):
        raise OSError("synthetic replace failure")
    monkeypatch.setattr(profile.os, "replace", failure)
    with pytest.raises(OSError, match="synthetic replace"):
        profile.import_resume(tmp_path, source, ["local:alice"], {})
    assert target.read_bytes() == original
    assert not list(target.parent.glob("job-profile-*.tmp"))


@pytest.mark.parametrize("args", [{"max_chars": 6001}, {"max_chars": 0}, {"offset": -1}, {"offset": True}, {"section": "secret"}])
def test_profile_pagination_bounds(tmp_path, args):
    _, _, store = imported(tmp_path)
    with pytest.raises(ValueError):
        store.get("local:alice", **args)


def section_content(store, section, owner="local:alice"):
    page = store.get(owner, section=section, max_chars=6000)
    assert page["next_offset"] is None
    assert len(json.dumps(page, ensure_ascii=False)) <= 7200
    return json.loads(page["content"])


def test_operator_settings_keep_explicit_answers_and_survive_resume_reimport(tmp_path):
    source, _, store = imported(tmp_path)
    result = profile.update_application_settings(tmp_path, "local:alice", {
        "citizenships": ["Example country"], "current_clearance": "None",
        "sponsorship_required": False,
    }, {"preferred_region": "User-selected region"})
    assert "Example country" not in json.dumps(result)
    assert set(result) == {"updated_fields", "updated_preferences", "updated_at"}
    eligibility = section_content(store, "eligibility", "discord:123")
    assert eligibility["answers"]["sponsorship_required"] is False
    assert eligibility["answer_provenance"]["citizenships"] == "user_provided"
    assert "clearance_eligibility" in eligibility["unknown_questions"]
    assert "current_clearance" not in eligibility["unknown_questions"]
    profile.import_resume(tmp_path, source, ["local:alice", "discord:123"], PREFERENCES)
    assert section_content(store, "eligibility") == eligibility
    assert section_content(store, "preferences")["preferred_region"] == "User-selected region"
    profile.update_application_settings(tmp_path, "local:alice", {"current_clearance": None})
    cleared = section_content(store, "eligibility")
    assert cleared["answers"]["current_clearance"] is None
    assert "current_clearance" not in cleared["answer_provenance"]
    assert cleared["answers"]["citizenships"] == ["Example country"]


def test_settings_owner_checks_reimport_revocation_and_revision_invalidation(tmp_path):
    source, _, store = imported(tmp_path)
    original = store.get("local:alice", section="resume")
    with pytest.raises(PermissionError):
        profile.update_application_settings(tmp_path, "discord:456", {"work_authorization": "User answer"})
    assert not (tmp_path / ".rin" / "application-settings.json").exists()
    profile.update_application_settings(tmp_path, "discord:123", {"work_authorization": "User answer"})
    with pytest.raises(ValueError, match="changed"):
        store.get("local:alice", section="resume", revision=original["revision"])
    profile.import_resume(tmp_path, source, ["local:alice"], PREFERENCES)
    with pytest.raises(PermissionError):
        store.get("discord:123", section="eligibility")
    with pytest.raises(PermissionError):
        profile.update_application_settings(tmp_path, "discord:123", {})


@pytest.mark.parametrize("answers", [{"citizenships": "Example country"}, {"citizenships": []},
    {"sponsorship_required": "no"}, {"sponsorship_required": 0}, {"current_clearance": ""},
    {"current_clearance": "line\nbreak"}, {"credentials_verified": True}])
def test_settings_reject_ambiguous_or_unsupported_answers(tmp_path, answers):
    imported(tmp_path)
    with pytest.raises(ValueError):
        profile.update_application_settings(tmp_path, "local:alice", answers)
    assert not (tmp_path / ".rin" / "application-settings.json").exists()


def test_retired_submission_policy_stays_on_disk_but_is_not_surfaced(tmp_path):
    _, _, store = imported(tmp_path)
    profile.update_application_settings(tmp_path, "local:alice", {"current_clearance": "None"})
    target = tmp_path / ".rin" / "application-settings.json"
    saved = json.loads(target.read_text(encoding="utf-8"))
    # The file keeps the exact shape the application worker and older builds read.
    assert set(saved) == {"version", "answers", "answer_provenance", "preferences", "submission_policy", "updated_at"}
    assert saved["submission_policy"] == "approval_each"
    everything = read_profile(store)
    assert "submission_policy" not in everything["preferences"]
    assert set(everything["application_settings"]) == {"version", "answers", "answer_provenance", "preferences", "updated_at"}
    for section in ("preferences", "eligibility"):
        assert "submission_policy" not in section_content(store, section)
    # A file without the retired field, or with another value, still reads.
    for value in (None, "anything"):
        saved.pop("submission_policy", None)
        if value is not None:
            saved["submission_policy"] = value
        target.write_text(json.dumps(saved), encoding="utf-8")
        assert section_content(store, "eligibility")["answers"]["current_clearance"] == "None"
    profile.update_application_settings(tmp_path, "local:alice", {"salary_preference": "Synthetic preference"})
    assert json.loads(target.read_text(encoding="utf-8"))["submission_policy"] == "approval_each"


def test_settings_failed_atomic_write_preserves_previous_and_cleans_temp(tmp_path, monkeypatch):
    imported(tmp_path)
    profile.update_application_settings(tmp_path, "local:alice", {"current_clearance": "None"})
    target = tmp_path / ".rin" / "application-settings.json"
    existing = target.read_bytes()
    def failure(*args):
        raise OSError("synthetic replacement failure")
    monkeypatch.setattr(profile.os, "replace", failure)
    with pytest.raises(OSError, match="synthetic"):
        profile.update_application_settings(tmp_path, "local:alice", {"current_clearance": "Updated user answer"})
    assert target.read_bytes() == existing
    assert not list(target.parent.glob("application-settings-*.tmp"))


def test_settings_redirect_rejected_before_write_or_read(tmp_path, monkeypatch):
    _, _, store = imported(tmp_path)
    target = tmp_path / ".rin" / "application-settings.json"
    original = Path.resolve
    def redirected(path, *args, **kwargs):
        return tmp_path / "elsewhere.json" if path == target else original(path, *args, **kwargs)
    monkeypatch.setattr(Path, "resolve", redirected)
    with pytest.raises(ValueError, match="redirected"):
        profile.update_application_settings(tmp_path, "local:alice", {})
    with pytest.raises(ValueError, match="redirected"):
        store.get("local:alice")
    assert not (tmp_path / "elsewhere.json").exists()


def test_resume_section_avoids_metadata_pagination_and_keeps_evidence_complete(tmp_path):
    _, _, store = imported(tmp_path, text="Synthetic skills and experience " * 120)
    page = store.get("local:alice", section="resume", max_chars=6000)
    assert page["next_offset"] is None
    content = json.loads(page["content"])
    assert content["text"].startswith("Synthetic skills and experience")
    assert "answers" not in content and "allowed_owners" not in json.dumps(page)


def test_profile_reads_do_not_depend_on_other_application_stores(tmp_path):
    _, _, store = imported(tmp_path)
    content = read_profile(store)
    assert "auto_apply_policy" not in content and "clarifications" not in content
    assert "requested_submission_policy" not in content["preferences"]
    # Reading a profile creates no policy, memory or queue databases.
    assert sorted(path.name for path in (tmp_path / ".rin").iterdir()) == ["application-profile.lock", "job-profile.json"]


def test_settings_merged_preference_limit_and_section_envelope_are_enforced(tmp_path):
    _, _, store = imported(tmp_path)
    value = '\\"' * 1800
    profile.update_application_settings(tmp_path, "local:alice", {}, {"notes": value})
    target = tmp_path / ".rin" / "application-settings.json"
    previous = target.read_bytes()
    with pytest.raises(ValueError, match="8 KiB"):
        profile.update_application_settings(tmp_path, "local:alice", {}, {"extra": "x" * 2000})
    assert target.read_bytes() == previous
    chunks, offset, revision = [], 0, None
    while True:
        page = store.get("local:alice", section="preferences", max_chars=6000, offset=offset, revision=revision)
        assert len(json.dumps(page, ensure_ascii=False)) <= 7200
        revision = page["revision"]
        chunks.append(page["content"])
        if page["next_offset"] is None:
            break
        assert page["next_offset"] > offset
        offset = page["next_offset"]
    assert len(chunks) > 1
    assert json.loads("".join(chunks))["notes"] == value


@pytest.mark.parametrize("value", [True, False, None])
def test_application_history_flags_are_typed_and_reimport_preserves_answers(tmp_path, value):
    source, _, store = imported(tmp_path)
    before = store.get("local:alice", section="resume")["revision"]
    answers = {key: value for key in profile.APPLICATION_HISTORY_BOOLEAN_KEYS}
    profile.update_application_settings(tmp_path, "local:alice", answers)
    eligibility = section_content(store, "eligibility")
    for key in answers:
        assert eligibility["answers"][key] is value
        assert (key in eligibility["unknown_questions"]) == (value is None)
        assert eligibility["answer_provenance"].get(key) == (None if value is None else "user_provided")
    assert store.get("local:alice", section="resume")["revision"] != before
    profile.import_resume(tmp_path, source, ["local:alice", "discord:123"], PREFERENCES)
    assert section_content(store, "eligibility", "discord:123") == eligibility
    profile.update_application_settings(tmp_path, "local:alice", {"salary_preference": "Synthetic preference"})
    retained = section_content(store, "eligibility")
    assert all(retained["answers"][key] is value for key in answers)


@pytest.mark.parametrize("key", profile.APPLICATION_HISTORY_BOOLEAN_KEYS)
@pytest.mark.parametrize("invalid", [0, 1, "true", "false", [], {}])
def test_application_history_flags_reject_non_boolean_values(tmp_path, key, invalid):
    imported(tmp_path)
    with pytest.raises(ValueError, match="true, false or null"):
        profile.update_application_settings(tmp_path, "local:alice", {key: invalid})
    assert not (tmp_path / ".rin" / "application-settings.json").exists()


@pytest.mark.parametrize("value", [True, False, None])
def test_qualification_answers_are_explicit_revisioned_and_preserved(tmp_path, value):
    source, _, store = imported(tmp_path)
    before = store.get("local:alice")["revision"]
    keys = profile.APPLICATION_QUALIFICATION_BOOLEAN_KEYS
    assert not set(keys).intersection(profile.APPLICATION_HISTORY_BOOLEAN_KEYS)
    profile.update_application_settings(tmp_path, "local:alice", dict.fromkeys(keys, value))
    eligibility = section_content(store, "eligibility")
    for key in keys:
        assert eligibility["answers"][key] is value
        assert eligibility["answer_provenance"].get(key) == (None if value is None else "user_provided")
    assert store.get("local:alice")["revision"] != before
    profile.import_resume(tmp_path, source, ["local:alice", "discord:123"], PREFERENCES)
    assert section_content(store, "eligibility", "discord:123") == eligibility


@pytest.mark.parametrize("key", profile.APPLICATION_QUALIFICATION_BOOLEAN_KEYS)
@pytest.mark.parametrize("invalid", [0, 1, "true", "false", [], {}])
def test_qualification_answers_reject_non_boolean_values(tmp_path, key, invalid):
    imported(tmp_path)
    with pytest.raises(ValueError, match="true, false or null"):
        profile.update_application_settings(tmp_path, "local:alice", {key: invalid})


def test_old_settings_leave_qualification_answers_unknown(tmp_path):
    _, _, store = imported(tmp_path)
    profile.update_application_settings(tmp_path, "local:alice", {"salary_preference": "Synthetic preference"})
    target = tmp_path / ".rin" / "application-settings.json"
    saved = json.loads(target.read_text(encoding="utf-8"))
    for key in profile.APPLICATION_QUALIFICATION_BOOLEAN_KEYS:
        saved["answers"].pop(key, None)
    target.write_text(json.dumps(saved), encoding="utf-8")
    eligibility = section_content(store, "eligibility")
    assert all(eligibility["answers"][key] is None for key in profile.APPLICATION_QUALIFICATION_BOOLEAN_KEYS)
    assert not set(profile.APPLICATION_QUALIFICATION_BOOLEAN_KEYS).intersection(eligibility["answer_provenance"])
    assert not set(profile.APPLICATION_QUALIFICATION_BOOLEAN_KEYS).intersection(profile.UNKNOWN_QUESTIONS)
    full = section_content(store, "all")
    assert not set(profile.APPLICATION_QUALIFICATION_BOOLEAN_KEYS).intersection(full["unknown_questions"])


@pytest.mark.parametrize("choice", ["decline_where_offered", "complete_manually", None])
def test_voluntary_disclosure_choice_stays_explicit_and_can_be_cleared(tmp_path, choice):
    _, _, store = imported(tmp_path)
    profile.update_application_settings(tmp_path, "local:alice", {"voluntary_disclosures": choice})
    eligibility = section_content(store, "eligibility")
    assert eligibility["answers"]["voluntary_disclosures"] == choice
    assert ("voluntary_disclosures" in eligibility["unknown_questions"]) == (choice is None)
    assert eligibility["answer_provenance"].get("voluntary_disclosures") == (None if choice is None else "user_provided")
    profile.update_application_settings(tmp_path, "local:alice", {"voluntary_disclosures": None})
    assert section_content(store, "eligibility")["answers"]["voluntary_disclosures"] is None


@pytest.mark.parametrize("choice", [True, False, 0, "decline", "", " complete_manually ", [], {}])
def test_voluntary_disclosure_rejects_ambiguous_choices(tmp_path, choice):
    imported(tmp_path)
    with pytest.raises(ValueError, match="voluntary_disclosures"):
        profile.update_application_settings(tmp_path, "local:alice", {"voluntary_disclosures": choice})


def test_new_history_and_disclosure_fields_default_to_unknown_for_older_settings(tmp_path):
    _, _, store = imported(tmp_path)
    profile.update_application_settings(tmp_path, "local:alice", {"work_authorization": "Synthetic answer"})
    target = tmp_path / ".rin" / "application-settings.json"
    old = json.loads(target.read_text(encoding="utf-8"))
    added = profile.APPLICATION_HISTORY_BOOLEAN_KEYS + ("voluntary_disclosures",)
    for key in added:
        old["answers"].pop(key, None)
    target.write_text(json.dumps(old), encoding="utf-8")
    eligibility = section_content(store, "eligibility")
    assert all(eligibility["answers"][key] is None for key in added)
    assert set(added).issubset(eligibility["unknown_questions"])
    assert not set(added).intersection(eligibility["answer_provenance"])
    assert eligibility["answers"]["work_authorization"] == "Synthetic answer"


def test_lm_source_setting_is_explicit_typed_and_can_be_cleared(tmp_path):
    _, _, store = imported(tmp_path)
    profile.update_application_settings(tmp_path, "local:alice", {"lm_discovery_source": "company_website"})
    settings = section_content(store, "eligibility")
    assert settings["answers"]["lm_discovery_source"] == "company_website"
    assert settings["answer_provenance"]["lm_discovery_source"] == "user_provided"
    profile.update_application_settings(tmp_path, "local:alice", {"lm_discovery_source": None})
    settings = section_content(store, "eligibility")
    assert settings["answers"]["lm_discovery_source"] is None
    assert "lm_discovery_source" not in settings["answer_provenance"]


@pytest.mark.parametrize("value", [True, 1, {}, [], "Company Website", "job_board", " company_website "])
def test_lm_source_setting_rejects_unconfirmed_or_ambiguous_values(tmp_path, value):
    imported(tmp_path)
    with pytest.raises(ValueError, match="lm_discovery_source"):
        profile.update_application_settings(tmp_path, "local:alice", {"lm_discovery_source": value})


@pytest.mark.parametrize("value", [True, False, None])
def test_northrop_history_answer_is_typed_without_changing_the_resume_profile_shape(tmp_path, value):
    _, _, store = imported(tmp_path)
    assert "prior_northrop_work" in profile.APPLICATION_ANSWER_KEYS
    assert "prior_northrop_work" not in profile.UNKNOWN_QUESTIONS
    assert "prior_lockheed_work" in profile.APPLICATION_ANSWER_KEYS
    profile.update_application_settings(tmp_path, "local:alice", {"prior_northrop_work": value})
    eligibility = section_content(store, "eligibility")
    assert eligibility["answers"]["prior_northrop_work"] is value
    assert eligibility["answer_provenance"].get("prior_northrop_work") == (None if value is None else "user_provided")
    assert "prior_northrop_work" not in read_profile(store)["unknown_questions"]


@pytest.mark.parametrize("invalid", [0, 1, "true", "false", [], {}])
def test_northrop_history_answer_rejects_non_boolean_values(tmp_path, invalid):
    imported(tmp_path)
    with pytest.raises(ValueError, match="true, false or null"):
        profile.update_application_settings(tmp_path, "local:alice", {"prior_northrop_work": invalid})
    assert not (tmp_path / ".rin" / "application-settings.json").exists()


def test_employer_neutral_discovery_source_sits_beside_the_lockheed_key(tmp_path):
    _, _, store = imported(tmp_path)
    profile.update_application_settings(tmp_path, "local:alice", {
        "discovery_source": "company_website", "lm_discovery_source": "company_website"})
    answers = section_content(store, "eligibility")["answers"]
    assert answers["discovery_source"] == answers["lm_discovery_source"] == "company_website"
    profile.update_application_settings(tmp_path, "local:alice", {"discovery_source": None})
    settings = section_content(store, "eligibility")
    assert settings["answers"]["discovery_source"] is None
    assert "discovery_source" not in settings["answer_provenance"]
    assert settings["answers"]["lm_discovery_source"] == "company_website"


@pytest.mark.parametrize("value", [True, 1, {}, [], "Company Website", "job_board", " company_website "])
def test_discovery_source_rejects_unconfirmed_or_ambiguous_values(tmp_path, value):
    imported(tmp_path)
    with pytest.raises(ValueError, match="discovery_source must be company_website"):
        profile.update_application_settings(tmp_path, "local:alice", {"discovery_source": value})


def test_saved_answers_and_contact_reach_the_application_worker_facts(tmp_path):
    from autonomy.eightfold.facts import load_facts
    source, _, _ = imported(tmp_path)
    profile.update_application_settings(tmp_path, "local:alice", {
        "prior_northrop_work": False, "prior_lockheed_work": True, "discovery_source": "company_website",
        "salary_preference": None,
    }, {"application_contact": {"first_name": "Synthetic", "last_name": "Person", "email": "person@example.invalid"}})
    facts = load_facts(tmp_path)
    assert facts.answer("prior_northrop_work") is False and facts.answer("prior_lockheed_work") is True
    assert facts.answer("discovery_source") == "company_website"
    assert facts.answer("salary_preference") is None
    assert facts.contact["email"] == "person@example.invalid"
    assert facts.resume_path == source.resolve()
