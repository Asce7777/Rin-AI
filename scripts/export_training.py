from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, Iterable


EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(r"\b(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{2,3}\)?[-.\s]?)?\d{3}[-.\s]?\d{4}\b")
NAME_PHRASE_RE = re.compile(r"\b(?:my name is|call me|i am)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\b")
ADDRESS_RE = re.compile(
    r"\b\d{1,5}\s+[A-Za-z0-9.\- ]+\s+(Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Lane|Ln|Drive|Dr|Court|Ct)\b",
    re.IGNORECASE,
)
try:
    import spacy  # type: ignore
except Exception:
    spacy = None  # type: ignore


def _redact(text: str, *, redact_email: bool, redact_phone: bool) -> str:
    out = text
    if redact_email:
        out = EMAIL_RE.sub("[REDACTED_EMAIL]", out)
    if redact_phone:
        out = PHONE_RE.sub("[REDACTED_PHONE]", out)
    return out


def _iter_session_turns(logs_dir: Path) -> Iterable[Dict]:
    for p in sorted(logs_dir.glob("session_*.jsonl")):
        try:
            with p.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    if obj.get("type") == "turn":
                        yield obj
        except Exception:
            continue


def main() -> None:
    ap = argparse.ArgumentParser(description="Export session logs to training JSONL.")
    ap.add_argument("--logs-dir", default="logs", help="Directory containing session_*.jsonl")
    ap.add_argument("--out", default="training/export.jsonl", help="Output JSONL path")
    ap.add_argument("--min-chars", type=int, default=3, help="Minimum chars for user/assistant text")
    ap.add_argument("--redact-email", action="store_true", help="Redact email addresses")
    ap.add_argument("--redact-phone", action="store_true", help="Redact phone numbers")
    ap.add_argument("--report-out", default="", help="Optional JSON report path")
    args = ap.parse_args()

    logs_dir = Path(args.logs_dir)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    written = 0
    seen_pairs = set()
    stats = {
        "total_turns": 0,
        "written": 0,
        "skipped_short": 0,
        "skipped_duplicate": 0,
        "min_chars": args.min_chars,
        "pii_email_matches": 0,
        "pii_phone_matches": 0,
        "pii_name_matches": 0,
        "pii_address_matches": 0,
        "pii_ner_person_matches": 0,
        "pii_ner_location_matches": 0,
        "pii_ner_org_matches": 0,
        "ner_available": False,
        "pii_samples": [],
    }
    nlp = None
    if spacy is not None:
        try:
            nlp = spacy.load("en_core_web_sm")
            stats["ner_available"] = True
        except Exception:
            nlp = None
    with out_path.open("w", encoding="utf-8") as f:
        for obj in _iter_session_turns(logs_dir):
            stats["total_turns"] += 1
            user_text = str(obj.get("user_text", "")).strip()
            assistant_text = str(obj.get("assistant_text", "")).strip()
            if len(user_text) < args.min_chars or len(assistant_text) < args.min_chars:
                stats["skipped_short"] += 1
                continue
            if EMAIL_RE.search(user_text) or EMAIL_RE.search(assistant_text):
                stats["pii_email_matches"] += 1
                if len(stats["pii_samples"]) < 5:
                    stats["pii_samples"].append({"type": "email", "user_text": user_text, "assistant_text": assistant_text})
            if PHONE_RE.search(user_text) or PHONE_RE.search(assistant_text):
                stats["pii_phone_matches"] += 1
                if len(stats["pii_samples"]) < 5:
                    stats["pii_samples"].append({"type": "phone", "user_text": user_text, "assistant_text": assistant_text})
            if NAME_PHRASE_RE.search(user_text) or NAME_PHRASE_RE.search(assistant_text):
                stats["pii_name_matches"] += 1
                if len(stats["pii_samples"]) < 5:
                    stats["pii_samples"].append({"type": "name", "user_text": user_text, "assistant_text": assistant_text})
            if ADDRESS_RE.search(user_text) or ADDRESS_RE.search(assistant_text):
                stats["pii_address_matches"] += 1
                if len(stats["pii_samples"]) < 5:
                    stats["pii_samples"].append({"type": "address", "user_text": user_text, "assistant_text": assistant_text})
            if nlp is not None:
                doc = nlp(f"{user_text}\n{assistant_text}")
                for ent in doc.ents:
                    if ent.label_ == "PERSON":
                        stats["pii_ner_person_matches"] += 1
                    elif ent.label_ in {"GPE", "LOC"}:
                        stats["pii_ner_location_matches"] += 1
                    elif ent.label_ == "ORG":
                        stats["pii_ner_org_matches"] += 1
                if len(stats["pii_samples"]) < 5:
                    for ent in doc.ents:
                        if ent.label_ in {"PERSON", "GPE", "LOC", "ORG"}:
                            stats["pii_samples"].append({"type": f"ner:{ent.label_}", "text": ent.text})
                            if len(stats["pii_samples"]) >= 5:
                                break

            if args.redact_email or args.redact_phone:
                user_text = _redact(user_text, redact_email=args.redact_email, redact_phone=args.redact_phone)
                assistant_text = _redact(assistant_text, redact_email=args.redact_email, redact_phone=args.redact_phone)
            pair_key = (user_text, assistant_text)
            if pair_key in seen_pairs:
                stats["skipped_duplicate"] += 1
                continue
            seen_pairs.add(pair_key)
            out_obj = {
                "ts": obj.get("ts"),
                "user_id": obj.get("user_id"),
                "stt_mode": obj.get("stt_mode"),
                "brain_source": obj.get("brain_source"),
                "intent": obj.get("intent"),
                "actions_executed": obj.get("actions_executed"),
                "user_text": user_text,
                "assistant_text": assistant_text,
            }
            f.write(json.dumps(out_obj, ensure_ascii=False) + "\n")
            written += 1
            stats["written"] += 1

    print(f"Wrote {written} training examples to {out_path}")
    if args.report_out:
        report_path = Path(args.report_out)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with report_path.open("w", encoding="utf-8") as rf:
            rf.write(json.dumps(stats, ensure_ascii=False, indent=2))
        print(f"Wrote report to {report_path}")


if __name__ == "__main__":
    main()
