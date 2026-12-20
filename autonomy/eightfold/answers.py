"""Question -> answer rules. Facts only.

Each rule recognises a question by its visible wording (shared across Eightfold
employers) and answers it from something the user explicitly saved. A rule that
has no fact behind it returns nothing, and the question goes back to the user
instead of being guessed. Certification and signature fields are marked
``sensitive``: they are only filled after the user accepted the employer's text.

An answer is one of
    {"text": "..."}                  typed into a text field
    {"option": [regex, ...]}         choose the single option matching the first
                                     pattern that identifies exactly one option
    {"check": True | False}          tick / untick a checkbox
"""
from __future__ import annotations

from dataclasses import dataclass
import re
import time

from autonomy.eightfold.facts import Facts, norm, question_key
from autonomy.eightfold.tenants import Tenant

YES, NO = [r"^yes$"], [r"^no$"]
_NONE_OPTION = [r"^none of the above$", r"^none$", r"^no(ne| clearance| active clearance)\b", r"^n/?a$"]
_NA_OPTION = [r"^n/?a$", r"^not applicable$", r"^none\b"]
_DECLINE = [r"do not wish|don't wish|decline|prefer not|choose not|not to (answer|disclose|self)"]
_OPTION_WORDS = {"yes", "no", "i agree", "agree", "accept", "i accept", "other", "none", "n/a"}
_US_NAMES = {"us", "usa", "u.s.", "united states", "united states of america"}


@dataclass
class Context:
    facts: Facts
    tenant: Tenant
    us_job: bool = True
    legal_text: str = ""        # normalised certification / instruction text on the form


def _yes_no(value):
    return {"option": YES if value else NO} if isinstance(value, bool) else None


def _text(value):
    return {"text": value.strip()} if isinstance(value, str) and value.strip() else None


def _phone(ctx, field):
    digits = re.sub(r"\D", "", ctx.facts.contact.get("phone", ""))
    if ctx.facts.contact.get("country_code") == "+1" and len(digits) == 11 and digits.startswith("1"):
        digits = digits[1:]
    return {"text": digits} if 7 <= len(digits) <= 15 else None


def _country_code(ctx, field):
    contact = ctx.facts.contact
    if contact.get("country_code") == "+1" and norm(contact.get("country_name")) in _US_NAMES:
        return {"option": [r"\(\+1\)\s*united states"], "search": "United States"}
    return None


def _found_on_company_site(ctx, field) -> bool:
    """Your saved "how did you hear about us". The Lockheed-specific fact also fills an empty
    question elsewhere, but never overrides what another employer's account already has."""
    if ctx.facts.answer("discovery_source") == "company_website":
        return True
    return ctx.facts.answer("lm_discovery_source") == "company_website" and (ctx.tenant.key == "lockheed" or not field.get("filled"))


def _source(ctx, field):
    if _found_on_company_site(ctx, field):
        return {"option": [r"^company website$", r"career site|careers? ?(web)?site|company ?(web)?site|corporate site"]}
    return None


def _source_details(ctx, field):
    if _found_on_company_site(ctx, field):
        return {"option": [r"career site", r"careers? ?(web)?site|company ?(web)?site"]}
    return None


def _prior_work(ctx, field):
    # Only when the question names this employer; a generic "worked here before" is not assumed.
    if norm(ctx.tenant.employer) not in norm(field["label"]):
        return None
    return _yes_no(ctx.facts.answer(ctx.tenant.prior_work_fact)) if ctx.tenant.prior_work_fact else None


def _prior_work_id(ctx, field):
    if ctx.tenant.prior_work_fact and ctx.facts.answer(ctx.tenant.prior_work_fact) is False:
        return {"text": "N/A"}
    return None


def _work_authorization(ctx, field):
    value = ctx.facts.answer("work_authorization")
    if ctx.us_job and isinstance(value, str) and re.match(
            r"^(?:yes[,. ]+)?authori[sz]ed to work in (?:the )?(?:united states|us|u\.s\.)", value.strip(), re.I):
        return {"option": YES}
    return None


def _sponsorship(ctx, field):
    return _yes_no(ctx.facts.answer("sponsorship_required")) if ctx.us_job else None


def _visa_status(ctx, field):
    if ctx.us_job and ctx.facts.us_citizen is True:
        return {"option": [r"^a citizen of the u\.?s\.?$", r"^u\.?s\.? citizen\b", r"citizen of the (u\.?s\.?|united states)"]}
    return None


def _us_person_category(ctx, field):
    # "Do you belong to one of the categories above" only means something next to
    # the employer's US-persons definition; answer it only when that text is present.
    if ctx.facts.us_citizen is True and "u.s. persons include u.s. citizens" in ctx.legal_text:
        return {"option": YES}
    return None


def _us_citizen(ctx, field):
    return _yes_no(ctx.facts.us_citizen)


def _fact_bool(key):
    return lambda ctx, field: _yes_no(ctx.facts.answer(key))


def _military_detail(ctx, field):
    return {"option": _NA_OPTION} if ctx.facts.answer("prior_us_military_service") is False else None


def _clearance_inactive(ctx, field):
    return {"option": _NONE_OPTION} if ctx.facts.answer("clearance_held_past_two_years") is False else None


def _clearance_active(ctx, field):
    value = ctx.facts.answer("current_clearance")
    if not isinstance(value, str):
        return None
    if norm(value) in {"none", "none currently", "none currently held", "no current clearance", "no current security clearance"}:
        return {"option": _NONE_OPTION}
    return {"option": ["^" + re.escape(norm(value)) + "$"]}


def _disclosure(ctx, field):
    if ctx.facts.answer("voluntary_disclosures") != "decline_where_offered":
        return None
    patterns = list(_DECLINE)
    if "veteran" in norm(field["label"]) and ctx.facts.answer("prior_us_military_service") is False:
        patterns.append(r"not a protected veteran")
    return {"option": patterns}


def _agreement(ctx, field):
    if field["kind"] == "checkbox":
        return {"check": True, "sensitive": True}
    return {"option": [r"^yes$", r"^i agree$", r"^agree$", r"^i (accept|acknowledge|certify|consent)\b"], "sensitive": True}


def _signature(ctx, field):
    return {"text": ctx.facts.legal_name, "sensitive": True} if ctx.facts.legal_name else {"text": "", "sensitive": True}


def _signature_date(ctx, field):
    return {"text": time.strftime("%m/%d/%Y"), "sensitive": True} if field["kind"] == "text" else None


# Order matters: the first rule whose pattern matches the normalised label decides.
_RULES = [
    (r"^(legal )?first name$|^given name$", lambda ctx, field: _text(ctx.facts.contact.get("first_name"))),
    (r"^(legal )?last name$|^family name$|^surname$", lambda ctx, field: _text(ctx.facts.contact.get("last_name"))),
    (r"^e-?mail( address)?$", lambda ctx, field: _text(ctx.facts.contact.get("email"))),
    (r"^country code", _country_code),
    (r"^(phone|mobile|cell|telephone)( phone)?( number)?$", _phone),
    (r"how did you (hear|learn|find out) about", _source),
    (r"^details$", _source_details),
    (r"are you (at least )?16 years", _fact_bool("age_16_or_older")),
    (r"if you answered \"?yes\"?.*\bn/?a\b", _prior_work_id),
    (r"have you (ever |previously )?(worked|been employed)|previously (worked|employed)|former employee", _prior_work),
    (r"legally authori[sz]ed to work", _work_authorization),
    (r"require[sd]? (visa )?sponsorship|sponsorship for (an )?employment|need sponsorship", _sponsorship),
    (r"indicate visa status", _visa_status),
    (r"belong to one of the categories above", _us_person_category),
    (r"^are you (a|an) (u\.?s\.?|united states) citizen\??$", _us_citizen),
    (r"legislative branch", _fact_bool("prior_us_government_legislative")),
    (r"executive branch|judicial branch", _fact_bool("prior_us_government_executive_judicial")),
    (r"served in the (u\.?s\.?|united states) (military|armed forces)", _fact_bool("prior_us_military_service")),
    (r"^military (branch|status)$", _military_detail),
    (r"security clearance.*inactive|inactive.*clearance", _clearance_inactive),
    (r"security prescreen", _fact_bool("security_prescreen_willing")),
    (r"^security clearance\b|active (security )?clearance|current (security )?clearance", _clearance_active),
    (r"^sex$|\bgender\b|ethnic|\brace\b|veteran status|protected veteran|disabilit", _disclosure),
    (r"sign.{0,40}(typing|type|enter).{0,40}name|^(full )?legal name$|electronic signature|^signature$", _signature),
    (r"^(today'?s )?date$|^date signed$|^signature date$", _signature_date),
    (r"\bi have read\b.{0,80}\b(agree|understand)|\bi (agree|certify|acknowledge|attest|consent)\b|agree to the above|"
     r"\baccept(?:ance of)? the terms\b|\bterms and conditions\b", _agreement),
]
_COMPILED = [(re.compile(pattern, re.I), handler) for pattern, handler in _RULES]


def resolve(field: dict, ctx: Context) -> dict | None:
    """Answer for one form field, or None when Rin has no fact for it.

    An answer you gave for this exact question comes first: you were asked because
    the built-in rule had nothing, or its answer did not fit this form's options.
    Signature and certification fields are the exception; they only follow the rules.
    """
    label = norm(field.get("label"))
    if not label:
        return None
    saved = ctx.facts.saved.get(question_key(field["label"], us_job=ctx.us_job))
    if label in _OPTION_WORDS:
        saved = None       # "Yes" is a word on a box, not a question: never reuse an answer to it
    if saved is not None and not is_sensitive_label(label):
        value = saved["answer"]
        if field["kind"] == "checkbox":
            return {"check": bool(value) if isinstance(value, bool) else norm(value) in {"yes", "true", "checked"},
                    "source": "your earlier answer"}
        if isinstance(value, bool):
            value = "Yes" if value else "No"
        if field["kind"] in {"combobox", "select", "radio"}:
            return {"option": ["^" + re.escape(norm(value)) + "$"], "source": "your earlier answer"}
        return {"text": value, "source": "your earlier answer"}
    for pattern, handler in _COMPILED:
        if pattern.search(label):
            answer = handler(ctx, field)
            if answer is not None:
                return {**answer, "source": "saved facts"}
            break
    return None


def is_sensitive_label(label: str) -> bool:
    """Certification / signature fields, recognised even when no rule can fill them."""
    text = norm(label)
    return any(pattern.search(text) for pattern, handler in _COMPILED
               if handler in (_agreement, _signature, _signature_date))


def pick_option(options: list[str], patterns: list[str]) -> str | None:
    """The single option identified by the first pattern that matches exactly one."""
    for pattern in patterns:
        matches = [option for option in options if re.search(pattern, norm(option), re.I)]
        if len(matches) == 1:
            return matches[0]
    return None
