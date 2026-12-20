"""Does a posting fit you? Two scores, each explained line by line.

    qualifications  the share of the posting's Basic Qualifications you meet
    interest        how well the day-to-day work matches what you are looking for

Degree and years-of-experience lines are decided by plain rules from your saved
facts - they are the ones that must hold. Security-clearance and citizenship
lines are rules too. Everything else (tools, subject knowledge, how close the
work is to what you want) is judged by Rin's local language model reading your
resume; nothing leaves this computer.

A job is a match when its title is not senior/intern, every degree and
experience line is met, and both scores reach your thresholds (70% by default).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from autonomy.eightfold.api import title_level
from autonomy.eightfold.facts import _read_json, _write_json, apply_dir, load_facts

DEGREES = {"highschool": 0, "associate": 1, "bachelor": 2, "master": 3, "doctorate": 4}
DEGREE_NAME = {"highschool": "high school diploma", "associate": "Associate's degree", "bachelor": "Bachelor's degree",
               "master": "Master's degree", "doctorate": "Doctorate"}
_FAMILIES = {"test_integration": "systems integration and test", "systems": "systems engineering",
             "gnc": "guidance, navigation and control", "controls": "control systems engineering",
             "automation": "automation", "software": "software engineering", "mechanical": "mechanical design"}
DEFAULTS = {
    "auto_apply": False, "degree": "", "degree_field": "", "years_experience": 0,
    "interests": [], "searches": [], "employers": ["lockheed", "northrop"], "location": "",
    "max_age_days": 14, "min_interest": 70, "min_qualifications": 70, "check_hours": 3,
}


class ModelUnavailable(RuntimeError):
    """Rin's local language model did not answer."""


# ---- your criteria -----------------------------------------------------------------------

def load_criteria(root) -> dict:
    """What you are looking for and what you bring; `.rin/apply/match.json`."""
    saved = _read_json(apply_dir(root) / "match.json")
    criteria = dict(DEFAULTS)
    if not saved:
        # First use: start from the interests saved with the imported resume.
        families = ((_read_json(Path(root).resolve() / ".rin" / "job-profile.json") or {}).get("preferences") or {}).get("target_families")
        interests = [_FAMILIES.get(str(item), str(item).replace("_", " ")) for item in families or [] if isinstance(item, str)]
        criteria["interests"] = interests
        criteria["searches"] = [text if "engineer" in text else f"{text} engineer" for text in interests]
        return criteria
    for key, default in DEFAULTS.items():
        value = saved.get(key)
        if isinstance(default, bool):
            criteria[key] = value if isinstance(value, bool) else default
        elif isinstance(default, int):
            criteria[key] = value if type(value) in (int, float) and 0 <= value <= 1000 else default
        elif isinstance(default, list):
            criteria[key] = [str(item).strip()[:120] for item in value if str(item).strip()][:30] if isinstance(value, list) else default
        else:
            criteria[key] = str(value).strip()[:120] if isinstance(value, str) else default
    if criteria["degree"] not in DEGREES:
        criteria["degree"] = ""
    return criteria


def save_criteria(root, **changes) -> dict:
    criteria = {**load_criteria(root), **{key: value for key, value in changes.items() if key in DEFAULTS}}
    _write_json(apply_dir(root) / "match.json", criteria)
    return load_criteria(root)


def criteria_problems(criteria: dict) -> list[str]:
    problems = []
    if not criteria["degree"]:
        problems.append("Choose your highest degree.")
    if not criteria["interests"]:
        problems.append("Say what kind of work you are looking for.")
    return problems


SCORING_VERSION = 2      # raise when the scoring rules change, so saved scores are redone


def criteria_key(criteria: dict) -> str:
    """Changes whenever a setting that affects scoring changes, so old scores are redone."""
    relevant = {key: criteria[key] for key in ("degree", "degree_field", "years_experience", "interests",
                                               "min_interest", "min_qualifications")}
    relevant["version"] = SCORING_VERSION
    return hashlib.sha256(json.dumps(relevant, sort_keys=True).encode("utf-8")).hexdigest()[:16]


# ---- reading the posting -----------------------------------------------------------------

_BASIC = re.compile(r"^[^\w\n]*(?:basic|minimum|required)\s+(?:qualifications?|requirements?|skills)\b[^\n]*$", re.I | re.M)
_SECTION_END = re.compile(
    r"^[^\w\n]*(?:(?:desired|preferred|additional|bonus)\b[^\n]{0,40}|nice to have[^\n]{0,20}|pay information|"
    r"security clearance statement|clearance level|other important information|ability to work remotely|work schedules?|"
    r"select the telework|expression of interest|primary level salary range|salary range|what we offer|benefits)\s*:?[^\n]{0,30}$|"
    r"^[^\w\n]*#\w+", re.I | re.M)


def qualifications(description: str) -> tuple[list[str], str]:
    """(the Basic Qualifications lines, the text describing the work)."""
    text = (description or "").replace("’", "'").replace("‘", "'").replace(" ", " ")
    start = _BASIC.search(text)
    if not start:
        return [], text[:3000].strip()
    rest = text[start.end():]
    end = _SECTION_END.search(rest)
    block = rest[:end.start()] if end else rest[:2500]
    inline = text[start.start():start.end()].split(":", 1)        # "Basic Qualifications: BS degree and ..."
    lines = ([inline[1]] if len(inline) == 2 else []) + block.split("\n")
    bullets = []
    for line in lines:
        line = re.sub(r"\s+", " ", re.sub(r"^[^\w(]+", "", line)).strip()
        if len(line) >= 6 and line.lower() not in {bullet.lower() for bullet in bullets} \
                and not (len(line.split()) <= 5 and _HEADING.search(line)):
            bullets.append(line[:400])
    return bullets[:20], text[:start.start()][-3000:].strip()


_DEGREE_WORDS = [
    ("doctorate", re.compile(r"\b(?:ph\.?\s?d\.?|doctorate|doctoral)(?![\w])", re.I)),
    ("master", re.compile(r"\bmaster'?s?\b|\bmaster of\b|\bM\.?S\.?c?(?=\s+(?:degree|in|and|with|plus)\b|\s*[/,)+]|\s+or\b)|\bM\.?Eng\b|\bgraduate degree\b|\badvanced degree\b", re.I)),
    ("bachelor", re.compile(r"\bbachelor'?s?\b|\bbachelor of\b|\bB\.?[SA]\.?c?(?=\s+(?:degree|in|and|with|plus)\b|\s*[/,)+]|\s+or\b)|"
                            r"\bundergraduate degree\b|\b(?:four|4)[- ]year (?:college |university )?degree\b|\bcollege degree\b", re.I)),
    ("associate", re.compile(r"\bassociate'?s?(?: of [a-z ]+)? degree\b", re.I)),
    ("highschool", re.compile(r"\bhigh school\b|\bGED\b", re.I)),
]
_NUMBER_WORDS = {"zero": 0, "no": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
                 "eight": 8, "nine": 9, "ten": 10, "twelve": 12, "fifteen": 15, "twenty": 20}
_YEARS = re.compile(r"\b(\d{1,2}|" + "|".join(_NUMBER_WORDS) + r")\s*(?:\(\d{1,2}\)\s*)?(?:\+|plus|or more)?\s*"
                    r"(?:(?:-|to)\s*\d{1,2}\s*\+?\s*)?(?:years?|yrs?)\b(?!\s+(?:of age|old))", re.I)
_CLEARANCE = re.compile(r"clearance|\bsecret\b|\bTS/SCI\b|\bSCI\b|polygraph", re.I)
_OBTAIN = re.compile(r"\b(?:abilit\w+|able|eligib\w+|willing\w*|capab\w+)\b[^.;]{0,40}\b(?:obtain|acquire|receive|get|secure|qualify)\b|"
                     r"\bobtain(?:ing)?\b|\bsubject to\b", re.I)
_HELD = re.compile(r"\b(?:active|current|existing|in-scope|final|interim)\b|\bmust (?:have|possess|hold)\b|\bpossess\b|"
                   r"\brequired (?:prior )?to start\b|\bprior to start\b|\bday one\b|\bupon hire\b", re.I)
_NO_CLEARANCE = re.compile(r"\bno\b[^.;]{0,25}\bclearance\b[^.;]{0,20}\b(?:required|needed|necessary)\b|"
                           r"\bclearance\b[^.;]{0,25}\b(?:not required|none)\b", re.I)
_HEADING = re.compile(r"\b(?:requirements?|qualifications?|statement)\s*:?$", re.I)
_CITIZEN = re.compile(r"\bU\.?S\.? citizen", re.I)


def _levels(text: str) -> list[int]:
    return [DEGREES[name] for name, pattern in _DEGREE_WORDS if pattern.search(text)]


def _years(text: str) -> list[int]:
    return [int(value) if value.isdigit() else _NUMBER_WORDS[value.lower()] for value in _YEARS.findall(text)]


def _alternatives(bullet: str) -> list[tuple[int | None, int | None]]:
    """A line read as 'degree with years' options: "Bachelor's with 2 years; Master's with 0 years"."""
    options = []
    bullet = re.sub(r"\bor (?:more|greater|above|higher)\b", "+", bullet, flags=re.I)      # "5 or more years" is one option
    for part in re.split(r";|\bor\b|\balternatively\b|,(?=\s*(?:an? )?(?:B\.?S|M\.?S|Ph\.?D|Bachelor|Master|Doctor))", bullet, flags=re.I):
        levels, years = _levels(part), _years(part)
        if levels or years:
            options.append((min(levels) if levels else None, min(years) if years else None))
    return options


_FIELD_NAMED = re.compile(r"\b(?:degree|bachelor'?s?|master'?s?|B\.?S\.?|M\.?S\.?|Ph\.?D\.?|doctorate|science|arts|engineering)\b"
                          r"(?:\s+(?:degree|or (?:higher|greater|above|equivalent)))*\s+in\b(?!\s+(?:addition|lieu|progress|order)\b)", re.I)
_FIELD_OPEN = re.compile(r"\b(?:related|similar|equivalent|STEM|technical (?:field|discipline|degree|area|major)|"
                         r"engineering (?:field|discipline|degree|major)|(?:in|of) engineering\b(?! technology)|"
                         r"science, technology)\b", re.I)


def field_is_open(bullet: str, criteria: dict) -> bool:
    """True when a degree line accepts your field of study without judgement: it names
    no field, names yours, or says "related", "technical", "STEM" and the like."""
    if not _FIELD_NAMED.search(bullet) or _FIELD_OPEN.search(bullet):
        return True
    mine = str(criteria.get("degree_field") or "").strip().lower()
    return bool(mine) and mine in bullet.lower()


def _credit(mine: int, required: int) -> int:
    """Years of experience employers count for a degree above the one required
    (the usual convention on both sites: a Master's stands in for 2 years, a PhD for 5)."""
    return {(3, 2): 2, (4, 2): 5, (4, 3): 3}.get((mine, max(required, 2)), 0) if mine > required else 0


def judge_by_rule(bullet: str, criteria: dict, *, us_citizen, has_clearance: bool, required_degree: int) -> dict | None:
    """Decide a qualification line from saved facts, or None when it takes reading the resume.

    Returns {"met", "why", "kind"}; kind is 'degree', 'experience', 'clearance' or 'citizenship'.
    """
    mine, years = DEGREES.get(criteria["degree"], -1), float(criteria["years_experience"])
    options = _alternatives(bullet)
    if options and mine >= 0:
        has_degree = any(level is not None for level, _ in options)
        kind = "degree" if has_degree else "experience"
        best = None
        for level, need in options:
            if level is not None and mine < level:
                continue
            counted = years + _credit(mine, level if level is not None else required_degree)
            if need is None or counted >= need:
                extra = _credit(mine, level if level is not None else required_degree)
                if level is not None and need:
                    why = f"Your {DEGREE_NAME[criteria['degree']]} meets the degree" + (
                        f", and counts for the {need} year{'s' if need != 1 else ''} asked" if extra and years < need else "")
                elif level is not None:
                    why = f"Your {DEGREE_NAME[criteria['degree']]} meets this"
                elif extra and years < need:
                    why = f"Asks for {need} year{'s' if need != 1 else ''}; your {DEGREE_NAME[criteria['degree']]} counts for {extra}"
                else:
                    why = f"Asks for {need} year{'s' if need != 1 else ''}; you have that"
                best = {"met": True, "why": why, "kind": kind}
                break
        if best:
            return best
        reachable = [(level, need) for level, need in options if level is None or mine >= level]
        if not reachable:
            lowest = min(level for level, _ in options if level is not None)
            name = next(key for key, value in DEGREES.items() if value == lowest)
            return {"met": False, "why": f"Requires a {DEGREE_NAME[name]}", "kind": kind}
        # The closest option you could have met, to say how far off it is.
        level, need = min(reachable, key=lambda option: (option[1] or 0) - _credit(mine, option[0] if option[0] is not None else required_degree))
        extra = _credit(mine, level if level is not None else required_degree)
        return {"met": False, "why": f"Requires {need} years of experience; you have {years:g}"
                + (f" (+{extra} for your degree)" if extra else ""), "kind": kind}
    if _CLEARANCE.search(bullet):
        if _NO_CLEARANCE.search(bullet):
            return {"met": True, "why": "No clearance is needed to start", "kind": "clearance"}
        if not _OBTAIN.search(bullet) and _HELD.search(bullet):
            return {"met": has_clearance, "kind": "clearance",
                    "why": "You hold a clearance" if has_clearance else "Needs a clearance you already hold; you have none"}
        if us_citizen is None:
            return None
        # "Ability to obtain", or a clearance the job will sponsor: what it takes is citizenship.
        return {"met": bool(us_citizen), "kind": "clearance",
                "why": "U.S. citizen, so eligible to obtain it" if us_citizen else "Clearances need U.S. citizenship"}
    if _CITIZEN.search(bullet) and us_citizen is not None:
        return {"met": bool(us_citizen), "why": "U.S. citizen" if us_citizen else "Requires U.S. citizenship", "kind": "citizenship"}
    return None


# ---- the local model ---------------------------------------------------------------------

_SCHEMA = {"type": "object", "required": ["qualifications", "interest", "interest_reason"], "properties": {
    "qualifications": {"type": "array", "items": {"type": "object", "required": ["n", "met", "reason"], "properties": {
        "n": {"type": "integer"}, "met": {"type": "boolean"}, "reason": {"type": "string"}}}},
    "interest": {"type": "integer"}, "interest_reason": {"type": "string"}}}
_SYSTEM = ("You screen job postings for one candidate. Judge only from the candidate's facts and resume; never assume "
           "experience that is not written there. Reply with JSON only.")


def _model_settings(root) -> tuple[str, str]:
    """(Ollama address, model name) from Rin's .env, the same settings her voice uses."""
    import os
    try:
        from dotenv import load_dotenv
        load_dotenv(Path(root).resolve() / ".env", override=False)
    except ImportError:
        pass
    from brains.ollama_http import normalize_ollama_host
    host = os.environ.get("RIN_OLLAMA_HOST") or os.environ.get("RIN_OLLAMA_URL") or "http://127.0.0.1:11434"
    model = os.environ.get("RIN_LOCAL_LLM") or os.environ.get("RIN_LOCAL_LLM_MODEL") or "qwen3:14b"
    return normalize_ollama_host(host.strip()), model.strip()


_MIN_CONTEXT = 12288  # a resume, a posting and the answer fit in this


def _context_tokens() -> int:
    """The context size to ask Ollama for: the one Rin's voice already loaded the model with.

    Ollama reloads a model whenever a request names a different context size (about ten seconds each
    way, measured), so asking for the chat's size keeps one copy loaded for both. A chat setting that
    is unset or too small for a posting keeps the size this needs.
    """
    import os
    try:
        chat = int((os.environ.get("RIN_OLLAMA_NUM_CTX") or "0").split("#")[0].strip() or 0)
    except ValueError:
        chat = 0
    return max(chat, _MIN_CONTEXT)


def _ollama_answers(host: str, timeout: float = 1.5) -> bool:
    try:
        with urlopen(Request(host.rstrip("/") + "/api/version"), timeout=timeout):  # noqa: S310 - Rin's own Ollama endpoint
            return True
    except Exception:  # noqa: BLE001
        return False


def start_ollama(host: str, *, wait_seconds: float = 20.0) -> bool:
    """Start the Ollama server on this computer when it is not running. True once it answers.

    Only ever for an address on this machine; a remote endpoint is the user's to run.
    """
    import os
    import shutil
    import subprocess
    import time
    from urllib.parse import urlsplit
    if (urlsplit(host).hostname or "") not in {"127.0.0.1", "localhost", "::1"}:
        return False
    if _ollama_answers(host):
        return True
    installed = Path(os.environ.get("LOCALAPPDATA") or "") / "Programs" / "Ollama" / "ollama.exe"
    program = shutil.which("ollama") or (str(installed) if installed.is_file() else None)
    if not program:
        return False
    try:
        subprocess.Popen([program, "serve"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         env={**os.environ, "OLLAMA_HOST": host},
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
    except OSError:
        return False
    deadline = time.monotonic() + wait_seconds
    while time.monotonic() < deadline:
        if _ollama_answers(host):
            return True
        time.sleep(0.4)
    return False


def ask_model(prompt: str, root, *, timeout: float = 180.0) -> dict:
    """One structured question to Rin's local Ollama model."""
    try:
        host, model = _model_settings(root)
    except Exception as error:  # noqa: BLE001
        raise ModelUnavailable(f"Rin's model settings could not be read ({type(error).__name__}).") from error
    keep_alive = "30m"
    payload = {"model": model, "stream": False, "think": False, "format": _SCHEMA,
               "options": {"temperature": 0, "num_ctx": _context_tokens()},
               "messages": [{"role": "system", "content": _SYSTEM}, {"role": "user", "content": prompt}]}
    if keep_alive:
        payload["keep_alive"] = keep_alive
    request = Request(host.rstrip("/") + "/api/chat", data=json.dumps(payload).encode("utf-8"),
                      headers={"Content-Type": "application/json"}, method="POST")

    def ask() -> dict:
        with urlopen(request, timeout=timeout) as response:  # noqa: S310 - Rin's own Ollama endpoint
            body = json.loads(response.read().decode("utf-8"))
        return json.loads((body.get("message") or {}).get("content") or "")
    try:
        try:
            answer = ask()
        except URLError as error:
            # Nothing is listening: Ollama is not running. Start it, as Rin's voice does, and ask once more.
            if isinstance(error, HTTPError) or not start_ollama(host):
                raise
            answer = ask()
    except HTTPError as error:
        raise ModelUnavailable(f"Rin's language model refused the question (HTTP {error.code}). "
                               f"Check that the model '{model}' is installed in Ollama.") from error
    except Exception as error:  # noqa: BLE001
        raise ModelUnavailable(f"Rin's language model did not answer ({type(error).__name__}). "
                               "Start Ollama and try again.") from error
    if not isinstance(answer, dict):
        raise ModelUnavailable("Rin's language model gave an unreadable answer.")
    return answer


def unload_model(root) -> bool:
    """Free the graphics memory Rin's model holds (it reloads by itself when next needed)."""
    try:
        host, model = _model_settings(root)
        request = Request(host.rstrip("/") + "/api/generate", data=json.dumps({"model": model, "keep_alive": 0}).encode("utf-8"),
                          headers={"Content-Type": "application/json"}, method="POST")
        with urlopen(request, timeout=5):  # noqa: S310 - Rin's own Ollama endpoint
            return True
    except Exception:  # noqa: BLE001 - Ollama not running: nothing to free
        return False


def _prompt(job: dict, criteria: dict, resume: str, duties: str, items: list[tuple[int, str, bool]], citizen: str) -> str:
    degree = DEGREE_NAME.get(criteria["degree"], "not stated") + (f" in {criteria['degree_field']}" if criteria["degree_field"] else "")
    lines = "\n".join(f"{number}. {'[degree field only] ' if field_only else ''}{text}" for number, text, field_only in items)
    return f"""CANDIDATE
Highest degree: {degree}
Full-time professional experience: {criteria['years_experience']:g} years
U.S. citizen: {citizen}
Looking for work in: {'; '.join(criteria['interests'])}
Resume:
{resume[:6000]}

JOB: {job.get('title', '')} ({job.get('employer', '')}, {job.get('location', '')})
What the job does:
{duties[:3000] or '(not described)'}

QUALIFICATIONS TO JUDGE
{lines or '(none)'}

For each numbered qualification give "n", whether the candidate meets it ("met"), and a "reason" of at most 12 words.
- Coursework, a thesis, academic projects and internships count as knowledge of or experience with a tool or subject.
- Soft skills and "ability to" statements are met unless the resume contradicts them.
- A line marked [degree field only] already passes on degree level and on years of experience; ignore both.
  Judge only whether the candidate's field of study is one the line accepts.
Then give "interest", 0-100: how well the day-to-day work matches what the candidate is looking for
(90+ the core duties are exactly those areas; 70 most of the duties fit; 40 an adjacent field; 10 unrelated),
with an "interest_reason" of at most 20 words."""


# ---- the verdict -------------------------------------------------------------------------

def evaluate(job: dict, criteria: dict, root, *, judge=None) -> dict:
    """Score one posting ({title, employer, location, description}) against your criteria.

    Returns {eligible, summary, title_ok, level_ok, qualifications: [{text, met, why, by, kind}],
    qualification_score, interest, interest_why}. Raises ModelUnavailable when the
    resume-reading part cannot be done; the rule-only outcome is returned instead
    when the rules already rule the job out.
    """
    facts = load_facts(root)
    clearance = str(facts.answers.get("current_clearance") or "").strip().lower()
    has_clearance = bool(clearance) and not clearance.startswith(("none", "no "))
    bullets, duties = qualifications(job.get("description") or "")
    degree_levels = [level for bullet in bullets for level, _ in _alternatives(bullet) if level is not None]
    required_degree = min(degree_levels) if degree_levels else 2
    lines = []
    for bullet in bullets:
        verdict = judge_by_rule(bullet, criteria, us_citizen=facts.us_citizen, has_clearance=has_clearance,
                                required_degree=required_degree)
        lines.append({"text": bullet, "met": None, "why": "", "by": "", "kind": "other"} if verdict is None
                     else {"text": bullet, **verdict, "by": "rule"})
    result = {"title_ok": title_level(job.get("title") or "") != "senior", "qualifications": lines,
              "interest": None, "interest_why": "", "qualification_score": None}
    result["level_ok"] = all(line["met"] for line in lines if line["kind"] in ("degree", "experience"))

    def finish(summary: str | None = None) -> dict:
        judged = [line for line in lines if line["met"] is not None]
        if lines and len(judged) == len(lines):
            result["qualification_score"] = round(100 * sum(1 for line in lines if line["met"]) / len(lines))
        score, interest = result["qualification_score"], result["interest"]
        reasons = []
        if not result["title_ok"]:
            reasons.append("senior or intern title")
        missed = [line for line in lines if line["kind"] in ("degree", "experience") and line["met"] is False]
        if missed:
            reasons.append((missed[0]["why"][0].lower() + missed[0]["why"][1:]).rstrip("."))
        if not lines:
            reasons.append("the posting lists no basic qualifications Rin could read")
        elif score is not None and score < criteria["min_qualifications"]:
            reasons.append(f"you meet {score}% of the basic qualifications")
        if interest is not None and interest < criteria["min_interest"]:
            reasons.append(f"the work is a {interest}% match for what you want")
        result["eligible"] = bool(not reasons and score is not None and interest is not None)
        result["summary"] = summary or ("Match: meets the degree and experience asked, "
                                        f"{score}% of basic qualifications, {interest}% interest." if result["eligible"]
                                        else "Not a match: " + "; ".join(reasons) + "." if reasons else "Not scored yet.")
        return result

    if not result["title_ok"] or not result["level_ok"] or not lines:
        return finish()                 # ruled out without reading the resume
    score_floor = sum(1 for line in lines if line["met"] is not False) / len(lines) * 100
    if score_floor < criteria["min_qualifications"]:
        for line in lines:              # even if every open line were met it would fall short
            if line["met"] is None:
                line.update(met=False, why="Not checked: the job is already ruled out", by="rule")
        return finish()

    resume = str((_read_json(Path(root).resolve() / ".rin" / "job-profile.json") or {}).get("text") or "")
    # A degree line that names a specific other field ("Bachelor's in Electrical Engineering")
    # is the one degree question the model gets: is your field acceptable for it?
    items = [(index + 1, line["text"], line["kind"] == "degree") for index, line in enumerate(lines)
             if line["met"] is None or (line["kind"] == "degree" and not field_is_open(line["text"], criteria))]
    prompt = _prompt(job, criteria, resume, duties, items,
                     "not stated" if facts.us_citizen is None else "yes" if facts.us_citizen else "no")
    answer = judge(prompt) if judge is not None else ask_model(prompt, root)
    verdicts = {item.get("n"): item for item in answer.get("qualifications") or [] if isinstance(item, dict)}
    for number, _, field_only in items:
        line, verdict = lines[number - 1], verdicts.get(number)
        if verdict is None or not isinstance(verdict.get("met"), bool):
            if line["met"] is None:
                line.update(met=False, why="Rin's model gave no verdict on this line", by="model")
            continue
        if field_only and verdict["met"]:
            continue                     # the degree rule stands
        line.update(met=verdict["met"], why=" ".join(str(verdict.get("reason") or "").split())[:160], by="model")
    result["level_ok"] = all(line["met"] for line in lines if line["kind"] in ("degree", "experience"))
    try:
        result["interest"] = max(0, min(100, int(answer.get("interest"))))
    except (TypeError, ValueError):
        raise ModelUnavailable("Rin's language model gave no interest score.") from None
    result["interest_why"] = " ".join(str(answer.get("interest_reason") or "").split())[:240]
    return finish()
