"""Conservative fast path for explicit desktop-body requests.

Questions, quoted commands, and instructions for other apps stay with the
normal tool agent. These reversible visual controls do not need voice ID.
"""
import re


def parse_command(text):
    text = re.sub(r"[.!?]+$", "", (text or "").strip().lower())
    text = re.sub(r"^(?:(?:hey[ ,]+)?rin[ ,]+)?(?:can you |could you |would you |please )*", "", text)
    text = re.sub(r"(?: please| for now)$", "", text)
    if len(text) > 140 or any(c in text for c in ('?', '"', "'", '\n')):
        return None
    match = re.fullmatch(r"(?:move|go|come|slide)(?: your(?: avatar| body))? to (?:the )?(bottom[ -]left|bottom[ -]right|top[ -]left|top[ -]right|cent(?:er|re))(?: of (?:the|my) screen)?", text)
    if match:
        return {"action": "move", "position": match[1].replace(" ", "-").replace("centre", "center")}
    if text in {"come here", "come over here", "come to me", "come to my cursor", "come to my mouse", "move your avatar here"}:
        return {"action": "activity", "name": "come"}
    activities = {"explore": ("go explore", "explore", "explore my screen", "explore the desktop", "go for a walk", "walk around",
                              "go wander", "wander around", "go have a look around"),
                  "dash": ("run around", "run around my screen", "go for a run", "run a lap"),
                  "play": ("play with me", "chase my cursor", "chase my mouse", "follow my cursor", "follow my mouse",
                           "catch my cursor", "catch my mouse", "chase the pointer"),
                  "climb": ("climb a window", "climb on a window", "climb onto a window", "go climb something", "climb something"),
                  "nap": ("take a nap", "have a nap", "go take a nap"),
                  "down": ("get down", "hop down", "jump down", "come down")}
    for name, phrases in activities.items():
        if text in phrases:
            return {"action": "activity", "name": name}
    for level in ("calm", "lively", "playful"):
        if text in {f"be {level}", f"be more {level}", f"be {level} on my desktop"}:
            return {"action": "liveliness", "name": level}
    if text in {"hide your avatar", "hide your body", "hide yourself", "hide the avatar"}:
        return {"action": "hide"}
    if text in {"show your avatar", "show yourself", "show your body", "bring your avatar back"}:
        return {"action": "show"}
    if text in {"stop roaming", "stop moving around", "stay here", "stay there"}:
        return {"action": "roam", "enabled": False}
    if text in {"roam around", "move around my screen", "roam around my screen"}:
        return {"action": "roam", "enabled": True}
    if text in {"let me click on you","let me drag you","enable avatar interaction"}:
        return {"action":"interaction","enabled":True}
    if text in {"pass all clicks through","disable avatar interaction"}:
        return {"action":"interaction","enabled":False}
    if text in {"nod your head", "give me a nod"}:
        return {"action": "gesture", "name": "nod"}
    if text == "shake your head":
        return {"action": "gesture", "name": "shake"}
    if text == "tilt your head":
        return {"action": "gesture", "name": "tilt"}
    poses={"wave to me":"wave", "give me a wave":"wave", "do a little dance":"dance", "dance for me":"dance", "stretch your arms":"stretch", "lie down":"lie", "lay down":"lie", "sit down":"sit", "celebrate":"celebrate", "do a little hop":"hop"}
    if text in poses:
        return {"action":"animate","name":poses[text]}
    resting={"swing your feet":"sit_kick","kick your feet":"sit_kick","give me a lazy wave":"lie_wave","stretch while lying down":"lie_stretch","peek up":"lie_peek","sit on the floor":"floor_sit"}
    if text in resting:return {"action":"animate","name":resting[text]}
    match=re.fullmatch(r"(?:sit|lie|lay|sleep|relax) on (?:the |a )?(?:window|window ledge|top of (?:the |a )?window)",text)
    if match:
        verb=text.split()[0]
        return {"action":"perch","pose":"lie" if verb in {"lie","lay","relax"} else "sleep" if verb=="sleep" else "sit"}
    match = re.fullmatch(r"(?:make|set) your avatar (?:to )?(\d{3,4}) (?:pixels|px)(?: tall)?", text)
    if match and 180 <= int(match[1]) <= 1000:
        return {"action": "resize", "height": int(match[1])}
    return None


def try_command(text):
    from avatar.runtime import current
    avatar = current()
    if avatar is None:
        return None
    args = parse_command(text)
    if args is None:
        return None
    from tools.avatar_control import summarize
    try:
        action = args.pop("action")
        result = avatar.request(action, **args)
        return summarize({"action": action, **result})
    except Exception as exc:
        print(f"[AVATAR] command failed: {exc}", flush=True)
        return "My desktop avatar isn't available right now. The voice conversation can continue."
