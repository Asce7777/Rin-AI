"""Explicit, fresh accessibility targets for animated playback/navigation buttons.

This is a feature of Rin, not a general script execution or coordinate-click API.
UIA providers live in a short-lived worker so a hung app cannot hang voice/Qt.
No mouse movement, typing, terminal control or unsolicited idle actions.
"""
import json
import os
import re
import subprocess
import sys
import time
import uuid
from avatar.settings import ROOT, Settings
from avatar.vts import TokenStore

SAFE_LABEL = re.compile(r"^(?:play(?: video)?|pause(?: video)?|replay|mute|unmute|next(?: track| video| page)?|previous(?: track| video| page)?|back|forward|reload(?: this page)?|refresh|minimize|maximize|restore(?: down)?|(?:exit )?full ?screen)$", re.I)
BLOCKED_APP = re.compile(r"(?:codex|chatgpt|windowsterminal|powershell|pwsh|cmd|code|credentialuibroker|securityhealth|keepass|1password|bitwarden)\.exe$", re.I)
BLOCKED_TITLE = re.compile(r"\b(?:sign[ -]?in|log[ -]?in|password|authentication|security|privacy|permission|checkout|payment|purchase|banking|administrator|terminal|command prompt)\b", re.I)


def simple_label(label):
    return re.sub(r"\s*\([a-zA-Z ]{1,16}\)\s*$", "", label).strip()


def validate_intent(prompt, label):
    text = str(prompt).lower()
    target = simple_label(label).lower()
    if not SAFE_LABEL.fullmatch(target):
        raise ValueError("This control supports named playback, navigation and window-size buttons")
    lead=re.sub(r"^(?:(?:okay|ok|hey|rin)[, !]+)+","",text.strip())
    if not re.match(r"^(?:(?:please|can you|could you|would you|will you|i want you to|i'd like you to|i would like you to)\s+)*(?:click|press|hit|tap|play|pause|mute|unmute|replay|maximize|minimize|refresh|reload)\b",lead):
        raise ValueError("Ask explicitly to press the named button")
    if not re.search(r"\b"+re.escape(target.split()[0])+r"\b",text):
        raise ValueError("The requested button must be named in the current user instruction")
    if re.search(r"\b(?:do not|don't|dont|never)\s+(?:click|press|hit|tap|play|pause)\b",text):
        raise ValueError("The instruction says not to press that button")


def worker_call(action, payload=None, *, timeout=8):
    result = subprocess.run([sys.executable,"-m","avatar.uia_worker",action],input=json.dumps(payload or {}),
                            capture_output=True,text=True,encoding="utf-8",timeout=timeout,cwd=ROOT,
                            creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0),
                            env={**os.environ,"PYTHONIOENCODING":"utf-8"})
    try:
        data=json.loads(result.stdout)
    except ValueError:
        raise RuntimeError("The application did not provide a usable accessibility response") from None
    if not data.get("ok"):
        raise RuntimeError(data.get("error","Accessibility operation failed"))
    return data["data"]


class ButtonController:
    def __init__(self, settings=None, *, worker=worker_call, clock=time.time):
        self.settings=settings or Settings.from_env()
        self.worker,self.clock=worker,clock

    def inspect(self):
        data=self.worker("inspect")
        snapshot=uuid.uuid4().hex
        directory=self.settings.directory/"targets"
        directory.mkdir(parents=True,exist_ok=True)
        for path in list(directory.glob("*.bin"))[:64]:
            if self.clock()-path.stat().st_mtime>60:
                path.unlink(missing_ok=True)
        if len(list(directory.glob("*.bin")))>=16:
            raise RuntimeError("Too many active target snapshots; wait one minute")
        TokenStore(directory/(snapshot+".bin")).save(json.dumps({"at":self.clock(),"data":data}))
        return {"snapshot":snapshot,"expires_in_s":30,"window":data["window"],
                "buttons":[{"id":str(i),"label":b["label"]} for i,b in enumerate(data["buttons"])]}

    def invoke(self, snapshot, target, prompt, *, animate=None):
        if not re.fullmatch(r"[0-9a-f]{32}",str(snapshot)) or not re.fullmatch(r"\d{1,3}",str(target)):
            raise ValueError("Inspect the foreground application's buttons first")
        path=self.settings.directory/"targets"/(snapshot+".bin")
        saved=TokenStore(path).load()
        if not saved:
            raise ValueError("The button snapshot is unavailable; inspect again")
        data=json.loads(saved)
        if not 0<=self.clock()-data["at"]<=30:
            raise ValueError("The button snapshot expired; inspect again")
        try:
            button=data["data"]["buttons"][int(target)]
        except IndexError:
            raise ValueError("Unknown button target") from None
        validate_intent(prompt,button["label"])
        packet={"window":data["data"]["window"],"button":button}
        # Probe before animating; the worker revalidates again immediately before Invoke.
        probe=self.worker("probe",packet)
        if animate:
            animate(probe["center"])
        path.unlink(missing_ok=True)  # one attempt per snapshot; never repeat unknown outcomes
        try:
            result=self.worker("invoke",packet)
        except subprocess.TimeoutExpired:
            raise RuntimeError("Button action outcome is unknown because its provider timed out; do not retry automatically") from None
        return {"invoked":True,"label":button["label"],"verification":result.get("verification","InvokePattern accepted"),
                "note":"The accessibility provider accepted the action; application-specific completion is not inferred."}
