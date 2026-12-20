r"""Render the Control Center with synthetic job data and save screenshots.

  .venv\Scripts\python.exe scripts\preview_rin_app.py --out .test_runs\ui-preview

Nothing real is touched: the job queue, saved facts and settings live in a
temporary folder, no service is started, and no browser or network is used.
Use it to review UI changes quickly.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def seed(root: Path) -> None:
    from autonomy.eightfold import facts
    from autonomy.eightfold.store import ApplyStore
    rin = root / ".rin"
    rin.mkdir(parents=True)
    resume = root / "resume.pdf"
    resume.write_bytes(b"%PDF-1.4 preview")
    (rin / "job-profile.json").write_text(json.dumps({"source": str(resume), "sha256": "0" * 64}), encoding="utf-8")
    (rin / "application-settings.json").write_text(json.dumps({
        "version": 1, "answers": {}, "answer_provenance": {},
        "preferences": {"application_contact": {"first_name": "Sample", "last_name": "Person", "email": "sample@example.com"}}}),
        encoding="utf-8")
    facts.set_legal_name(root, "Sample Q. Person")
    facts.save_answer(root, "Are you willing to relocate for this role?", "Yes")
    store = ApplyStore(root)
    now = time.time()
    jobs = [("lockheed", "996470000001", "Systems Engineer - Early Career", "Fort Worth, TX"),
            ("lockheed", "996470000002", "Systems Integration/Test Engineer Asc", "Palmdale, CA"),
            ("lockheed", "996470000003", "Software Engineer - Level 1", "Orlando, FL"),
            ("northrop", "1340070000004", "Associate Systems Engineer", "United States-California-Redondo Beach"),
            ("northrop", "1340070000005", "Engineer Test - Entry Level", "United States-Utah-Roy"),
            ("lockheed", "996470000006", "Electrical Engineer Asc", "Sunnyvale, CA"),
            ("lockheed", "996470000007", "Mission Systems Engineer - Early Career", "Littleton, CO"),
            ("northrop", "1340070000008", "Associate Software Engineer", "United States-Maryland-Linthicum")]
    store.request([{"tenant": tenant, "job_id": job_id, "title": title, "location": location} for tenant, job_id, title, location in jobs])
    first = store.next_queued()
    store.stage(first["tenant"], first["job_id"], "Answering questions")
    store.note(first["tenant"], first["job_id"], "Attached resume.pdf")
    store.finish("lockheed", "996470000003", "submitted", "Lockheed Martin confirmed the application.",
                 confirmation="Thank you for your application, Sample!")
    store.finish("lockheed", "996470000006", "submitted", "Lockheed Martin confirmed the application.",
                 confirmation="Thank you for your application, Sample!")
    store.finish("northrop", "1340070000004", "needs_sign_in", "Sign in to Northrop Grumman.")
    store.finish("northrop", "1340070000005", "needs_sign_in", "Sign in to Northrop Grumman.")
    store.finish("lockheed", "996470000007", "needs_answers", "2 questions need your answer.", questions=[
        {"key": "a", "label": "Are you willing to work a rotating shift schedule?", "kind": "choice",
         "options": ["Yes", "No"], "required": True, "reason": ""},
        {"key": "b", "label": "Desired start date", "kind": "text", "options": [], "required": True, "reason": ""}])
    store.finish("northrop", "1340070000008", "failed",
                 "The Northrop Grumman application page did not load. Rin will retry when you ask.")
    from autonomy.eightfold import match
    criteria = match.save_criteria(root, degree="master", degree_field="Mechanical Engineering", years_experience=0,
                                   interests=["systems integration and test", "systems engineering", "controls"],
                                   searches=["systems engineer", "controls engineer"], auto_apply=True)
    key = match.criteria_key(criteria)
    statuses = ["Thank you for applying.", "Rejected", "Your Next Step: Additional information needed.",
                "We are currently reviewing all applications.", "Thank you for applying.", "Position Closed"]
    store.record_applied("lockheed", [
        {"job_id": f"9964701000{index:02d}", "title": title, "location": "Littleton, CO", "applied_on": "Nov 13 2026",
         "applied_at": now - index * 86400, "status": statuses[index % len(statuses)]}
        for index, title in enumerate(["Systems Engineer - E2", "GNC Engineer - E1", "Controls Engineer Asc",
                                       "Test Engineer - Early Career", "Mechanical Engineer - E2", "Software Engineer Asc",
                                       "Systems Integration Engineer", "Mission Operations Engineer"])])
    store.set_meta("synced:lockheed", str(now - 900))
    store.set_meta("scout", json.dumps({"at": now - 3000, "message": "Checked 14 new postings: 2 matches queued for Rin to apply."}))
    fit = {"eligible": True, "summary": "Match: meets the degree and experience asked, 100% of basic qualifications, 85% interest.",
           "qualification_score": 100, "interest": 85, "interest_why": "Core duties are integration, test and verification.",
           "qualifications": [
               {"text": "Bachelor's degree in engineering or a related technical field", "met": True, "why": "Your Master's degree meets this"},
               {"text": "2+ years of relevant experience", "met": True, "why": "Asks for 2 years; your Master's degree counts for 2"},
               {"text": "Experience with system requirements and verification", "met": True, "why": "Shown in thesis and internship work"},
               {"text": "Ability to obtain a Secret clearance", "met": True, "why": "U.S. citizen, so eligible to obtain it"}]}
    store.save_fit({"tenant": "lockheed", "job_id": "996470000005"}, key, fit)
    store.save_fit({"tenant": "lockheed", "job_id": "996470000007"}, key, {**fit, "qualification_score": 75, "interest": 80})
    store.save_fit({"tenant": "lockheed", "job_id": "996470000009"}, key, {
        **fit, "eligible": False, "interest": 40, "summary": "Not a match: the work is a 40% match for what you want."})
    store.save_fit({"tenant": "lockheed", "job_id": "996470000006"}, key, {
        "eligible": False, "summary": "Not a match: requires 5 years of experience; you have 0 (+2 for your degree).",
        "qualification_score": None, "interest": None, "qualifications": [
            {"text": "5+ years of radar systems experience", "met": False, "why": "Requires 5 years of experience; you have 0 (+2 for your degree)"}]})


def seed_studio(root: Path) -> None:
    """A few videos in every state the Studio page shows. Nothing is filmed or posted."""
    from studio import ideas, settings as choices
    from studio.store import StudioStore
    store, now = StudioStore(root), time.time()
    choices.save(root, daily_budget_usd=5.0)
    looks = (("mystery", "a strange object", "painterly illustration", "cliffhanger"),
             ("comedy", "a countdown", "claymation", "twist"),
             ("eerie", "something that should not exist", "noir", "viewer chooses what happens next"),
             ("heartwarming", "a secret revealed", "anime", "quiet resolution"))

    def story(title, series, look):
        return {"series_title": series, "title": title, "logline": "A keeper finds a staircase under her lighthouse.",
                "style": "Painterly, teal and amber, quiet dread.",
                "characters": [{"name": "Mara", "look": "a wiry woman of forty with a grey braid and a yellow oilskin coat"}],
                "shots": [{"visual": "Mara on the stairs.", "narration": line} for line in (
                    "Nobody told Mara the lighthouse had a basement.", "She found the stairs on a Tuesday, behind the flour.",
                    "Something down there was counting. Backwards.", "It reached three when she heard her own name.")],
                "question": "What should Mara do?", "options": ["Open the door", "Follow the light"],
                "hashtags": ["mystery", "storytime"], "attrs": dict(zip(("genre", "hook", "look", "ending"), look))}

    def add(title, state, detail, *, look=0, score=None, views=None, mode="explore", why="", series="The Lighthouse Below", **extra):
        plan = story(title, series, looks[look])
        series_id = store.create_series(series, {"style": plan["style"], "characters": plan["characters"]}, plan["attrs"])
        episode_id = store.request()
        store.update(episode_id, state=state, detail=detail, title=title, plan=plan, attrs=plan["attrs"], series_id=series_id,
                     mode=mode, why=why or "Still learning what works, so this tries a mix she has not used.",
                     score=score, scored_at=now - 86400 if score is not None else None, **extra)
        if views is not None:
            post = store.add_post(episode_id, "youtube", state="live", remote_id="abc123", posted_at=now - 30 * 3600,
                                  url="https://www.youtube.com/shorts/abc123", privacy="public", score=score)
            store.add_metrics(post, hours=25.0, views=views, likes=views // 22, comments=views // 140, watched_pct=64.0)
            store.update_post(post, comments=["2!!", "follow the light obviously", "this gave me chills"])
        return episode_id

    add("The Stairs Nobody Mentioned", "scored", "First day: 4,812 views, 218 likes, 34 comments, 64% watched on average. "
        "Score 0.78 (her usual first day is 1,350 views).", score=0.78, views=4812, video="final.mp4")
    add("The Clock That Ran on Soup", "scored", "First day: 1,350 views, 61 likes, 9 comments. Score 0.52.", look=1, score=0.52,
        views=1350, series="Soup O'Clock", video="final.mp4")
    add("A Door in the Fog", "scored", "First day: 402 views, 12 likes, 1 comment. Score 0.27.", look=2, score=0.27, views=402,
        series="Fogbound", video="final.mp4")
    add("Two Letters, One Jar", "posted", "Posted to YouTube (public). Its first-day numbers arrive over the next 24 hours.",
        look=3, views=96, series="The Jarred Hours", video="final.mp4")
    add("What Counted Backwards | The Lighthouse Below Part 2", "review", "Finished (38 seconds). Watch it, then post it or discard it.",
        mode="continue", why="“The Stairs Nobody Mentioned” scored 0.78 in its first day against a usual 0.52, so this is its next part.",
        video="final.mp4", seconds=38.0)
    add("The Last Vending Machine", "waiting", "Today's budget of $5.00 would be passed ($4.80 spent, $1.60 needed). Filming "
        "continues tomorrow, or sooner if you raise the budget.", look=1, stage="budget", resume="filming", series="Coin Slot")
    add("The Lantern Thief", "failed", "1 of 4 clips could not be made (fal.ai could not make the clip: The prompt was flagged "
        "by the content checker.) Try again re-films only those; they were not charged to the budget.", look=2,
        resume="filming", series="Lantern Row")
    working = add("The Orchard at Midnight", "filming", "Filming: 2 of 4 clips ready.", look=3, stage="Filming", series="Night Orchard",
                  mode="repeat", why="A new story built from what has the best record so far: mystery, a strange object, painterly illustration, cliffhanger.")
    store.charge(working, 0, 1.60, "fal-ai/veo3.1/lite")
    store.request("a lighthouse keeper who collects other people's lost Tuesdays")


def results() -> dict:
    now = time.time()
    rows = [("Systems Engineer - Early Career", "Fort Worth, TX", "entry", 1), ("Systems Engineer Sr", "Denver, CO", "senior", 1),
            ("Software Engineer - Level 1", "Orlando, FL", "entry", 2), ("Embedded Software Engineer", "Owego, NY", "open", 2),
            ("Systems Integration/Test Engineer Asc", "Palmdale, CA", "entry", 3), ("Radar Systems Engineer", "Moorestown, NJ", "open", 4),
            ("Mission Systems Engineer - Early Career", "Littleton, CO", "entry", 5), ("Flight Test Engineer Stf", "Edwards, CA", "senior", 6),
            ("Mechanical Engineer - Early Career", "Grand Prairie, TX", "entry", 6), ("Cyber Systems Engineer", "King of Prussia, PA", "open", 7)]
    jobs = [{"tenant": "lockheed", "employer": "Lockheed Martin", "job_id": f"99647000{index:04d}", "title": title,
             "location": location, "level": level, "posted_ts": now - days * 86400, "us": True, "state": "",
             "job_url": f"https://lockheedmartin.eightfold.ai/careers/job/99647000{index:04d}"}
            for index, (title, location, level, days) in enumerate(rows, start=1)]
    jobs[0]["state"], jobs[2]["state"] = "working", "submitted"
    return {"request_id": 1, "tenant": "lockheed", "start": 0, "jobs": jobs, "total": 4172, "next_start": 30}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT / ".test_runs" / "ui-preview")
    args = parser.parse_args(argv)
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication
    from rin_app.controller import Controller
    from rin_app.jobs import JobsController
    from rin_app.studio import StudioController
    from rin_app.window import ControlCenter
    QApplication.setAttribute(Qt.ApplicationAttribute.AA_ShareOpenGLContexts)
    app = QApplication.instance() or QApplication(sys.argv[:1])
    with tempfile.TemporaryDirectory(prefix="rin-ui-preview-") as scratch:
        root = Path(scratch)
        seed(root)
        seed_studio(root)
        controller = Controller(data_dir=root / "data")
        controller.jobs = JobsController(root, parent=controller)
        controller.studio = StudioController(root, parent=controller)
        controller.studio._kick = lambda **_: None      # the preview never starts the studio worker
        window = ControlCenter(controller)
        window.resize(1320, 920)
        window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)   # real fonts, never visible
        window.show()
        controller.jobs.refresh()
        controller.studio.refresh()
        deadline = time.time() + 5
        while time.time() < deadline and not (controller.jobs.snapshot() and controller.studio.snapshot()):
            app.processEvents()
            time.sleep(0.02)
        app.processEvents()
        page = window.jobs_page
        page.query.setText("systems engineer")
        page._query = ("lockheed", "systems engineer", "")
        controller.jobs.score = lambda jobs, again=False: None      # the preview never calls the model
        page._on_search(results())
        controller.jobs.refresh()
        for _ in range(60):
            app.processEvents()
            time.sleep(0.02)
        page._tick_matches()
        page.results.selectRow(2)
        args.out.mkdir(parents=True, exist_ok=True)
        # A sample exchange for the Chat page; no chat worker or model is started.
        window.render_operations({"warnings": [], "vitals": {
            "cpu_percent": 12.0, "ram_percent": 54.0, "ram_used_gb": 17.0, "ram_total_gb": 31.0,
            "gpus": [{"name": "RTX 5090", "load_percent": 38.0, "temperature_c": 52.0,
                      "vram_used_gb": 18.4, "vram_total_gb": 31.8}],
            "disks": [{"drive": "C:", "free_gb": 426.0, "total_gb": 930.0, "free_percent": 45.8}]}})
        # A sample of what the room camera reports; no camera or camera program is started.
        window.render_camera({"available": True, "status": "on", "wanted": True, "owned": True, "running": True,
                              "privacy": False, "people": 1,
                              "detail": "Sample is in view, 0.8 m away, straight ahead.  ·  Nearest surface 0.7 m, "
                                        "straight ahead."})
        chat = window.chat_page
        for role, text in (
            ("you", "How is this computer doing right now?"),
            ("rin", "Comfortable. CPU is at **12%**, memory 17 of 31 GB, and the GPU is at 52°C with 18 of 32 GB "
                    "of video memory in use — most of that is me, so you're welcome.\n\n"
                    "Nothing needs attention."),
            ("notice", "Good news — your application for Systems Engineer - Early Career at Lockheed Martin went through."),
            ("you", "Remind me to stretch in 20 minutes."),
            ("rin", "Done. I'll remind you in 20 minutes, whether or not you want to hear it."),
        ):
            chat.add_message({"role": role, "text": text})
        chat.render({"status": "ready", "detail": "Rin is here. Type to talk to her.", "waiting": 0, "running": True})
        shots = (("dashboard", lambda: window.set_page(window.DASHBOARD)),
                 ("chat", lambda: window.set_page(window.CHAT)),
                 ("voice-audio", lambda: window.set_page(window.AUDIO)),
                 ("jobs-find", lambda: (window.set_page(window.JOBS), page.set_tab("find"))),
                 ("jobs-progress", lambda: page.set_tab("progress")),
                 ("jobs-needs-you", lambda: page.set_tab("needs")),
                 ("jobs-sent", lambda: page.set_tab("sent")),
                 ("studio-needs-you", lambda: (window.set_page(window.STUDIO), window.studio_page.set_tab("needs"))),
                 ("studio-works", lambda: window.studio_page.set_tab("works")),
                 ("studio-posted", lambda: window.studio_page.set_tab("posted")),
                 ("studio-learned", lambda: window.studio_page.set_tab("learned")))
        for name, show in shots:
            show()
            for _ in range(5):
                app.processEvents()
            target = args.out / f"{name}.png"
            if not window.grab().save(str(target)):
                print("could not save", target, file=sys.stderr)
                return 1
            print("saved", target)
        controller.jobs.shutdown()
        controller.studio._closing = True      # the preview never started a worker
        controller.studio.timer.stop()
        controller.emergency_close()
        window._allow_close = True
        window.close()
        app.processEvents()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
